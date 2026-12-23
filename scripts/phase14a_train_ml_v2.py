from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil
import traceback
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
RUN = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

DATA = ROOT / "data" / "integrated_v2" / "20261223_090518_398605"
INTEGRATION = ROOT / "reports" / "phase13a" / "20261223_090518_398605"
PREFLIGHT = ROOT / "reports" / "phase13b" / "20261223_090710_306108"

OUT = ROOT / "reports" / "phase14a" / RUN
MODELS = ROOT / "models" / "v2" / "phase14a" / RUN

OUT.mkdir(parents=True)
MODELS.mkdir(parents=True)

SEEDS = [42, 43, 44]
CV_YEARS = [2016, 2017, 2018, 2019]

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def export(df, name):
    df.to_csv(
        OUT / name,
        index=False,
        encoding="utf-8-sig"
    )

def metrics(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)

    nonzero = np.abs(y) > 1e-12

    return {
        "samples": len(y),
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)) if len(y) > 1 else None,
        "MAPE": float(
            np.mean(
                np.abs((y[nonzero] - pred[nonzero]) / y[nonzero])
            ) * 100
        ) if nonzero.any() else None,
        "bias": float(np.mean(pred - y))
    }

def main():
    start_time = time.time()

    print("PHASE 14A - V2 MACHINE LEARNING")

    print("[1/6] Verifying approved experimental inputs...")

    protected = {}

    for folder in [INTEGRATION, PREFLIGHT]:
        for item in read_json(folder / "output_manifest.json"):
            path = Path(item["file"])

            require(
                sha256(path) == item["sha256"],
                f"Checksum mismatch: {path.name}"
            )

            protected[path] = item["sha256"]

    preflight = read_json(PREFLIGHT / "summary.json")

    require(
        preflight["structural_preflight_pass"],
        "Preflight failed"
    )

    schema = read_json(DATA / "feature_schema_v2_candidate.json")

    numeric = schema["numeric_features"]
    categorical = schema["categorical_features"]
    target = schema["target"]

    train = pd.read_csv(DATA / "tabular_train_candidate.csv")
    val = pd.read_csv(DATA / "tabular_validation_candidate.csv")

    require(len(train) == 786, "Unexpected train size")
    require(len(val) == 95, "Unexpected validation size")

    require(train["year"].le(2019).all(), "Invalid train years")
    require(val["year"].between(2020, 2021).all(), "Invalid validation years")

    require(
        set(train["sample_id"]).isdisjoint(val["sample_id"]),
        "Train-validation overlap"
    )

    full = numeric + categorical

    removed = [
        "weather_days",
        "temp_mean",
        "temp_std",
        "rainfall_total",
        "solar_total",
        "soil_silt_pct"
    ]

    reduced = [c for c in full if c not in removed]
    calendar = ["year"] + categorical

    require(len(full) == 27, "Full schema mismatch")
    require(len(reduced) == 21, "Reduced schema mismatch")

    protocol = {
        "version": "V2_retrospective_conditional",
        "source_dataset": str(DATA),
        "primary_metric": "MAE",
        "seeds": SEEDS,
        "cv_years": CV_YEARS,
        "cv_type": "expanding_window",
        "train_end": 2019,
        "validation_years": [2020, 2021],
        "test_years": [2022, 2023, 2024],
        "preprocessing_fit_on_training_fold_only": True,
        "area_conversion_factor": 1000,
        "area_unit_evidence": "NSO_numeric_match_and_V1_source",
        "area_unit_metadata_independently_verified": False,
        "can_tho_soil_retained_conditionally": True,
        "combined_season_cutoff": "last_slot_peak_harvest_minus_30_days",
        "historical_publication_vintage_verified": False,
        "extreme_targets_retained": True,
        "rainfall_clipping": False,
        "target_history_allowed": False,
        "test_based_model_selection": False,
        "full_features": full,
        "reduced_features": reduced,
        "calendar_features": calendar
    }

    save_json(OUT / "experiment_protocol_v2.json", protocol)

    print("[2/6] Preparing matched temporal samples...")

    train_windows = pd.read_csv(
        DATA / "temporal_train_manifest_candidate.csv"
    )

    val_windows = pd.read_csv(
        DATA / "temporal_validation_manifest_candidate.csv"
    )

    require(len(train_windows) == 641, "Matched train mismatch")
    require(len(val_windows) == 94, "Matched validation mismatch")

    train_matched = train[
        train["sample_id"].isin(train_windows["target_sample_id"])
    ].copy()

    val_matched = val[
        val["sample_id"].isin(val_windows["target_sample_id"])
    ].copy()

    require(len(train_matched) == 641, "Matched train join failed")
    require(len(val_matched) == 94, "Matched validation join failed")

    # Read only feature columns from the historical panel.
    # No historical target values are used.

    panel_cols = ["sample_id", "series_id"] + full

    panel = pd.read_csv(
        DATA / "integrated_panel_candidate.csv",
        usecols=panel_cols
    )

    panel = panel[panel["year"].le(2021)].copy()
    lookup = panel.set_index("sample_id")

    dynamic = [
        c for c in numeric
        if not c.startswith("soil_")
    ]

    history_features = [
        f"{c}_t{lag}"
        for lag in [3, 2, 1]
        for c in dynamic
    ]

    def add_history(current, windows):

        result = current.merge(
            windows[[
                "target_sample_id",
                "encoder_t3_sample_id",
                "encoder_t2_sample_id",
                "encoder_t1_sample_id"
            ]],
            left_on="sample_id",
            right_on="target_sample_id",
            validate="one_to_one"
        )

        require(len(result) == len(current), "History join mismatch")

        for lag in [3, 2, 1]:

            ids = result[f"encoder_t{lag}_sample_id"]

            history = lookup.loc[ids].reset_index(drop=True)

            require(
                np.array_equal(
                    history["year"].to_numpy(),
                    result["year"].to_numpy() - lag
                ),
                "History year mismatch"
            )

            require(
                np.array_equal(
                    history["series_id"].to_numpy(),
                    result["series_id"].to_numpy()
                ),
                "History series mismatch"
            )

            for col in dynamic:
                result[f"{col}_t{lag}"] = history[col].to_numpy()

        require(
            np.isfinite(result[history_features]).all().all(),
            "Invalid history features"
        )

        return result

    train_history = add_history(train_matched, train_windows)
    val_history = add_history(val_matched, val_windows)

    all_metrics = []
    all_predictions = []
    cv_records = []
    registry = []

    def record(name, group, evaluation, prediction):

        y = evaluation[target].to_numpy()

        require(
            np.isfinite(prediction).all(),
            f"Nonfinite prediction: {name}"
        )

        row = {
            "model": name,
            "evaluation_set": group,
            **metrics(y, prediction)
        }

        all_metrics.append(row)

        result = evaluation[[
            "sample_id", "region", "province", "season", "year"
        ]].copy()

        result["model"] = name
        result["evaluation_set"] = group
        result["actual"] = y
        result["prediction"] = prediction

        all_predictions.append(result)

        print(
            f"{name:30s} | {group:10s} | "
            f"MAE={row['MAE']:.6f} | "
            f"RMSE={row['RMSE']:.6f}"
        )

    print("[3/6] Training statistical baselines...")

    baseline_configs = {
        "GlobalMean": [],
        "SeasonMean": ["season"],
        "ProvinceSeasonMean": ["province", "season"]
    }

    for name, groups in baseline_configs.items():

        global_mean = float(train[target].mean())

        if groups:
            means = train.groupby(groups)[target].mean()

            if len(groups) == 1:
                prediction = val[groups[0]].map(means)
            else:
                prediction = pd.Series(
                    means.reindex(
                        pd.MultiIndex.from_frame(val[groups])
                    ).to_numpy(),
                    index=val.index
                )

            prediction = prediction.fillna(global_mean).to_numpy()

        else:
            means = None
            prediction = np.full(len(val), global_mean)

        record(name, "tabular", val, prediction)

        matched_mask = val["sample_id"].isin(
            val_matched["sample_id"]
        )

        record(
            name,
            "matched",
            val.loc[matched_mask],
            prediction[matched_mask.to_numpy()]
        )

        path = MODELS / f"{name}.joblib"

        joblib.dump({
            "group_columns": groups,
            "group_means": means,
            "global_mean": global_mean
        }, path)

        registry.append({
            "model": name,
            "file": str(path),
            "sha256": sha256(path),
            "type": "baseline"
        })

    print("[4/6] Training ML models with expanding-window CV...")

    def build_pipeline(kind, columns, params, seed):

        cat = [c for c in columns if c in categorical]
        num = [c for c in columns if c not in cat]

        preprocessing = ColumnTransformer([
            (
                "numeric",
                StandardScaler(),
                num
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                cat
            )
        ])

        if kind == "linear":
            estimator = LinearRegression()

        elif kind == "ridge":
            estimator = Ridge(**params)

        elif kind == "rf":
            estimator = RandomForestRegressor(
                random_state=seed,
                n_jobs=-1,
                **params
            )

        elif kind == "xgb":
            estimator = XGBRegressor(
                objective="reg:squarederror",
                random_state=seed,
                n_jobs=4,
                verbosity=0,
                **params
            )

        else:
            raise ValueError(kind)

        return Pipeline([
            ("preprocessing", preprocessing),
            ("model", estimator)
        ])

    ridge_grid = [
        {"alpha": a}
        for a in [0.01, 0.1, 1.0, 10.0, 100.0]
    ]

    rf_grid = [
        {
            "n_estimators": 300,
            "max_depth": depth,
            "min_samples_leaf": leaf
        }
        for depth in [5, 10, None]
        for leaf in [2, 5]
    ]

    xgb_grid = [
        {
            "n_estimators": trees,
            "max_depth": depth,
            "learning_rate": rate,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 1.0
        }
        for trees, rate in [(200, 0.03), (300, 0.05)]
        for depth in [2, 3, 5]
    ]

    configs = [
        ("LinearRegression_calendar", "linear", calendar, [{}]),
        ("Ridge_calendar", "ridge", calendar, ridge_grid),
        ("Ridge_full", "ridge", full, ridge_grid),
        ("Ridge_reduced", "ridge", reduced, ridge_grid),
        ("RandomForest_full", "rf", full, rf_grid),
        ("RandomForest_reduced", "rf", reduced, rf_grid),
        ("XGBoost_full", "xgb", full, xgb_grid),
        ("XGBoost_reduced", "xgb", reduced, xgb_grid)
    ]

    def fit_model(
        name, kind, columns, grid,
        training, evaluation, matched_only=False
    ):

        print(f"\nTraining {name} ...")

        candidates = []

        for index, params in enumerate(grid):

            fold_scores = []

            for year in CV_YEARS:

                fold_train = training[
                    training["year"].lt(year)
                ]

                fold_val = training[
                    training["year"].eq(year)
                ]

                require(
                    len(fold_train) > 0 and len(fold_val) > 0,
                    "Empty CV fold"
                )

                estimator = build_pipeline(
                    kind, columns, params, 42
                )

                estimator.fit(
                    fold_train[columns],
                    fold_train[target]
                )

                pred = estimator.predict(
                    fold_val[columns]
                )

                mae = float(
                    mean_absolute_error(fold_val[target], pred)
                )

                fold_scores.append(mae)

                cv_records.append({
                    "model": name,
                    "candidate": index,
                    "parameters": json.dumps(params),
                    "validation_year": year,
                    "train_samples": len(fold_train),
                    "validation_samples": len(fold_val),
                    "MAE": mae
                })

            score = float(np.mean(fold_scores))

            candidates.append((score, index, params))

        best_score, _, best_params = min(
            candidates,
            key=lambda x: (x[0], x[1])
        )

        seeds = SEEDS if kind in ["rf", "xgb"] else [42]

        predictions = []
        artifacts = []

        for seed in seeds:

            estimator = build_pipeline(
                kind, columns, best_params, seed
            )

            estimator.fit(
                training[columns],
                training[target]
            )

            pred = estimator.predict(evaluation[columns])
            predictions.append(pred)

            path = MODELS / f"{name}_seed{seed}.joblib"

            joblib.dump(estimator, path)

            # Replay the serialized model.

            replay = joblib.load(path).predict(
                evaluation[columns]
            )

            require(
                np.allclose(replay, pred, rtol=0, atol=1e-10),
                f"Model replay failed: {name}"
            )

            artifacts.append({
                "seed": seed,
                "file": str(path),
                "sha256": sha256(path)
            })

        ensemble = np.mean(predictions, axis=0)

        if matched_only:

            record(name, "matched", evaluation, ensemble)

        else:

            record(name, "tabular", evaluation, ensemble)

            mask = evaluation["sample_id"].isin(
                val_matched["sample_id"]
            )

            record(
                name,
                "matched",
                evaluation.loc[mask],
                ensemble[mask.to_numpy()]
            )

        registry.append({
            "model": name,
            "type": kind,
            "features": columns,
            "training_samples": len(training),
            "best_cv_MAE": best_score,
            "best_parameters": best_params,
            "seeds": seeds,
            "artifacts": artifacts
        })

        export(pd.DataFrame(cv_records), "cv_results.csv")

        save_json(
            OUT / "model_registry_v2.json",
            registry
        )

    for name, kind, columns, grid in configs:

        fit_model(
            name, kind, columns, grid,
            train, val
        )

    print("[5/6] Training matched Ridge models...")

    fit_model(
        "Ridge_current_matched",
        "ridge",
        full,
        ridge_grid,
        train_matched,
        val_matched,
        matched_only=True
    )

    fit_model(
        "Ridge_history_matched",
        "ridge",
        full + history_features,
        ridge_grid,
        train_history,
        val_history,
        matched_only=True
    )

    print("[6/6] Exporting validation results...")

    result = pd.DataFrame(all_metrics).sort_values(
        ["evaluation_set", "MAE"]
    )

    predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    require(
        len(registry) == 13,
        "Model registry count mismatch"
    )

    require(
        not predictions.duplicated([
            "model", "evaluation_set", "sample_id"
        ]).any(),
        "Duplicate predictions"
    )

    regional_results = []

    for keys, group in predictions.groupby([
        "model", "evaluation_set", "region"
    ]):

        name, evaluation_set, region = keys

        regional_results.append({
            "model": name,
            "evaluation_set": evaluation_set,
            "region": region,
            **metrics(group["actual"], group["prediction"])
        })

    regional = pd.DataFrame(regional_results)

    export(result, "validation_metrics.csv")
    export(predictions, "validation_predictions.csv")
    export(regional, "validation_metrics_by_region.csv")
    export(pd.DataFrame(cv_records), "cv_results.csv")

    save_json(OUT / "model_registry_v2.json", registry)

    for path, expected in protected.items():
        require(
            sha256(path) == expected,
            f"Protected source changed: {path.name}"
        )

    best_tabular = result[
        result["evaluation_set"].eq("tabular")
    ].iloc[0]

    best_matched = result[
        result["evaluation_set"].eq("matched")
    ].iloc[0]

    summary = {
        "phase": "14A_V2_MACHINE_LEARNING",
        "models_trained": len(registry),
        "train_tabular_samples": len(train),
        "validation_tabular_samples": len(val),
        "train_matched_samples": len(train_matched),
        "validation_matched_samples": len(val_matched),
        "cv_folds": len(CV_YEARS),
        "cv_records": len(cv_records),
        "full_features": len(full),
        "reduced_features": len(reduced),
        "history_matched_features": len(full + history_features),
        "best_tabular_model": str(best_tabular["model"]),
        "best_tabular_MAE": float(best_tabular["MAE"]),
        "best_matched_model": str(best_matched["model"]),
        "best_matched_MAE": float(best_matched["MAE"]),
        "validation_prediction_rows": len(predictions),
        "target_history_used": False,
        "test_dataset_loaded_for_evaluation": False,
        "test_metrics_computed": False,
        "v1_model_modified": False,
        "retrospective_conditional_experiment": True,
        "protected_files_verified": len(protected),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "complete": True,
        "model_path": str(MODELS),
        "report_path": str(OUT)
    }

    save_json(OUT / "summary.json", summary)

    report = (
        json.dumps(summary, ensure_ascii=False, indent=2)
        + "\n\nVALIDATION METRICS\n"
        + result.round(6).to_string(index=False)
        + "\n\nBEST MATCHED MODEL BY REGION\n"
        + regional[
            regional["model"].eq(best_matched["model"])
            & regional["evaluation_set"].eq("matched")
        ].round(6).to_string(index=False)
    )

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        report, encoding="utf-8"
    )

    files = [
        p for folder in [OUT, MODELS]
        for p in folder.iterdir()
        if p.is_file()
    ]

    save_json(OUT / "output_manifest.json", [
        {
            "file": str(p),
            "bytes": p.stat().st_size,
            "sha256": sha256(p)
        }
        for p in files
    ])

    print(report)
    print("\nSTATUS: V2 MACHINE LEARNING COMPLETE")

try:
    main()
except Exception:
    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        traceback.format_exc(),
        encoding="utf-8"
    )
    raise
finally:
    report = OUT / "REPORT_TO_CHATGPT.txt"

    if report.exists():
        shutil.copyfile(
            report,
            ROOT / "reports" / "REPORT_TO_CHATGPT.txt"
        )
