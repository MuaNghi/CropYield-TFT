import json
import hashlib
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import sklearn
import xgboost

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.linear_model import (
    LinearRegression,
    Ridge
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\CropYield-TFT")

PHASE04 = (
    ROOT / "reports" / "phase04a"
    / "20261218_075710_601516"
)

PHASE05 = (
    ROOT / "reports" / "phase05"
    / "20261218_075930_490947"
)

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

REPORT = (
    ROOT / "reports" / "phase06" / RUN_ID
)

MODELS = (
    ROOT / "models" / "phase06" / RUN_ID
)

TARGET = "yield_ton_ha"
SEED = 42
CV_YEARS = [2016, 2017, 2018, 2019]

np.random.seed(SEED)

results = []
fold_results = []
prediction_frames = []
model_registry = []


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def save_json(data, path):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def save_csv(df, path):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def metrics(y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=float
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float
    )

    require(
        np.isfinite(y_pred).all(),
        "Non-finite model predictions"
    )

    return {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred
                )
            )
        ),

        "r2": float(
            r2_score(y_true, y_pred)
        ),

        "mape_pct": float(
            np.mean(
                np.abs(
                    (y_true - y_pred) / y_true
                )
            ) * 100
        )
    }


print("=" * 70)
print("PHASE 06 - MACHINE LEARNING BASELINES")
print("TEST DATA REMAINS UNTOUCHED")
print("=" * 70)


# ============================================================
# 1. VERIFY DATA AND EDA
# ============================================================

print("\n[1/7] Verifying previous phases...")

summary04 = load_json(
    PHASE04 / "summary.json"
)

summary05 = load_json(
    PHASE05 / "summary.json"
)

require(
    summary04["complete"] is True,
    "Phase 04A has not passed"
)

require(
    summary05["complete"] is True,
    "Phase 05 has not passed"
)

require(
    Path(summary05["source_phase04_report"])
    == PHASE04,
    "EDA source dataset mismatch"
)

require(
    summary05["analysis_scope"] == "train_only"
    and summary05["test_labels_loaded"] == 0,
    "Invalid EDA protocol"
)

DATA = Path(
    summary04["processed_path"]
)

manifest = {
    item["name"]: item["sha256"]
    for item in load_json(
        PHASE04 / "output_manifest.json"
    )
}

verified_files = []

for name in [
    "tabular_train.csv",
    "tabular_validation.csv",
    "feature_schema.json"
]:

    path = DATA / name

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    digest = sha256_file(path)

    require(
        digest == manifest.get(name),
        f"SHA256 mismatch: {name}"
    )

    verified_files.append({
        "name": name,
        "path": str(path),
        "sha256": digest
    })

    print(f"{name}: SHA256 PASS")

schema = load_json(
    DATA / "feature_schema.json"
)


# ============================================================
# 2. LOAD TRAIN AND VALIDATION ONLY
# ============================================================

print("\n[2/7] Loading training and validation data...")

train = pd.read_csv(
    DATA / "tabular_train.csv",
    encoding="utf-8-sig"
).reset_index(drop=True)

val = pd.read_csv(
    DATA / "tabular_validation.csv",
    encoding="utf-8-sig"
).reset_index(drop=True)

require(
    len(train) == 220,
    "Unexpected training sample count"
)

require(
    len(val) == 44,
    "Unexpected validation sample count"
)

require(
    set(train["split"]) == {"train"},
    "Unexpected training split"
)

require(
    set(val["split"]) == {"validation"},
    "Unexpected validation split"
)

require(
    set(train["year"]) == set(range(2010, 2020)),
    "Training year range mismatch"
)

require(
    set(val["year"]) == {2020, 2021},
    "Validation year range mismatch"
)

require(
    train["sample_id"].is_unique
    and val["sample_id"].is_unique,
    "Duplicate sample IDs"
)

require(
    not set(train["sample_id"])
    & set(val["sample_id"]),
    "Train-validation overlap"
)

require(
    train["year"].max() < val["year"].min(),
    "Temporal split overlap"
)

FULL_NUM = schema["numeric_features"]
CAT = schema["categorical_features"]

DROP_REDUCED = [
    "rainfall_total",
    "solar_total",
    "weather_days",
    "temp_std",
    "temp_mean",
    "soil_silt_pct"
]

require(
    len(FULL_NUM) == 24
    and len(CAT) == 2,
    "Unexpected feature schema"
)

require(
    set(DROP_REDUCED).issubset(FULL_NUM),
    "Reduced feature columns not found"
)

REDUCED_NUM = [
    column for column in FULL_NUM
    if column not in DROP_REDUCED
]

FEATURE_SETS = {
    "calendar": ["year"],
    "full": FULL_NUM,
    "reduced": REDUCED_NUM
}

for frame in [train, val]:

    require(
        not frame[
            FULL_NUM + CAT + [TARGET]
        ].isna().any().any(),
        "Missing model inputs"
    )

    require(
        np.isfinite(
            frame[FULL_NUM + [TARGET]]
            .to_numpy(dtype=float)
        ).all(),
        "Invalid numeric data"
    )

    require(
        (frame[TARGET] > 0).all(),
        "Non-positive yield target"
    )

require(
    TARGET not in FULL_NUM + CAT,
    "Target leakage detected"
)

REPORT.mkdir(
    parents=True,
    exist_ok=False
)

MODELS.mkdir(
    parents=True,
    exist_ok=False
)

print("Training samples:", len(train))
print("Validation samples:", len(val))
print("Test samples loaded: 0")
print("Full features:", len(FULL_NUM) + len(CAT))
print(
    "Reduced features:",
    len(REDUCED_NUM) + len(CAT)
)

save_json(
    FEATURE_SETS,
    REPORT / "feature_sets.json"
)


# ============================================================
# 3. EXPANDING WINDOW CROSS-VALIDATION
# ============================================================

print("\n[3/7] Creating chronological CV folds...")

cv_folds = []
cv_manifest = []

for fold, year in enumerate(
    CV_YEARS,
    start=1
):

    fit_idx = np.flatnonzero(
        train["year"].to_numpy() < year
    )

    eval_idx = np.flatnonzero(
        train["year"].to_numpy() == year
    )

    require(
        len(eval_idx) == 22,
        f"Unexpected fold size: {year}"
    )

    require(
        train.iloc[fit_idx]["year"].max()
        < year,
        "Invalid chronological fold"
    )

    cv_folds.append(
        (fit_idx, eval_idx)
    )

    cv_manifest.append({
        "fold": fold,
        "fit_start_year": 2010,
        "fit_end_year": year - 1,
        "cv_year": year,
        "fit_samples": len(fit_idx),
        "cv_samples": len(eval_idx)
    })

    print(
        f"Fold {fold}: "
        f"2010-{year - 1} -> {year} | "
        f"{len(fit_idx)} train / "
        f"{len(eval_idx)} CV"
    )

save_csv(
    pd.DataFrame(cv_manifest),
    REPORT / "cv_folds.csv"
)


# ============================================================
# RESULT RECORDING
# ============================================================

def record_result(
    name,
    feature_set,
    cv_maes,
    train_predictions,
    val_predictions,
    elapsed,
    parameters
):

    train_scores = metrics(
        train[TARGET],
        train_predictions
    )

    val_scores = metrics(
        val[TARGET],
        val_predictions
    )

    row = {
        "model": name,
        "feature_set": feature_set,
        "cv_mae_mean": float(
            np.mean(cv_maes)
        ),
        "cv_mae_std": float(
            np.std(cv_maes)
        ),
        "train_mae":
            train_scores["mae"],

        "validation_mae":
            val_scores["mae"],

        "validation_rmse":
            val_scores["rmse"],

        "validation_r2":
            val_scores["r2"],

        "validation_mape_pct":
            val_scores["mape_pct"],

        "fit_seconds": float(elapsed),

        "best_params": json.dumps(
            parameters,
            ensure_ascii=False
        )
    }

    results.append(row)

    for year, score in zip(
        CV_YEARS,
        cv_maes
    ):
        fold_results.append({
            "model": name,
            "feature_set": feature_set,
            "cv_year": year,
            "mae": float(score)
        })

    predictions = val[
        [
            "sample_id",
            "province",
            "year",
            "season",
            TARGET
        ]
    ].copy()

    predictions["model"] = name
    predictions["feature_set"] = feature_set

    predictions["predicted_yield"] = (
        val_predictions
    )

    predictions["residual"] = (
        predictions[TARGET]
        - predictions["predicted_yield"]
    )

    predictions["absolute_error"] = (
        predictions["residual"].abs()
    )

    prediction_frames.append(
        predictions
    )

    print(
        f"CV MAE={row['cv_mae_mean']:.4f} | "
        f"VAL MAE={row['validation_mae']:.4f} | "
        f"RMSE={row['validation_rmse']:.4f} | "
        f"R2={row['validation_r2']:.4f}"
    )


# ============================================================
# 4. HISTORICAL MEAN BASELINES
# ============================================================

print("\n[4/7] Training historical mean baselines...")

NAIVE_CONFIGS = {
    "GlobalMean": [],
    "SeasonMean": ["season"],
    "ProvinceSeasonMean": [
        "province",
        "season"
    ]
}


def fit_mean_baseline(frame, group_columns):

    mean_value = float(
        frame[TARGET].mean()
    )

    table = None

    if group_columns:

        table = (
            frame.groupby(
                group_columns,
                as_index=False
            )[TARGET]
            .mean()
            .rename(
                columns={
                    TARGET: "group_mean"
                }
            )
        )

    return mean_value, table


def predict_mean_baseline(
    frame,
    group_columns,
    global_mean,
    table
):

    if not group_columns:

        return np.full(
            len(frame),
            global_mean
        )

    joined = frame[
        group_columns
    ].merge(
        table,
        on=group_columns,
        how="left",
        sort=False,
        validate="many_to_one"
    )

    return (
        joined["group_mean"]
        .fillna(global_mean)
        .to_numpy(dtype=float)
    )


for name, columns in NAIVE_CONFIGS.items():

    print(f"\nTraining {name}...")

    start = time.perf_counter()

    cv_maes = []

    for fit_idx, eval_idx in cv_folds:

        fold_train = train.iloc[fit_idx]
        fold_val = train.iloc[eval_idx]

        mean_value, table = fit_mean_baseline(
            fold_train,
            columns
        )

        prediction = predict_mean_baseline(
            fold_val,
            columns,
            mean_value,
            table
        )

        cv_maes.append(
            float(
                mean_absolute_error(
                    fold_val[TARGET],
                    prediction
                )
            )
        )

    mean_value, table = fit_mean_baseline(
        train,
        columns
    )

    train_prediction = predict_mean_baseline(
        train,
        columns,
        mean_value,
        table
    )

    val_prediction = predict_mean_baseline(
        val,
        columns,
        mean_value,
        table
    )

    model_path = MODELS / f"{name}.json"

    save_json({
        "model": name,
        "group_columns": columns,
        "global_mean": mean_value,
        "group_means": (
            table.to_dict("records")
            if table is not None
            else []
        ),
        "target_unit": "ton/ha",
        "fit_years": [2010, 2019]
    }, model_path)

    model_registry.append({
        "model": name,
        "feature_set": "historical_mean",
        "path": str(model_path),
        "sha256": sha256_file(model_path)
    })

    record_result(
        name,
        "historical_mean",
        cv_maes,
        train_prediction,
        val_prediction,
        time.perf_counter() - start,
        {}
    )


# ============================================================
# 5. MACHINE LEARNING PIPELINES
# ============================================================

print("\n[5/7] Training ML regression models...")


def make_encoder(drop=None):

    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            drop=drop
        )

    except TypeError:

        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
            drop=drop
        )


def make_pipeline(
    model,
    numeric_columns,
    scale_numeric,
    drop_category=None
):

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler()
                if scale_numeric
                else "passthrough",
                numeric_columns
            ),
            (
                "categorical",
                make_encoder(
                    drop_category
                ),
                CAT
            )
        ],
        remainder="drop"
    )

    return Pipeline([
        ("preprocess", preprocessor),
        ("regressor", model)
    ])


experiments = [
    {
        "name": "LinearRegression",
        "feature_set": "calendar",
        "model": LinearRegression(),
        "scale": True,
        "drop_category": "first",
        "grid": {}
    }
]

for feature_set in [
    "calendar",
    "full",
    "reduced"
]:

    experiments.append({
        "name": "Ridge",
        "feature_set": feature_set,

        "model": Ridge(),

        "scale": True,
        "drop_category": None,

        "grid": {
            "regressor__alpha": [
                0.1, 1.0, 10.0, 100.0
            ]
        }
    })

for feature_set in [
    "full",
    "reduced"
]:

    experiments.append({
        "name": "RandomForest",
        "feature_set": feature_set,

        "model": RandomForestRegressor(
            n_estimators=160,
            random_state=SEED,
            n_jobs=2,
            max_features=0.8
        ),

        "scale": False,
        "drop_category": None,

        "grid": {
            "regressor__max_depth": [
                3, 6, None
            ],
            "regressor__min_samples_leaf": [
                2, 5
            ]
        }
    })

    experiments.append({
        "name": "XGBoost",
        "feature_set": feature_set,

        "model": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=180,
            random_state=SEED,
            n_jobs=2,
            tree_method="hist",
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            verbosity=0
        ),

        "scale": False,
        "drop_category": None,

        "grid": {
            "regressor__max_depth": [
                2, 3
            ],
            "regressor__learning_rate": [
                0.03, 0.08
            ],
            "regressor__min_child_weight": [
                2, 5
            ]
        }
    })


for number, config in enumerate(
    experiments,
    start=1
):

    name = config["name"]
    feature_set = config["feature_set"]

    print(
        f"\n[{number}/{len(experiments)}] "
        f"{name} | {feature_set}"
    )

    start = time.perf_counter()

    numeric_columns = FEATURE_SETS[
        feature_set
    ]

    input_columns = (
        numeric_columns + CAT
    )

    X_train = train[input_columns]
    y_train = train[TARGET]

    X_val = val[input_columns]

    pipeline = make_pipeline(
        config["model"],
        numeric_columns,
        config["scale"],
        config["drop_category"]
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=config["grid"],
        scoring="neg_mean_absolute_error",
        cv=cv_folds,
        refit=True,
        n_jobs=1,
        error_score="raise",
        return_train_score=True
    )

    search.fit(
        X_train,
        y_train
    )

    best = search.best_estimator_

    cv_maes = [
        float(
            -search.cv_results_[
                f"split{i}_test_score"
            ][search.best_index_]
        )
        for i in range(len(cv_folds))
    ]

    require(
        np.isfinite(cv_maes).all(),
        "Invalid CV scores"
    )

    train_prediction = best.predict(
        X_train
    )

    val_prediction = best.predict(
        X_val
    )

    model_path = (
        MODELS
        / f"{name}_{feature_set}.joblib"
    )

    joblib.dump(
        best,
        model_path
    )

    reloaded = joblib.load(
        model_path
    )

    require(
        np.allclose(
            val_prediction,
            reloaded.predict(X_val),
            rtol=1e-7,
            atol=1e-8
        ),
        "Model reload verification failed"
    )

    model_registry.append({
        "model": name,
        "feature_set": feature_set,
        "input_features": input_columns,
        "path": str(model_path),
        "sha256": sha256_file(model_path),
        "best_params": search.best_params_,
        "reload_verified": True
    })

    save_csv(
        pd.DataFrame(
            search.cv_results_
        ),
        REPORT / (
            f"grid_search_{name}_"
            f"{feature_set}.csv"
        )
    )

    print(
        "Best parameters:",
        search.best_params_
    )

    record_result(
        name,
        feature_set,
        cv_maes,
        train_prediction,
        val_prediction,
        time.perf_counter() - start,
        search.best_params_
    )


# ============================================================
# 6. VALIDATION COMPARISON
# ============================================================

print("\n[6/7] Comparing validation performance...")

ranking = (
    pd.DataFrame(results)
    .sort_values("validation_mae")
    .reset_index(drop=True)
)

require(
    len(ranking) == 11,
    "Unexpected experiment count"
)

baseline_mae = float(
    ranking.loc[
        ranking["model"]
        == "ProvinceSeasonMean",
        "validation_mae"
    ].iloc[0]
)

require(
    baseline_mae > 0,
    "Invalid baseline MAE"
)

ranking["improvement_vs_group_mean_pct"] = (
    1 - ranking["validation_mae"] / baseline_mae
) * 100

ranking.insert(
    0,
    "validation_rank",
    range(1, len(ranking) + 1)
)

predictions = pd.concat(
    prediction_frames,
    ignore_index=True
)

require(
    len(predictions) == 44 * len(ranking),
    "Unexpected validation prediction count"
)

require(
    not predictions.duplicated([
        "sample_id",
        "model",
        "feature_set"
    ]).any(),
    "Duplicate validation predictions"
)

save_csv(
    ranking,
    REPORT / "validation_metrics.csv"
)

save_csv(
    pd.DataFrame(fold_results),
    REPORT / "cv_fold_metrics.csv"
)

save_csv(
    predictions,
    REPORT / "validation_predictions.csv"
)

best_row = ranking.iloc[0]

best_predictions = predictions[
    (predictions["model"]
     == best_row["model"])
    &
    (predictions["feature_set"]
     == best_row["feature_set"])
].copy()

save_csv(
    best_predictions,
    REPORT / "best_validation_predictions.csv"
)

print("\nVALIDATION LEADERBOARD:")

print(
    ranking[
        [
            "validation_rank",
            "model",
            "feature_set",
            "cv_mae_mean",
            "train_mae",
            "validation_mae",
            "validation_rmse",
            "validation_r2",
            "validation_mape_pct"
        ]
    ].round(4).to_string(index=False)
)

print(
    "\nProvince-season mean MAE:",
    round(baseline_mae, 4)
)


# ============================================================
# 7. EXPORT PLOTS AND FINAL REPORT
# ============================================================

print("\n[7/7] Exporting final report...")

plot_data = ranking.sort_values(
    "validation_mae",
    ascending=False
)

labels = (
    plot_data["model"]
    + " | "
    + plot_data["feature_set"]
)

fig, ax = plt.subplots(
    figsize=(11, 7)
)

ax.barh(
    labels,
    plot_data["validation_mae"],
    color="#278554"
)

ax.axvline(
    baseline_mae,
    color="#b04728",
    linestyle="--",
    label="Province-season mean"
)

ax.set_xlabel(
    "Validation MAE (ton/ha)"
)

ax.set_title(
    "Machine Learning Baselines - Validation"
)

ax.legend()
ax.grid(
    axis="x",
    alpha=0.2
)

fig.tight_layout()

fig.savefig(
    REPORT / "01_validation_mae.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

fig, ax = plt.subplots(
    figsize=(7, 7)
)

actual = best_predictions[
    TARGET
].to_numpy()

predicted = best_predictions[
    "predicted_yield"
].to_numpy()

lower = float(
    min(actual.min(), predicted.min())
)

upper = float(
    max(actual.max(), predicted.max())
)

ax.scatter(
    actual,
    predicted,
    color="#278554",
    alpha=0.8,
    edgecolor="white"
)

ax.plot(
    [lower, upper],
    [lower, upper],
    linestyle="--",
    color="#b04728",
    label="Perfect prediction"
)

ax.set_xlabel(
    "Actual yield (ton/ha)"
)

ax.set_ylabel(
    "Predicted yield (ton/ha)"
)

ax.set_title(
    f"{best_row['model']} - Validation"
)

ax.set_aspect(
    "equal",
    adjustable="box"
)

ax.grid(alpha=0.2)
ax.legend()
fig.tight_layout()

fig.savefig(
    REPORT / "02_best_actual_vs_predicted.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

save_json(
    verified_files,
    REPORT / "source_manifest.json"
)

save_json(
    model_registry,
    REPORT / "model_registry.json"
)

save_json({
    "python_model_frameworks": {
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__
    },

    "random_seed": SEED,
    "train_years": [2010, 2019],
    "validation_years": [2020, 2021],
    "held_out_test_years": [2022, 2024],

    "cv_years": CV_YEARS,

    "hyperparameter_selection":
        "Mean expanding-window CV MAE",

    "provisional_model_comparison":
        "Validation MAE",

    "test_accessed": False,

    "feature_sets": FEATURE_SETS,

    "categorical_features": CAT,

    "reduced_columns_excluded":
        DROP_REDUCED,

    "source_phase04_report": str(PHASE04),

    "source_phase05_report": str(PHASE05),

    "publication_vintage_verified": False,

    "final_test_evaluation_complete": False,

    "models_refitted_on_validation": False

}, REPORT / "experiment_protocol.json")

summary = {
    "phase": "06_ML_BASELINES",

    "training_samples": len(train),

    "validation_samples": len(val),

    "test_samples_loaded": 0,

    "cv_folds": len(cv_folds),

    "experiments_completed": len(ranking),

    "historical_mean_baselines": 3,

    "ml_experiments": len(experiments),

    "full_features": len(FULL_NUM) + len(CAT),

    "reduced_features":
        len(REDUCED_NUM) + len(CAT),

    "province_season_baseline_mae":
        baseline_mae,

    "best_validation_model":
        str(best_row["model"]),

    "best_validation_feature_set":
        str(best_row["feature_set"]),

    "best_cv_mae":
        float(best_row["cv_mae_mean"]),

    "best_validation_mae":
        float(best_row["validation_mae"]),

    "best_validation_rmse":
        float(best_row["validation_rmse"]),

    "best_validation_r2":
        float(best_row["validation_r2"]),

    "best_validation_mape_pct":
        float(best_row["validation_mape_pct"]),

    "improvement_vs_group_mean_pct":
        float(
            best_row[
                "improvement_vs_group_mean_pct"
            ]
        ),

    "saved_models": len(model_registry),

    "ml_model_portability_checks_passed": True,

    "validation_selection_provisional": True,

    "test_evaluated": False,

    "complete": True,

    "models_path": str(MODELS),

    "report_path": str(REPORT)
}

save_json(
    summary,
    REPORT / "summary.json"
)

print("\n" + "=" * 70)

print("FINAL ML BASELINE SUMMARY")

print("=" * 70)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\nSTATUS: ML BASELINE TRAINING COMPLETE")
print("TEST SET REMAINS UNTOUCHED")

print("=" * 70)
