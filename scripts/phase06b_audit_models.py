import json
import hashlib
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


ROOT = Path(r"D:\CropYield-TFT")

SOURCE = (
    ROOT / "reports" / "phase06"
    / "20261218_080327_765220"
)

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

REPORT = (
    ROOT / "reports" / "phase06b"
    / RUN_ID
)

TARGET = "yield_ton_ha"

GROUPS = [
    "province",
    "season"
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_json(path):
    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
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


def save_csv(data, name):
    data.to_csv(
        REPORT / name,
        index=False,
        encoding="utf-8-sig"
    )


def save_json(data, name):
    (REPORT / name).write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


print("=" * 70)
print("PHASE 06B - MODEL GENERALIZATION AUDIT")
print("TRAIN AND VALIDATION ONLY")
print("=" * 70)


# ============================================================
# 1. LOAD AND VERIFY PREVIOUS RESULTS
# ============================================================

print("\n[1/6] Verifying source files...")

previous = load_json(
    SOURCE / "summary.json"
)

require(
    previous["complete"] is True,
    "Phase 06 has not completed"
)

require(
    previous["test_evaluated"] is False,
    "Unexpected test evaluation"
)

source_manifest = load_json(
    SOURCE / "source_manifest.json"
)

paths = {}

for item in source_manifest:

    path = Path(item["path"])

    require(
        path.is_file(),
        f"Missing source: {path}"
    )

    require(
        sha256_file(path)
        == item["sha256"],
        f"SHA256 mismatch: {path.name}"
    )

    paths[item["name"]] = path

    print(f"{path.name}: SHA256 PASS")

train = pd.read_csv(
    paths["tabular_train.csv"],
    encoding="utf-8-sig"
)

val = pd.read_csv(
    paths["tabular_validation.csv"],
    encoding="utf-8-sig"
)

schema = load_json(
    paths["feature_schema.json"]
)

registry = load_json(
    SOURCE / "model_registry.json"
)

saved_predictions = pd.read_csv(
    SOURCE / "validation_predictions.csv",
    encoding="utf-8-sig"
)

saved_metrics = pd.read_csv(
    SOURCE / "validation_metrics.csv",
    encoding="utf-8-sig"
)

require(
    len(train) == 220
    and len(val) == 44,
    "Unexpected data dimensions"
)

require(
    set(train["split"]) == {"train"}
    and set(val["split"]) == {"validation"},
    "Invalid data splits"
)

require(
    train["sample_id"].is_unique
    and val["sample_id"].is_unique,
    "Duplicate sample IDs"
)

require(
    len(registry) == 11,
    "Expected 11 saved models"
)

require(
    len(saved_predictions) == 484,
    "Unexpected number of predictions"
)

REPORT.mkdir(
    parents=True,
    exist_ok=False
)


# ============================================================
# 2. VERIFY SAVED MODELS AND PREDICTIONS
# ============================================================

print("\n[2/6] Reproducing validation predictions...")

audit_rows = []
importance_rows = []

for entry in registry:

    name = entry["model"]
    feature_set = entry["feature_set"]

    path = Path(entry["path"])

    require(
        path.is_file(),
        f"Missing model: {path}"
    )

    require(
        sha256_file(path)
        == entry["sha256"],
        f"Model checksum failed: {name}"
    )

    if path.suffix == ".json":

        model = load_json(path)

        columns = model["group_columns"]

        if not columns:

            prediction = np.full(
                len(val),
                model["global_mean"]
            )

        else:

            lookup = pd.DataFrame(
                model["group_means"]
            )

            joined = val[
                columns
            ].merge(
                lookup,
                on=columns,
                how="left",
                sort=False,
                validate="many_to_one"
            )

            prediction = (
                joined["group_mean"]
                .fillna(model["global_mean"])
                .to_numpy(dtype=float)
            )

    else:

        model = joblib.load(path)

        prediction = model.predict(
            val[entry["input_features"]]
        )

        if name in [
            "RandomForest",
            "XGBoost"
        ]:

            transformed_names = (
                model.named_steps[
                    "preprocess"
                ].get_feature_names_out()
            )

            model_importance = (
                model.named_steps[
                    "regressor"
                ].feature_importances_
            )

            for feature, importance in zip(
                transformed_names,
                model_importance
            ):

                importance_rows.append({
                    "model": name,
                    "feature_set": feature_set,
                    "transformed_feature":
                        str(feature),
                    "importance":
                        float(importance)
                })

    saved = saved_predictions[
        (saved_predictions["model"] == name)
        &
        (
            saved_predictions["feature_set"]
            == feature_set
        )
    ]

    require(
        len(saved) == 44,
        f"Missing predictions: {name}"
    )

    require(
        saved["sample_id"].is_unique,
        f"Duplicate predictions: {name}"
    )

    require(
        set(saved["sample_id"])
        == set(val["sample_id"]),
        f"Sample mismatch: {name}"
    )

    aligned = saved.set_index(
        "sample_id"
    ).loc[
        val["sample_id"]
    ]

    require(
        np.allclose(
            aligned[TARGET].to_numpy(),
            val[TARGET].to_numpy(),
            atol=1e-10,
            rtol=0
        ),
        f"Target mismatch: {name}"
    )

    difference = float(
        np.max(
            np.abs(
                np.asarray(prediction)
                - aligned[
                    "predicted_yield"
                ].to_numpy()
            )
        )
    )

    require(
        difference <= 1e-6,
        f"Prediction mismatch: {name}"
    )

    mae = float(
        mean_absolute_error(
            val[TARGET],
            prediction
        )
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                val[TARGET],
                prediction
            )
        )
    )

    r2 = float(
        r2_score(
            val[TARGET],
            prediction
        )
    )

    recorded = saved_metrics[
        (saved_metrics["model"] == name)
        &
        (
            saved_metrics["feature_set"]
            == feature_set
        )
    ]

    require(
        len(recorded) == 1,
        "Missing metric record"
    )

    for value, column in [
        (mae, "validation_mae"),
        (rmse, "validation_rmse"),
        (r2, "validation_r2")
    ]:

        require(
            abs(
                value
                - float(
                    recorded[column].iloc[0]
                )
            ) <= 1e-6,
            f"Metric mismatch: {name}/{column}"
        )

    audit_rows.append({
        "model": name,
        "feature_set": feature_set,
        "sha256_pass": True,
        "predictions_reproduced": True,
        "max_absolute_difference":
            difference,
        "validation_mae": mae,
        "validation_rmse": rmse,
        "validation_r2": r2
    })

    print(
        f"{name:22s} | "
        f"{feature_set:16s} | "
        f"PASS | MAE={mae:.4f}"
    )

model_audit = pd.DataFrame(
    audit_rows
)

save_csv(
    model_audit,
    "model_reproducibility.csv"
)


# ============================================================
# 3. ANALYZE PREDICTION ERRORS
# ============================================================

print("\n[3/6] Analyzing model errors...")

errors = saved_predictions.copy()

errors["signed_error"] = (
    errors["predicted_yield"]
    - errors[TARGET]
)

errors["absolute_error"] = (
    errors["signed_error"].abs()
)

errors["squared_error"] = (
    errors["signed_error"] ** 2
)


def group_error(columns):

    result = (
        errors.groupby(
            [
                "model",
                "feature_set"
            ] + columns,
            as_index=False
        )
        .agg(
            samples=(
                "sample_id", "size"
            ),
            mae=(
                "absolute_error", "mean"
            ),
            mse=(
                "squared_error", "mean"
            ),
            bias=(
                "signed_error", "mean"
            ),
            max_absolute_error=(
                "absolute_error", "max"
            )
        )
    )

    result["rmse"] = np.sqrt(
        result["mse"]
    )

    return result


season_errors = group_error(
    ["season"]
)

year_errors = group_error(
    ["year"]
)

province_errors = group_error(
    ["province"]
)

year_season_errors = group_error(
    ["year", "season"]
)

save_csv(
    season_errors,
    "errors_by_season.csv"
)

save_csv(
    year_errors,
    "errors_by_year.csv"
)

save_csv(
    province_errors,
    "errors_by_province.csv"
)

save_csv(
    year_season_errors,
    "errors_by_year_season.csv"
)

worst_predictions = (
    errors.sort_values(
        "absolute_error",
        ascending=False
    )
    .groupby(
        ["model", "feature_set"],
        sort=False
    )
    .head(5)
)

save_csv(
    worst_predictions,
    "worst_validation_predictions.csv"
)

focus = year_season_errors[
    year_season_errors["model"].isin(
        [
            "Ridge",
            "RandomForest",
            "XGBoost"
        ]
    )
    &
    (
        year_season_errors["feature_set"]
        == "full"
    )
]

print("\nERRORS BY YEAR AND SEASON:")

print(
    focus[
        [
            "model",
            "year",
            "season",
            "samples",
            "mae",
            "bias"
        ]
    ].round(4).to_string(index=False)
)


# ============================================================
# 4. CHECK FEATURE DISTRIBUTION SHIFT
# ============================================================

print("\n[4/6] Checking temporal feature shift...")

dynamic_features = (
    schema["weather_aggregate_features"]
    + schema["cultivation_features"]
)

shift_rows = []

for feature in dynamic_features:

    reference = (
        train.groupby(GROUPS)[feature]
        .agg([
            "mean",
            "std",
            "min",
            "max"
        ])
        .reset_index()
    )

    frame = val[
        [
            "sample_id",
            "province",
            "season",
            "year",
            feature
        ]
    ].merge(
        reference,
        on=GROUPS,
        how="left",
        validate="many_to_one"
    )

    require(
        not frame[
            ["mean", "std", "min", "max"]
        ].isna().any().any(),
        f"Missing training reference: {feature}"
    )

    values = frame[
        feature
    ].to_numpy(dtype=float)

    means = frame[
        "mean"
    ].to_numpy(dtype=float)

    standard_deviations = frame[
        "std"
    ].to_numpy(dtype=float)

    valid_std = (
        standard_deviations > 1e-8
    )

    z_scores = np.full(
        len(frame),
        np.nan
    )

    np.divide(
        values - means,
        standard_deviations,
        out=z_scores,
        where=valid_std
    )

    outside_range = (
        (
            values
            < frame["min"].to_numpy() - 1e-8
        )
        |
        (
            values
            > frame["max"].to_numpy() + 1e-8
        )
    )

    for i, (_, row) in enumerate(
        frame.iterrows()
    ):

        shift_rows.append({
            "sample_id": row["sample_id"],
            "province": row["province"],
            "season": row["season"],
            "year": int(row["year"]),
            "feature": feature,
            "validation_value":
                float(values[i]),
            "training_group_mean":
                float(means[i]),
            "training_group_min":
                float(row["min"]),
            "training_group_max":
                float(row["max"]),
            "outside_training_range":
                bool(outside_range[i]),
            "z_score":
                float(z_scores[i]),
            "absolute_z_above_2":
                bool(
                    np.isfinite(z_scores[i])
                    and abs(z_scores[i]) > 2
                ),
            "constant_group_changed":
                bool(
                    not valid_std[i]
                    and not np.isclose(
                        values[i],
                        means[i],
                        rtol=0,
                        atol=1e-8
                    )
                )
        })

shift_detail = pd.DataFrame(
    shift_rows
)

shift_summary = (
    shift_detail.groupby(
        "feature",
        as_index=False
    )
    .agg(
        samples=(
            "sample_id", "size"
        ),
        outside_range=(
            "outside_training_range", "sum"
        ),
        absolute_z_above_2=(
            "absolute_z_above_2", "sum"
        ),
        constant_group_changed=(
            "constant_group_changed", "sum"
        )
    )
)

shift_summary["outside_range_pct"] = (
    100
    * shift_summary["outside_range"]
    / shift_summary["samples"]
)

shift_summary = shift_summary.sort_values(
    "outside_range_pct",
    ascending=False
)

save_csv(
    shift_detail,
    "feature_shift_details.csv"
)

save_csv(
    shift_summary,
    "feature_shift_summary.csv"
)

print("\nTOP FEATURE SHIFT FLAGS:")

print(
    shift_summary.head(10)
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 5. TREE FEATURE IMPORTANCE
# ============================================================

print("\n[5/6] Inspecting tree feature importance...")

importance = pd.DataFrame(
    importance_rows
)

importance = importance.sort_values(
    "importance",
    ascending=False
)

top_importance = importance.groupby(
    ["model", "feature_set"],
    sort=False
).head(10)

save_csv(
    importance,
    "tree_feature_importance.csv"
)

save_csv(
    top_importance,
    "top_tree_feature_importance.csv"
)

print(
    top_importance.groupby(
        ["model", "feature_set"],
        sort=False
    ).head(5)
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 6. FINAL SUMMARY
# ============================================================

print("\n[6/6] Exporting final audit summary...")

summary = {
    "phase": "06B_MODEL_AUDIT",

    "source_phase06": str(SOURCE),

    "models_verified": len(model_audit),

    "model_checksum_failures": 0,

    "prediction_reproduction_failures": 0,

    "maximum_prediction_difference": float(
        model_audit[
            "max_absolute_difference"
        ].max()
    ),

    "training_samples": len(train),

    "validation_samples": len(val),

    "validation_predictions_verified":
        len(saved_predictions),

    "test_samples_loaded": 0,

    "dynamic_features_examined":
        len(dynamic_features),

    "largest_shift_feature":
        str(
            shift_summary.iloc[0]["feature"]
        ),

    "largest_shift_outside_range_pct":
        float(
            shift_summary.iloc[0][
                "outside_range_pct"
            ]
        ),

    "models_retrained": 0,

    "dataset_modified": False,

    "feature_shift_flags_are_descriptive":
        True,

    "complete": True,

    "report_path": str(REPORT)
}

save_json(
    summary,
    "summary.json"
)

print("\n" + "=" * 70)

print("FINAL MODEL AUDIT SUMMARY")

print("=" * 70)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\nSTATUS: MODEL AUDIT PASS")
print("TEST DATA REMAINS UNTOUCHED")

print("=" * 70)
