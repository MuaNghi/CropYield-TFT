from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

PREV = ROOT / "reports" / "phase13a" / "20261223_090518_398605"
DATA = ROOT / "data" / "integrated_v2" / "20261223_090518_398605"

OUT = ROOT / "reports" / "phase13b" / RUN
OUT.mkdir(parents=True)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def export(df, name):
    df.to_csv(
        OUT / name,
        index=False,
        encoding="utf-8-sig"
    )

def main():
    print("PHASE 13B - V2 EXPERIMENT PREFLIGHT")

    print("[1/6] Verifying integrated dataset...")

    protected = {}

    for item in read_json(PREV / "output_manifest.json"):
        path = Path(item["file"])

        require(
            sha256(path) == item["sha256"],
            f"Checksum mismatch: {path.name}"
        )

        protected[path] = item["sha256"]

    panel = pd.read_csv(
        DATA / "integrated_panel_candidate.csv"
    )

    windows = pd.read_csv(
        DATA / "temporal_window_manifest_candidate.csv"
    )

    schema = read_json(
        DATA / "feature_schema_v2_candidate.json"
    )

    numeric = schema["numeric_features"]
    categorical = schema["categorical_features"]
    features = numeric + categorical
    target = schema["target"]

    require(len(panel) == 1110, "Panel size mismatch")
    require(len(windows) == 877, "Window count mismatch")
    require(len(features) == 27, "Feature count mismatch")
    require(len(set(features)) == 27, "Duplicate features")

    require(
        panel["sample_id"].is_unique,
        "Duplicate sample ID"
    )

    require(
        not panel.duplicated(["series_id", "year"]).any(),
        "Duplicate series-year"
    )

    print("[2/6] Checking feature allowlist...")

    forbidden = {
        target,
        "sample_id",
        "series_id",
        "split",
        "source_dataset",
        "label_evidence_status",
        "soil_conditional_review",
        "area_unit_verified",
        "target_available",
        "feature_complete",
        "tabular_candidate"
    }

    require(
        not set(features).intersection(forbidden),
        "Forbidden model feature detected"
    )

    suspicious = [
        c for c in features
        if any(
            token in c.lower()
            for token in [
                "yield", "target", "production",
                "reference_yield", "label_evidence"
            ]
        )
    ]

    require(not suspicious, "Potential target leakage")

    require(
        [c for c in features if "area" in c.lower()]
        == ["area_lag2_ha"],
        "Unexpected cultivation feature"
    )

    split_expected = np.select(
        [
            panel["year"].le(2019),
            panel["year"].between(2020, 2021)
        ],
        ["train", "validation"],
        default="test"
    )

    require(
        np.array_equal(panel["split"], split_expected),
        "Invalid chronological split"
    )

    print("[3/6] Validating temporal history...")

    lookup = panel.set_index("sample_id", drop=False)

    history_checks = 0
    cross_series = 0
    invalid_years = 0
    future_history = 0
    missing_history_features = 0

    for row in windows.itertuples(index=False):

        current = lookup.loc[row.target_sample_id]

        require(
            current["split"] == row.split,
            "Window split mismatch"
        )

        require(
            current["year"] == row.target_year,
            "Window target year mismatch"
        )

        require(
            bool(current["tabular_candidate"]),
            "Invalid target row"
        )

        require(
            current["series_id"] == row.series_id,
            "Target series mismatch"
        )

        for lag, sample_id in [
            (3, row.encoder_t3_sample_id),
            (2, row.encoder_t2_sample_id),
            (1, row.encoder_t1_sample_id)
        ]:

            history = lookup.loc[sample_id]

            history_checks += 1

            cross_series += int(
                history["series_id"] != current["series_id"]
            )

            invalid_years += int(
                history["year"] != current["year"] - lag
            )

            future_history += int(
                history["year"] >= current["year"]
            )

            missing_history_features += int(
                not bool(history["feature_complete"])
            )

    require(cross_series == 0, "Cross-series history")
    require(invalid_years == 0, "Nonconsecutive history")
    require(future_history == 0, "Future history leakage")

    require(
        missing_history_features == 0,
        "Incomplete encoder features"
    )

    print("[4/6] Checking area source and conversion...")

    harm_path = (
        ROOT / "data" / "external" / "mekong_harmonized"
        / "20261223_090119_328447"
        / "mekong_harmonized_candidate.csv"
    )

    protected[harm_path] = sha256(harm_path)

    harm = pd.read_csv(harm_path)

    area_source = harm.set_index(
        ["province", "season", "year"]
    )["area_original"]

    lag_checks = 0

    for row in harm.itertuples(index=False):

        if pd.isna(row.area_lag2_original):
            continue

        key = (
            row.province,
            row.season,
            int(row.year) - 2
        )

        require(
            key in area_source.index,
            "Missing area lag source"
        )

        require(
            np.isclose(
                row.area_lag2_original,
                area_source.loc[key],
                rtol=0,
                atol=1e-9
            ),
            "Incorrect area lag"
        )

        require(
            np.isclose(
                row.area_lag2_ha_candidate,
                row.area_lag2_original * 1000,
                rtol=0,
                atol=1e-6
            ),
            "Incorrect candidate conversion"
        )

        lag_checks += 1

    # Read V1 cultivation source for unit evidence.

    cultivation_script = (
        ROOT / "scripts" / "phase03a_collect_cultivation.py"
    )

    protected[cultivation_script] = sha256(cultivation_script)

    lines = cultivation_script.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    indexes = set()

    for i, line in enumerate(lines):

        if any(
            token in line.lower()
            for token in [
                "1000", "1_000", "thousand",
                "area_unit", "production_unit",
                "ngh\u00ecn", "ng\u00e0n"
            ]
        ):
            indexes.update(
                range(
                    max(0, i-2),
                    min(len(lines), i+3)
                )
            )

    unit_context = "\n".join(
        f"{i+1}: {lines[i]}"
        for i in sorted(indexes)
    )

    (OUT / "v1_area_unit_evidence.txt").write_text(
        unit_context,
        encoding="utf-8"
    )

    print("[5/6] Train-only exploratory analysis...")

    train = pd.read_csv(
        DATA / "tabular_train_candidate.csv"
    )

    require(len(train) == 786, "Train count mismatch")

    require(
        train["year"].le(2019).all(),
        "Non-train rows in EDA"
    )

    require(
        np.isfinite(train[numeric + [target]]).all().all(),
        "Invalid train numeric values"
    )

    require(
        train[categorical].notna().all().all(),
        "Missing train categories"
    )

    expected_train = panel[
        panel["split"].eq("train")
        & panel["tabular_candidate"]
    ]

    require(
        set(train["sample_id"])
        == set(expected_train["sample_id"]),
        "Train sample mismatch"
    )

    require(
        train["sample_id"].is_unique,
        "Duplicate train sample"
    )

    train_stats = train[
        numeric + [target]
    ].describe().T.reset_index()

    train_stats = train_stats.rename(
        columns={"index": "feature"}
    )

    export(train_stats, "train_numeric_statistics.csv")

    regional_stats = train.groupby("region").agg(
        samples=("sample_id", "size"),
        target_mean=(target, "mean"),
        target_std=(target, "std"),
        target_min=(target, "min"),
        target_max=(target, "max"),
        area_min=("area_lag2_ha", "min"),
        area_median=("area_lag2_ha", "median"),
        area_max=("area_lag2_ha", "max")
    ).reset_index()

    export(regional_stats, "train_regional_statistics.csv")

    correlations = train[
        numeric + [target]
    ].corr()[target].drop(target)

    correlations = correlations.rename(
        "pearson_correlation"
    ).reset_index()

    correlations = correlations.rename(
        columns={"index": "feature"}
    )

    export(correlations, "train_target_correlations.csv")

    constants = [
        c for c in features
        if train[c].nunique(dropna=False) <= 1
    ]

    soil_cols = [
        c for c in numeric
        if c.startswith("soil_")
    ]

    static_variation = (
        train.groupby("province")[soil_cols]
        .nunique()
        .gt(1)
        .sum()
        .sum()
    )

    require(
        int(static_variation) == 0,
        "Unexpected static soil variation"
    )

    train_windows = windows[
        windows["split"].eq("train")
    ]

    require(
        len(train_windows) == 641,
        "Temporal train count mismatch"
    )

    print("[6/6] Saving experiment protocol...")

    protocol = {
        "version": "V2_candidate",
        "numeric_features": numeric,
        "categorical_features": categorical,
        "target": target,
        "encoder_length": 3,
        "decoder_length": 1,
        "seeds": [42, 43, 44],
        "quantiles": [0.1, 0.5, 0.9],
        "primary_selection_metric": "MAE",
        "secondary_metrics": [
            "RMSE", "R2", "MAPE"
        ],
        "train_end": 2019,
        "validation_years": [2020, 2021],
        "test_years": [2022, 2023, 2024],
        "preprocessing_fit_on_train_only": True,
        "target_history_allowed": False,
        "test_based_model_selection": False,
        "test_metrics_computed": False,
        "matched_sample_comparison_required": True,
        "region_specific_evaluation_required": True,
        "extreme_targets_retained": True,
        "rainfall_clipping": False,
        "area_unit_metadata_verified": False,
        "combined_season_protocol_approved": False,
        "soil_exception_approved": False,
        "historical_publication_vintage_verified": False,
        "retrospective_evaluation": True,
        "training_approved": False
    }

    save_json(
        OUT / "experiment_protocol_v2_candidate.json",
        protocol
    )

    for path, expected in protected.items():
        require(
            sha256(path) == expected,
            f"Protected file changed: {path.name}"
        )

    summary = {
        "phase": "13B_V2_EXPERIMENT_PREFLIGHT",
        "integrated_rows": len(panel),
        "numeric_features": len(numeric),
        "categorical_features": len(categorical),
        "temporal_windows_checked": len(windows),
        "history_references_checked": history_checks,
        "cross_series_history": cross_series,
        "invalid_history_years": invalid_years,
        "future_history_rows": future_history,
        "missing_history_features": missing_history_features,
        "area_lag_checks_passed": lag_checks,
        "forbidden_model_features": len(suspicious),
        "train_tabular_samples": len(train),
        "train_temporal_samples": len(train_windows),
        "constant_train_features": constants,
        "static_soil_variation_errors": int(static_variation),
        "eda_train_only": True,
        "validation_target_statistics_computed": False,
        "test_target_statistics_computed": False,
        "scaling_performed": False,
        "area_unit_metadata_verified": False,
        "combined_season_protocol_approved": False,
        "soil_exception_approved": False,
        "structural_preflight_pass": True,
        "training_approved": False,
        "v1_model_modified": False,
        "protected_files_verified": len(protected),
        "complete": True,
        "report_path": str(OUT)
    }

    save_json(OUT / "summary.json", summary)

    report = (
        json.dumps(summary, ensure_ascii=False, indent=2)
        + "\n\nTRAIN REGIONAL STATISTICS\n"
        + regional_stats.to_string(index=False)
        + "\n\nTRAIN TARGET CORRELATIONS\n"
        + correlations.to_string(index=False)
        + "\n\nV1 AREA UNIT EVIDENCE\n"
        + unit_context[:8000]
    )

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        report,
        encoding="utf-8"
    )

    files = [
        p for p in OUT.iterdir()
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
    print("\nSTATUS: STRUCTURAL PREFLIGHT PASSED")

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
