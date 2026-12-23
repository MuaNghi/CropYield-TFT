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

OUT = ROOT / "reports" / "phase13a" / RUN
DATA = ROOT / "data" / "integrated_v2" / RUN

OUT.mkdir(parents=True)
DATA.mkdir(parents=True)

V1 = ROOT / "data" / "processed" / "20261218_075710_601516"

HARM = ROOT / "reports" / "phase12d5c" / "20261223_090119_328447"
WEATHER = ROOT / "reports" / "phase12d5d" / "20261223_090233_448346"
SOIL = ROOT / "reports" / "phase12d4d" / "20261223_085726_263342"

SOIL_COLS = [
    "soil_ph",
    "soil_soc_g_kg",
    "soil_nitrogen_g_kg",
    "soil_clay_pct",
    "soil_sand_pct",
    "soil_silt_pct"
]

WEATHER_COLS = [
    "weather_days",
    "temp_mean", "temp_std", "temp_max", "temp_min",
    "humidity_mean", "humidity_std",
    "rainfall_total", "rainfall_mean", "rain_days",
    "solar_mean", "solar_total",
    "wind_mean", "wind_max",
    "soil_moisture_mean", "soil_moisture_min"
]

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

def export(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")

def main():
    print("PHASE 13A - INTEGRATED V2 CANDIDATE")

    protected = {}

    print("[1/6] Verifying input manifests...")

    for folder in [HARM, WEATHER, SOIL]:
        for item in read_json(folder / "output_manifest.json"):
            path = Path(item["file"])

            require(
                sha256(path) == item["sha256"],
                f"Checksum mismatch: {path.name}"
            )

            protected[path] = item["sha256"]

    def source(filename):
        matches = [
            p for p in protected if p.name == filename
        ]
        require(
            len(matches) == 1,
            f"Missing or ambiguous source: {filename}"
        )
        return matches[0]

    harm = pd.read_csv(
        source("mekong_harmonized_candidate.csv")
    )

    weather = pd.read_csv(
        source("mekong_weather_features.csv")
    )

    soil = pd.read_csv(
        source("mekong_soil_static_features_candidate.csv")
    )

    quality = pd.read_csv(
        source("soil_quality_register.csv")
    )

    require(len(harm) == 780, "Invalid Mekong panel")
    require(len(weather) == 780, "Invalid weather features")
    require(len(soil) == 13, "Invalid soil features")

    print("[2/6] Reading V1 feature schema...")

    v1_path = V1 / "tabular_samples.csv"
    schema_path = V1 / "feature_schema.json"

    for path in [v1_path, schema_path]:
        protected[path] = sha256(path)

    schema = read_json(schema_path)
    north = pd.read_csv(v1_path)

    require(len(north) == 330, "Invalid V1 panel size")

    # Resolve the original target name without guessing values.

    target_candidates = [
        "yield_t_ha",
        "yield_ton_ha",
        "yield_tons_ha",
        "yield_tonnes_ha",
        "rice_yield_t_ha",
        "target_yield_t_ha",
        "target"
    ]

    target_matches = [
        c for c in target_candidates if c in north.columns
    ]

    require(
        len(target_matches) == 1,
        "V1 target resolution required. Columns: "
        + str(list(north.columns))
    )

    target_col = target_matches[0]

    # Resolve the two moisture names from actual V1 columns.

    moisture_mapping = {}

    for stat in ["mean", "min"]:
        candidate = f"soil_moisture_{stat}"

        matches = [
            c for c in north.columns
            if c.lower().endswith("_" + stat)
            and (
                "moisture" in c.lower()
                or "gwetroot" in c.lower() or "root_wetness" in c.lower()
            )
        ]

        require(
            len(matches) == 1,
            f"V1 moisture name unresolved: {stat}. "
            + str(list(north.columns))
        )

        moisture_mapping[candidate] = matches[0]

    weather = weather.rename(columns=moisture_mapping)

    weather_cols = [
        moisture_mapping.get(c, c)
        for c in WEATHER_COLS
    ]

    numeric = [
        "year",
        *weather_cols,
        "area_lag2_ha",
        *SOIL_COLS
    ]

    categorical = ["province", "season", "region"]

    require(len(numeric) == 24, "Numeric feature mismatch")

    require(
        set(numeric).issubset(north.columns),
        "V1 numeric schema mismatch: "
        + str(sorted(set(numeric) - set(north.columns)))
    )

    print("[3/6] Integrating Mekong features...")

    keys = ["sample_id", "province", "year", "season"]

    south = harm.merge(
        weather[keys + weather_cols],
        on=keys,
        how="left",
        validate="one_to_one"
    )

    south = south.merge(
        soil[["province"] + SOIL_COLS],
        on="province",
        how="left",
        validate="many_to_one"
    )

    south = south.merge(
        quality[["province", "soil_quality_status"]],
        on="province",
        how="left",
        validate="many_to_one"
    )

    south["region"] = "mekong_delta"

    south["target_yield"] = south[
        "target_t_ha_candidate"
    ]

    # Provisional conversion; not yet approved for training.
    south["area_lag2_ha"] = south[
        "area_lag2_ha_candidate"
    ]

    south["area_unit_verified"] = False

    south["soil_conditional_review"] = (
        south["soil_quality_status"] == "conditional_review"
    )

    south["source_dataset"] = "kaggle_mekong"

    north["region"] = "red_river_delta"
    north["target_yield"] = north[target_col]
    north["area_unit_verified"] = True
    north["soil_conditional_review"] = False
    north["source_dataset"] = "nso_v1"
    north["label_evidence_status"] = "nso_v1"

    metadata = [
        "sample_id",
        "source_dataset",
        "label_evidence_status",
        "area_unit_verified",
        "soil_conditional_review"
    ]

    cols = metadata + categorical + numeric + ["target_yield"]

    require(
        set(cols).issubset(north.columns),
        "Missing V1 integration columns"
    )

    require(
        set(cols).issubset(south.columns),
        "Missing Mekong integration columns"
    )

    panel = pd.concat(
        [north[cols], south[cols]],
        ignore_index=True
    )

    require(len(panel) == 1110, "Integrated row mismatch")

    panel["sample_id"] = (
        panel["region"] + "|" + panel["sample_id"].astype(str)
    )

    panel["series_id"] = (
        panel["region"] + "|"
        + panel["province"] + "|"
        + panel["season"]
    )

    require(
        panel["sample_id"].is_unique,
        "Duplicate integrated sample ID"
    )

    require(
        not panel.duplicated(["series_id", "year"]).any(),
        "Duplicate series-year"
    )

    require(
        panel["series_id"].nunique() == 48,
        "Unexpected series count"
    )

    panel["split"] = np.select(
        [
            panel["year"].le(2019),
            panel["year"].between(2020, 2021)
        ],
        ["train", "validation"],
        default="test"
    )

    panel["target_available"] = (
        np.isfinite(panel["target_yield"])
        & panel["target_yield"].ge(0)
    )

    panel["feature_complete"] = (
        np.isfinite(panel[numeric]).all(axis=1)
        & panel[categorical].notna().all(axis=1)
        & panel["area_lag2_ha"].gt(0)
    )

    panel["tabular_candidate"] = (
        panel["target_available"]
        & panel["feature_complete"]
    )

    require(
        int(panel["target_available"].sum()) == 1079,
        "Integrated target count mismatch"
    )

    panel = panel.sort_values(
        ["series_id", "year"]
    ).reset_index(drop=True)

    print("[4/6] Building three-year history windows...")

    windows = []

    for series_id, group in panel.groupby("series_id"):
        group = group.set_index("year", drop=False)

        for year, row in group.iterrows():

            if not row["tabular_candidate"]:
                continue

            history_years = [
                year - 3,
                year - 2,
                year - 1
            ]

            if not all(y in group.index for y in history_years):
                continue

            history = group.loc[history_years]

            if not history["feature_complete"].all():
                continue

            windows.append({
                "series_id": series_id,
                "region": row["region"],
                "province": row["province"],
                "season": row["season"],
                "target_year": int(year),
                "target_sample_id": row["sample_id"],
                "encoder_t3_sample_id": history.iloc[0]["sample_id"],
                "encoder_t2_sample_id": history.iloc[1]["sample_id"],
                "encoder_t1_sample_id": history.iloc[2]["sample_id"],
                "split": row["split"],
                "soil_conditional_review": bool(
                    row["soil_conditional_review"]
                )
            })

    window_df = pd.DataFrame(windows)

    require(len(window_df) > 0, "No valid temporal windows")

    require(
        window_df["target_sample_id"].is_unique,
        "Duplicate target window"
    )

    print("[5/6] Exporting integrated candidate datasets...")

    export(panel, DATA / "integrated_panel_candidate.csv")

    export(
        window_df,
        DATA / "temporal_window_manifest_candidate.csv"
    )

    # Export only explicitly allowed model inputs and target.
    # Audit flags remain outside the feature allowlist.

    model_cols = [
        "sample_id", "series_id",
        "split", *categorical,
        *numeric, "target_yield"
    ]

    for split in ["train", "validation", "test"]:

        selected = panel[
            panel["split"].eq(split)
            & panel["tabular_candidate"]
        ]

        export(
            selected[model_cols],
            DATA / f"tabular_{split}_candidate.csv"
        )

        export(
            window_df[window_df["split"].eq(split)],
            DATA / f"temporal_{split}_manifest_candidate.csv"
        )

    coverage = panel.groupby(
        ["region", "split"]
    ).agg(
        rows=("sample_id", "size"),
        available_targets=("target_available", "sum"),
        complete_features=("feature_complete", "sum"),
        tabular_candidates=("tabular_candidate", "sum")
    ).reset_index()

    window_coverage = window_df.groupby(
        ["region", "split"]
    ).size().reset_index(name="temporal_candidates")

    coverage = coverage.merge(
        window_coverage,
        on=["region", "split"],
        how="left"
    )

    coverage["temporal_candidates"] = (
        coverage["temporal_candidates"].fillna(0).astype(int)
    )

    export(coverage, OUT / "dataset_coverage.csv")

    missing = panel[
        ~panel["feature_complete"]
    ].copy()

    export(
        missing[[
            "sample_id", "region", "province",
            "season", "year", "area_lag2_ha"
        ]],
        OUT / "incomplete_feature_rows.csv"
    )

    contract = {
        "numeric_features": numeric,
        "categorical_features": categorical,
        "target": "target_yield",
        "target_unit_candidate": "tonne_per_hectare",
        "encoder_length": 3,
        "decoder_length": 1,
        "target_history_allowed": False,
        "moisture_feature_mapping": moisture_mapping,
        "current_area_allowed": False,
        "current_production_allowed": False,
        "audit_flags_allowed_as_features": False,
        "area_conversion_candidate": 1000,
        "area_unit_metadata_verified": False,
        "combined_season_protocol_approved": False,
        "soil_exception_approved": False,
        "retrospective_evaluation": True,
        "training_approved": False
    }

    save_json(DATA / "feature_schema_v2_candidate.json", contract)

    print("[6/6] Checking source preservation...")

    for path, expected in protected.items():
        require(
            sha256(path) == expected,
            f"Protected file changed: {path.name}"
        )

    summary = {
        "phase": "13A_INTEGRATED_V2_CANDIDATE",
        "total_rows": len(panel),
        "v1_rows": len(north),
        "mekong_rows": len(south),
        "provinces": panel["province"].nunique(),
        "series": panel["series_id"].nunique(),
        "available_targets": int(panel["target_available"].sum()),
        "missing_targets": int((~panel["target_available"]).sum()),
        "numeric_features": len(numeric),
        "categorical_features": len(categorical),
        "tabular_candidates": int(panel["tabular_candidate"].sum()),
        "temporal_candidates": len(window_df),
        "incomplete_feature_rows": len(missing),
        "moisture_feature_mapping": moisture_mapping,
        "v1_target_column": target_col,
        "target_imputation": False,
        "feature_imputation": False,
        "scaling_performed": False,
        "v1_test_rows_loaded_for_integration": True,
        "test_metrics_computed": False,
        "v1_model_modified": False,
        "area_unit_metadata_verified": False,
        "combined_season_protocol_approved": False,
        "soil_exception_approved": False,
        "integration_candidate_ready": True,
        "training_approved": False,
        "protected_files_verified": len(protected),
        "complete": True,
        "data_path": str(DATA),
        "report_path": str(OUT)
    }

    save_json(OUT / "summary.json", summary)

    report = (
        json.dumps(summary, ensure_ascii=False, indent=2)
        + "\n\nDATASET COVERAGE\n"
        + coverage.to_string(index=False)
        + "\n\nNUMERIC FEATURES\n"
        + "\n".join(numeric)
        + "\n\nCATEGORICAL FEATURES\n"
        + "\n".join(categorical)
    )

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        report, encoding="utf-8"
    )

    files = [
        p for folder in [OUT, DATA]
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
    print("\nSTATUS: INTEGRATED V2 CANDIDATE READY")

try:
    main()
except Exception:
    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        traceback.format_exc(), encoding="utf-8"
    )
    raise
finally:
    report = OUT / "REPORT_TO_CHATGPT.txt"
    if report.exists():
        shutil.copyfile(
            report,
            ROOT / "reports" / "REPORT_TO_CHATGPT.txt"
        )

