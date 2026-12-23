from pathlib import Path
from datetime import datetime
import hashlib
import json
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

PREV = ROOT / "reports" / "phase12d5b" / "20261223_090006_892771"
NSO = ROOT / "data" / "external" / "mekong_nso_seasons" / "20261223_090006_892771"

STAGING = (
    ROOT / "data" / "external" / "mekong_standardized"
    / "20261223_081318_209079"
    / "mekong_standardized_staging.csv"
)

OUT = ROOT / "reports" / "phase12d5c" / RUN
DATA = ROOT / "data" / "external" / "mekong_harmonized" / RUN

OUT.mkdir(parents=True)
DATA.mkdir(parents=True)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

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
    print("PHASE 12D5C - HARMONIZATION CONTRACT")

    previous = read_json(PREV / "summary.json")
    require(previous["complete"], "Previous phase incomplete")

    sources = read_json(PREV / "source_manifest.json")

    protected = {}

    for item in sources:
        path = Path(item["file"])

        require(
            sha256(path) == item["sha256"],
            "NSO checksum mismatch"
        )

        protected[path] = item["sha256"]

    inventory_path = NSO / "nso_table_inventory.csv"
    comparison_path = PREV / "season_reference_comparison.csv"

    for path in [
        STAGING,
        inventory_path,
        comparison_path
    ]:
        protected[path] = sha256(path)

    # 1. Recover metadata using exact identifiers.

    print("[1/5] Recovering NSO metadata...")

    inventory = pd.read_csv(inventory_path)

    metadata = []

    for code in range(16, 25):

        pattern = (
            rf"(?<![A-Z0-9])V06[\s_./-]*0?{code}"
            rf"(?![0-9])"
        )

        mask = pd.Series(False, index=inventory.index)

        for col in ["table_id", "parquet"]:

            if col in inventory.columns:

                mask |= inventory[col].astype(str).str.contains(
                    pattern,
                    case=False,
                    regex=True,
                    na=False
                )

        matched = inventory[mask].copy()

        if len(matched):
            matched["requested_code"] = f"V06_{code}"
            metadata.append(matched)

    if metadata:
        selected = pd.concat(metadata, ignore_index=True)
    else:
        selected = inventory[
            inventory["prefix"].astype(str).str.contains(
                "V06", case=False, na=False
            )
        ].copy()

    export(selected, OUT / "nso_metadata_recovered.csv")

    # 2. Preserve the original Kaggle labels.

    print("[2/5] Harmonizing label evidence...")

    staging = pd.read_csv(STAGING)
    comparison = pd.read_csv(comparison_path)

    require(len(staging) == 780, "Invalid staging size")
    require(staging["sample_id"].is_unique, "Duplicate sample ID")

    chosen = comparison[
        (
            comparison["season"].eq("dong_xuan")
            & comparison["reference_group"].eq(
                "V06_16/V06_17/V06_18"
            )
        )
        |
        (
            comparison["season"].eq("he_thu-thu_dong")
            & comparison["reference_group"].eq(
                "V06_19/V06_20/V06_21"
            )
        )
    ].copy()

    require(len(chosen) == 780, "Mapping incomplete")
    require(chosen["sample_id"].is_unique, "Duplicate mapping")

    reference_cols = [
        "sample_id",
        "reference_group",
        "reference_area",
        "reference_production",
        "reference_yield_t_ha",
        "yield_difference"
    ]

    df = staging.merge(
        chosen[reference_cols],
        on="sample_id",
        validate="one_to_one"
    )

    target_ok = (
        np.isfinite(df["yield_ratio_candidate"])
        & df["yield_ratio_candidate"].ge(0)
    )

    area_match = np.isclose(
        df["area_original"],
        df["reference_area"],
        rtol=0,
        atol=1e-6
    )

    production_match = np.isclose(
        df["production_original"],
        df["reference_production"],
        rtol=0,
        atol=1e-6
    )

    verified = (
        target_ok
        & area_match
        & production_match
        & df["yield_difference"].le(0.15)
    )

    require(int(target_ok.sum()) == 749, "Target count mismatch")
    require(int(verified.sum()) == 723, "Reference count mismatch")

    df["target_t_ha_candidate"] = df["yield_ratio_candidate"]

    df["label_evidence_status"] = np.select(
        [
            ~target_ok,
            verified
        ],
        [
            "missing_target",
            "nso_numeric_match"
        ],
        default="available_not_cross_verified"
    )

    df["extreme_target_flag"] = (
        target_ok & df["target_review_required"]
    )

    df["extreme_target_nso_corroborated"] = (
        df["extreme_target_flag"] & verified
    )

    df["target_source"] = "kaggle_original_ratio"

    # 3. Candidate area conversion.
    # Must still be confirmed against metadata.

    print("[3/5] Preparing area unit candidates...")

    df["area_lag2_ha_candidate"] = (
        df["area_lag2_original"] * 1000
    )

    df["area_unit_metadata_verified"] = False

    df["season_code_v2"] = df["season"]

    df["calendar_slots_candidate"] = df["season"].map({
        "dong_xuan": "1",
        "he_thu-thu_dong": "2+3"
    })

    require(
        df["calendar_slots_candidate"].notna().all(),
        "Unknown season"
    )

    df["forecast_horizon_days_candidate"] = 30
    df["forecast_cutoff_verified"] = False

    export(
        df,
        DATA / "mekong_harmonized_candidate.csv"
    )

    coverage = (
        df.groupby(
            ["season", "label_evidence_status"],
            dropna=False
        )
        .size()
        .reset_index(name="rows")
    )

    export(coverage, OUT / "label_coverage.csv")

    unverified = df[
        target_ok & ~verified
    ][[
        "sample_id",
        "province",
        "year",
        "season",
        "target_t_ha_candidate",
        "label_evidence_status"
    ]]

    export(unverified, OUT / "unverified_labels.csv")

    # 4. Read the original V1 window implementation.

    print("[4/5] Reading V1 weather window rules...")

    window_script = ROOT / "scripts" / "phase03b2_build_season_windows.py"
    integrate_script = ROOT / "scripts" / "phase04a_integrate_datasets.py"
    schema = ROOT / "data" / "processed" / "20261218_075710_601516" / "feature_schema.json"

    contexts = []

    pattern = re.compile(
        r"FORECAST_HORIZON|PLANT_PK|HARV_PK|"
        r"planting_date|harvest_date|cutoff|"
        r"window_start|window_end|"
        r"rain_days|weather_days|"
        r"T2M|PRECTOTCORR|GWETROOT|"
        r"ALLSKY_SFC_SW_DWN|WS2M|"
        r"area_lag2_ha",
        re.I
    )

    for path in [window_script, integrate_script]:

        require(path.exists(), f"Missing V1 script: {path}")

        protected[path] = sha256(path)

        lines = path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        indexes = set()

        for i, line in enumerate(lines):
            if pattern.search(line):
                indexes.update(
                    range(
                        max(0, i - 3),
                        min(len(lines), i + 4)
                    )
                )

        context = (
            f"\nFILE: {path.name}\n"
            + "\n".join(
                f"{i+1}: {lines[i]}"
                for i in sorted(indexes)
            )
        )

        contexts.append(context)

    require(schema.exists(), "V1 feature schema missing")
    protected[schema] = sha256(schema)

    (OUT / "v1_window_context.txt").write_text(
        "\n".join(contexts),
        encoding="utf-8"
    )

    # 5. Export the candidate data contract.

    print("[5/5] Saving candidate contract...")

    contract = {
        "target": "target_t_ha_candidate",
        "target_unit_candidate": "tonne_per_hectare",
        "target_history_allowed": False,
        "current_area_allowed": False,
        "current_production_allowed": False,
        "nso_reference_values_allowed_as_features": False,
        "label_quality_flags_allowed_as_features": False,
        "kaggle_weather_allowed": False,
        "cultivation_feature_candidate": "area_lag2_ha_candidate",
        "area_conversion_candidate": 1000,
        "area_unit_metadata_verified": False,
        "forecast_horizon_days": 30,
        "winter_spring_slots": [1],
        "combined_season_slots": [2, 3],
        "combined_season_label_duplicated": False,
        "combined_season_cutoff_candidate": "slot3_harvest_minus_30_days",
        "overlapping_weather_dates_counted_once": True,
        "split": {
            "train_end": 2019,
            "validation_years": [2020, 2021],
            "test_years": [2022, 2023, 2024]
        },
        "retrospective_evaluation": True,
        "soil_exception_approved": False,
        "training_approved": False
    }

    save_json(OUT / "v2_candidate_contract.json", contract)

    for path, expected in protected.items():
        require(
            sha256(path) == expected,
            f"Protected file changed: {path}"
        )

    summary = {
        "phase": "12D5C_HARMONIZATION_CONTRACT",
        "rows": len(df),
        "target_available": int(target_ok.sum()),
        "nso_numeric_match": int(verified.sum()),
        "available_not_cross_verified": len(unverified),
        "missing_target": int((~target_ok).sum()),
        "extreme_targets_retained": int(
            df["extreme_target_flag"].sum()
        ),
        "extreme_targets_nso_corroborated": int(
            df["extreme_target_nso_corroborated"].sum()
        ),
        "metadata_rows_recovered": len(selected),
        "target_values_modified": False,
        "area_unit_metadata_verified": False,
        "forecast_cutoff_verified": False,
        "weather_windows_built": False,
        "soil_exception_approved": False,
        "v1_model_modified": False,
        "v1_test_features_loaded": False,
        "training_approved": False,
        "protected_files_verified": len(protected),
        "complete": True,
        "data_path": str(DATA),
        "report_path": str(OUT)
    }

    save_json(OUT / "summary.json", summary)

    meta_cols = [
        c for c in [
            "requested_code",
            "table_id",
            "title",
            "source",
            "parquet"
        ]
        if c in selected.columns
    ]

    report = (
        json.dumps(summary, ensure_ascii=False, indent=2)
        + "\n\nNSO METADATA\n"
        + selected[meta_cols].head(15).to_string(index=False)
        + "\n\nLABEL COVERAGE\n"
        + coverage.to_string(index=False)
        + "\n\nUNVERIFIED LABELS BY YEAR\n"
        + unverified.groupby(
            ["year", "season"]
        ).size().to_string()
        + "\n\nV1 WINDOW RULES\n"
        + contexts[0]
    )

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        report,
        encoding="utf-8"
    )

    files = [
        p for folder in [OUT, DATA]
        for p in folder.iterdir()
        if p.is_file()
    ]

    save_json(
        OUT / "output_manifest.json",
        [
            {
                "file": str(p),
                "bytes": p.stat().st_size,
                "sha256": sha256(p)
            }
            for p in files
        ]
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("STATUS: HARMONIZATION CONTRACT READY")

try:
    main()
except Exception:
    import traceback

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        traceback.format_exc(),
        encoding="utf-8"
    )
    raise
