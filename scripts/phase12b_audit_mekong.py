from pathlib import Path
from datetime import datetime
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

SOURCE = (
    ROOT / "reports" / "phase12a" /
    "20261223_080921_551760"
)

OUT = ROOT / "reports" / "phase12b" / RUN_ID
OUT.mkdir(parents=True, exist_ok=False)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def export(df, name):
    df.to_csv(
        OUT / name,
        index=False,
        encoding="utf-8-sig"
    )


print("=" * 70)
print("PHASE 12B - MEKONG DATASET QUALITY AUDIT")
print("READ ONLY - NO INTEGRATION - NO TRAINING")
print("=" * 70)

# ==========================================================
# 1. SOURCE INTEGRITY
# ==========================================================

print("\n[1/8] Verifying dataset integrity...")

previous = load_json(SOURCE / "summary.json")

require(
    previous["complete"],
    "Phase 12A incomplete."
)

data_dir = Path(previous["data_path"])

manifest = load_json(
    SOURCE / "file_manifest.json"
)

for entry in manifest:

    path = data_dir / entry["file"]

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    require(
        sha256(path) == entry["sha256"],
        f"SHA256 mismatch: {path.name}"
    )

    print(f"{path.name}: SHA256 PASS")

raw = pd.read_csv(
    data_dir / "raw_mekong_delta_rice.csv",
    encoding="utf-8-sig"
)

processed = pd.read_csv(
    data_dir / "processed_mekong_delta_rice.csv",
    encoding="utf-8-sig"
)

# ==========================================================
# 2. SCHEMA AND GEOGRAPHY
# ==========================================================

print("\n[2/8] Inspecting schema and geography...")

require(
    raw.shape == (780, 9),
    f"Unexpected raw shape: {raw.shape}"
)

require(
    processed.shape == (780, 18),
    f"Unexpected processed shape: {processed.shape}"
)

raw.columns = [
    "province",
    "year",
    "season",
    "area_original",
    "production_original",
    "sunshine_hours_original",
    "rainfall_original",
    "humidity_original",
    "temperature_original"
] if raw.columns.tolist() == [
    "tinh_thanh",
    "nam",
    "mua_vu",
    "dien_tich",
    "san_luong",
    "t\u1ed5ng s\u1ed1 gi\u1edd n\u1eafng",
    "t\u1ed5ng l\u01b0\u1ee3ng m\u01b0a",
    "\u0111\u1ed9 \u1ea9m trung b\u00ecnh",
    "nhi\u1ec7t \u0111\u1ed9 trung b\u00ecnh"
] else raw.columns

required = [
    "province",
    "year",
    "season",
    "area_original",
    "production_original",
    "sunshine_hours_original",
    "rainfall_original",
    "humidity_original",
    "temperature_original"
]

require(
    set(required).issubset(raw.columns),
    "Unexpected raw schema."
)

raw["province"] = (
    raw["province"].astype("string").str.strip()
)

raw["season"] = (
    raw["season"].astype("string").str.strip()
)

keys = ["province", "year", "season"]

require(
    not raw[keys].isna().any().any(),
    "Missing geographical or temporal keys."
)

require(
    not raw[["province", "season"]].eq("").any().any(),
    "Empty geographical or seasonal key."
)

provinces = sorted(
    raw["province"].unique().tolist()
)

seasons = sorted(
    raw["season"].unique().tolist()
)

years = sorted(
    int(x) for x in raw["year"].unique()
)

print(f"Provinces: {len(provinces)}")

for province in provinces:
    print(f"  - {province}")

print(f"Seasons: {seasons}")
print(f"Years: {min(years)} - {max(years)}")

duplicate_keys = raw.duplicated(
    keys, keep=False
)

print(
    f"Duplicate key rows: "
    f"{int(duplicate_keys.sum())}"
)

export(
    raw.loc[duplicate_keys],
    "duplicate_keys.csv"
)

# ==========================================================
# 3. MISSING DATA AND INVALID VALUES
# ==========================================================

print("\n[3/8] Auditing missing and invalid values...")

area = raw["area_original"]
production = raw["production_original"]

area_missing = area.isna()
production_missing = production.isna()

both_missing = (
    area_missing & production_missing
)

either_missing = (
    area_missing | production_missing
)

area_invalid = (
    area.notna() &
    ((area <= 0) | ~np.isfinite(area))
)

production_invalid = (
    production.notna() &
    ((production < 0) | ~np.isfinite(production))
)

zero_production = production.eq(0)

valid_target = (
    ~either_missing &
    ~area_invalid &
    ~production_invalid
)

missing_summary = pd.DataFrame({
    "column": raw.columns,
    "missing": raw.isna().sum().values,
    "missing_pct": (
        raw.isna().mean().values * 100
    )
})

export(
    missing_summary,
    "missing_value_summary.csv"
)

print(missing_summary.to_string(index=False))

print(f"Area missing: {int(area_missing.sum())}")
print(
    f"Production missing: "
    f"{int(production_missing.sum())}"
)
print(f"Both missing: {int(both_missing.sum())}")
print(f"Either missing: {int(either_missing.sum())}")
print(f"Invalid area: {int(area_invalid.sum())}")
print(
    f"Invalid production: "
    f"{int(production_invalid.sum())}"
)
print(f"Zero production: {int(zero_production.sum())}")

export(
    raw.loc[
        either_missing |
        area_invalid |
        production_invalid |
        zero_production
    ],
    "target_quality_flags.csv"
)

# ==========================================================
# 4. DERIVED YIELD AUDIT
# ==========================================================

print("\n[4/8] Auditing derived rice yield...")

audit = raw.copy()

audit["yield_original_ratio"] = np.nan

audit.loc[
    valid_target,
    "yield_original_ratio"
] = (
    production.loc[valid_target] /
    area.loc[valid_target]
)

yield_values = audit["yield_original_ratio"]

valid_target = (
    valid_target &
    np.isfinite(yield_values)
)

audit["valid_target_candidate"] = valid_target

# Descriptive screening only.
# Units have not yet been independently verified.

audit["yield_review_flag"] = (
    yield_values.notna() &
    (
        (yield_values < 1) |
        (yield_values > 12)
    )
)

audit["duplicate_key_flag"] = duplicate_keys

print(
    f"Valid target candidates: "
    f"{int(valid_target.sum())}"
)

print(
    yield_values.describe().to_string()
)

print(
    f"Yield review flags: "
    f"{int(audit['yield_review_flag'].sum())}"
)

export(
    audit.loc[audit["yield_review_flag"]],
    "yield_review_flags.csv"
)

export(
    audit,
    "raw_target_audit.csv"
)

# ==========================================================
# 5. TEMPORAL PANEL COVERAGE
# ==========================================================

print("\n[5/8] Checking temporal panel coverage...")

coverage = (
    audit.groupby(
        ["province", "season"],
        dropna=False
    )
    .agg(
        rows=("year", "size"),
        unique_years=("year", "nunique"),
        first_year=("year", "min"),
        last_year=("year", "max"),
        valid_targets=(
            "valid_target_candidate", "sum"
        )
    )
    .reset_index()
)

coverage["missing_year_count"] = (
    coverage["last_year"] -
    coverage["first_year"] + 1 -
    coverage["unique_years"]
)

export(
    coverage,
    "province_season_coverage.csv"
)

print(coverage.to_string(index=False))

year_summary = (
    audit.groupby("year")
    .agg(
        rows=("year", "size"),
        valid_targets=(
            "valid_target_candidate", "sum"
        ),
        mean_yield_ratio=(
            "yield_original_ratio", "mean"
        )
    )
    .reset_index()
)

export(year_summary, "year_coverage.csv")

# Count potential 3-year historical windows.
# This is not an approved TFT window manifest.

window_records = []

for (province, season), group in audit.groupby(
    ["province", "season"]
):

    if group["year"].duplicated().any():
        continue

    available_years = set(
        group["year"].astype(int)
    )

    for row in group.itertuples():

        year = int(row.year)

        history = [
            year - 3,
            year - 2,
            year - 1
        ]

        if (
            row.valid_target_candidate and
            all(y in available_years for y in history)
        ):
            window_records.append({
                "province": province,
                "season": season,
                "target_year": year,
                "history_start": year - 3,
                "history_end": year - 1
            })

windows = pd.DataFrame(
    window_records,
    columns=[
        "province",
        "season",
        "target_year",
        "history_start",
        "history_end"
    ]
)

export(
    windows,
    "candidate_temporal_windows.csv"
)

print(
    f"Candidate 3-year windows: "
    f"{len(windows)}"
)

# ==========================================================
# 6. WEATHER QUALITY
# ==========================================================

print("\n[6/8] Auditing environmental features...")

weather_columns = [
    "sunshine_hours_original",
    "rainfall_original",
    "humidity_original",
    "temperature_original"
]

weather_reports = []

for column in weather_columns:

    series = audit[column]

    finite = series[
        series.notna() &
        np.isfinite(series)
    ]

    invalid = (
        series.notna() &
        ~np.isfinite(series)
    )

    if column in [
        "sunshine_hours_original",
        "rainfall_original"
    ]:
        invalid |= series.lt(0)

    elif column == "humidity_original":
        invalid |= (
            series.lt(0) | series.gt(100)
        )

    elif column == "temperature_original":
        invalid |= (
            series.lt(-10) | series.gt(60)
        )

    weather_reports.append({
        "feature": column,
        "missing": int(series.isna().sum()),
        "invalid_or_review": int(invalid.sum()),
        "min": float(finite.min()) if len(finite) else None,
        "max": float(finite.max()) if len(finite) else None,
        "mean": float(finite.mean()) if len(finite) else None
    })

weather_report = pd.DataFrame(weather_reports)

export(
    weather_report,
    "weather_quality.csv"
)

print(weather_report.to_string(index=False))

# ==========================================================
# 7. PROCESSED FEATURE AND LEAKAGE AUDIT
# ==========================================================

print("\n[7/8] Inspecting processed features...")

processed_reports = []

for column in processed.columns:

    series = processed[column]

    if column == "nang_suat":
        role = "target_candidate"

    elif column.startswith("nang_suat_"):
        role = "excluded_v1_protocol"

    elif column == "dien_tich":
        role = "availability_requires_verification"

    elif column.startswith("dien_tich_"):
        role = "reconstruct_from_raw"

    elif column in [
        "mua_vu_encoded",
        "nam_offset",
        "lat",
        "lon"
    ]:
        role = "mapping_requires_verification"

    else:
        role = "weather_window_requires_verification"

    processed_reports.append({
        "feature": column,
        "missing": int(series.isna().sum()),
        "minus_one_count": int(series.eq(-1).sum()),
        "zero_count": int(series.eq(0).sum()),
        "proposed_role": role
    })

processed_report = pd.DataFrame(
    processed_reports
)

export(
    processed_report,
    "processed_feature_audit.csv"
)

print(processed_report.to_string(index=False))

processed_keys = [
    "lat",
    "lon",
    "mua_vu_encoded",
    "nam_offset"
]

processed_duplicate_keys = int(
    processed.duplicated(
        processed_keys,
        keep=False
    ).sum()
)

print(
    "Processed duplicate key rows: "
    f"{processed_duplicate_keys}"
)

# ==========================================================
# 8. V1 COMPATIBILITY AND FINAL SUMMARY
# ==========================================================

print("\n[8/8] Checking V1 feature compatibility...")

# No V1 test data is opened by this script.

compatibility = pd.DataFrame([
    ["province", "province", "normalize_names"],
    ["year", "year", "direct_candidate"],
    ["season", "season", "verify_crop_calendar"],
    [
        "temp_mean",
        "temperature_original",
        "verify_units_and_cutoff"
    ],
    [
        "humidity_mean",
        "humidity_original",
        "verify_units_and_cutoff"
    ],
    [
        "rainfall_total",
        "rainfall_original",
        "verify_units_and_cutoff"
    ],
    [
        "solar_total",
        "sunshine_hours_original",
        "not_equivalent"
    ],
    [
        "area_lag2_ha",
        "area_original",
        "verify_units_and_reconstruct"
    ],
    [
        "soil_features",
        "not_available",
        "external_source_required"
    ],
    [
        "other_weather_features",
        "not_available",
        "external_source_required"
    ],
    [
        "yield_ton_ha",
        "production_original / area_original",
        "verify_units_and_provenance"
    ]
], columns=[
    "v1_feature",
    "mekong_source",
    "compatibility_status"
])

export(
    compatibility,
    "v1_feature_compatibility.csv"
)

print(compatibility.to_string(index=False))

schema_candidates = []

for path in ROOT.rglob("feature_schema.json"):

    if any(
        part.startswith(".")
        for part in path.relative_to(ROOT).parts
    ):
        continue

    schema_candidates.append(str(path))

print("\nV1 SCHEMA CANDIDATES:")

for path in schema_candidates:
    print(path)

save_json(
    OUT / "v1_schema_candidates.json",
    schema_candidates
)

blockers = [
    "Original area and production units not verified.",
    "Original statistical sources not verified.",
    "Raw and processed row mapping not verified.",
    "Weather observation cutoff not verified.",
    "Season calendars not harmonized.",
    "Missing soil and weather features.",
    "Dataset license and redistribution rights not verified."
]

if duplicate_keys.any():
    blockers.append(
        "Duplicate province-year-season keys found."
    )

summary = {
    "phase": "12B_MEKONG_DATASET_AUDIT",
    "source_integrity_pass": True,
    "raw_rows": int(len(raw)),
    "processed_rows": int(len(processed)),
    "province_count": len(provinces),
    "provinces": provinces,
    "seasons": seasons,
    "first_year": min(years),
    "last_year": max(years),
    "duplicate_key_rows": int(
        duplicate_keys.sum()
    ),
    "processed_duplicate_key_rows":
        processed_duplicate_keys,
    "area_missing": int(area_missing.sum()),
    "production_missing": int(
        production_missing.sum()
    ),
    "both_target_fields_missing": int(
        both_missing.sum()
    ),
    "either_target_field_missing": int(
        either_missing.sum()
    ),
    "invalid_area_rows": int(area_invalid.sum()),
    "invalid_production_rows": int(
        production_invalid.sum()
    ),
    "zero_production_rows": int(
        zero_production.sum()
    ),
    "valid_target_candidates": int(
        valid_target.sum()
    ),
    "yield_review_flags": int(
        audit["yield_review_flag"].sum()
    ),
    "candidate_temporal_windows": int(
        len(windows)
    ),
    "v1_schema_candidates": schema_candidates,
    "v1_test_data_loaded": False,
    "dataset_modified": False,
    "model_modified": False,
    "model_retraining": False,
    "integration_approved": False,
    "integration_blockers": blockers,
    "complete": True,
    "report_path": str(OUT)
}

save_json(
    OUT / "summary.json",
    summary
)

print("\n" + "=" * 70)
print("FINAL DATASET AUDIT SUMMARY")
print("=" * 70)

print(json.dumps(
    summary,
    ensure_ascii=False,
    indent=2
))

print("\nSTATUS: DATASET AUDIT COMPLETE")
print("INTEGRATION APPROVAL: PENDING")
print("V1 DATASETS AND MODELS PRESERVED")
print("=" * 70)
