from pathlib import Path
from datetime import datetime
import hashlib
import json
import numpy as np
import pandas as pd
import unicodedata

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

PHASE12A = (
    ROOT / "reports" / "phase12a" /
    "20261223_080921_551760"
)

PHASE12B = (
    ROOT / "reports" / "phase12b" /
    "20261223_081108_149496"
)

OUT = ROOT / "reports" / "phase12c" / RUN_ID

DATA_OUT = (
    ROOT / "data" / "external" /
    "mekong_standardized" / RUN_ID
)

OUT.mkdir(parents=True, exist_ok=False)
DATA_OUT.mkdir(parents=True, exist_ok=False)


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


def export(df, path):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def normalize_text(value):
    return unicodedata.normalize(
        "NFC", str(value).strip()
    )


print("=" * 70)
print("PHASE 12C - MEKONG DATA STANDARDIZATION")
print("STAGING ONLY - NO MODEL TRAINING")
print("V1 ARTIFACTS REMAIN UNCHANGED")
print("=" * 70)

# ==========================================================
# 1. VERIFY APPROVED SOURCE
# ==========================================================

print("\n[1/8] Verifying previous audit...")

source_summary = load_json(
    PHASE12A / "summary.json"
)

audit_summary = load_json(
    PHASE12B / "summary.json"
)

require(
    source_summary["complete"],
    "Phase 12A incomplete."
)

require(
    audit_summary["complete"],
    "Phase 12B incomplete."
)

require(
    audit_summary["source_integrity_pass"],
    "Source integrity audit failed."
)

require(
    audit_summary["duplicate_key_rows"] == 0,
    "Duplicate keys detected."
)

source_dir = Path(source_summary["data_path"])

manifest = load_json(
    PHASE12A / "file_manifest.json"
)

for entry in manifest:

    path = source_dir / entry["file"]

    require(
        path.is_file(),
        f"Missing source file: {path}"
    )

    require(
        sha256(path) == entry["sha256"],
        f"Source checksum mismatch: {path.name}"
    )

    print(f"{path.name}: SHA256 PASS")

source_path = (
    source_dir / "raw_mekong_delta_rice.csv"
)

source_hash = sha256(source_path)

raw = pd.read_csv(
    source_path,
    encoding="utf-8-sig"
)

require(
    raw.shape == (780, 9),
    f"Unexpected source shape: {raw.shape}"
)

# ==========================================================
# 2. STANDARDIZE COLUMN NAMES
# ==========================================================

print("\n[2/8] Standardizing source schema...")

rename_map = {
    "tinh_thanh": "province",
    "nam": "year",
    "mua_vu": "season",
    "dien_tich": "area_original",
    "san_luong": "production_original",
    "t\u1ed5ng s\u1ed1 gi\u1edd n\u1eafng":
        "sunshine_hours_original",
    "t\u1ed5ng l\u01b0\u1ee3ng m\u01b0a":
        "rainfall_original",
    "\u0111\u1ed9 \u1ea9m trung b\u00ecnh":
        "humidity_original",
    "nhi\u1ec7t \u0111\u1ed9 trung b\u00ecnh":
        "temperature_original"
}

require(
    set(raw.columns) == set(rename_map),
    "Unexpected raw dataset schema."
)

df = raw.rename(columns=rename_map).copy()

df["province"] = df["province"].map(
    normalize_text
)

df["season"] = df["season"].map(
    normalize_text
)

df["year"] = pd.to_numeric(
    df["year"],
    errors="raise"
)

require(
    df["year"].mod(1).eq(0).all(),
    "Non-integer year detected."
)

df["year"] = df["year"].astype(int)

require(
    set(df["season"].unique()) == {
        "dong_xuan",
        "he_thu-thu_dong"
    },
    "Unexpected seasonal categories."
)

df["region"] = "mekong_delta"

df["data_source"] = (
    "kaggle_locduke2910_mekong_v1"
)

df["crop"] = "rice"

keys = [
    "region",
    "province",
    "season",
    "year"
]

require(
    not df[keys].duplicated().any(),
    "Duplicate standardized keys."
)

df = df.sort_values(
    keys
).reset_index(drop=True)

df["sample_id"] = [
    f"MD{i:04d}"
    for i in range(1, len(df) + 1)
]

df["series_id"] = (
    df["region"] + "|" +
    df["province"] + "|" +
    df["season"]
)

print(f"Rows: {len(df)}")
print(f"Provinces: {df['province'].nunique()}")
print(f"Series: {df['series_id'].nunique()}")
print(f"Seasons: {sorted(df['season'].unique())}")

# ==========================================================
# 3. RECONSTRUCT TARGET CANDIDATES
# ==========================================================

print("\n[3/8] Reconstructing target candidates...")

area = df["area_original"]
production = df["production_original"]

valid_target = (
    area.notna() &
    production.notna() &
    np.isfinite(area) &
    np.isfinite(production) &
    area.gt(0) &
    production.ge(0)
)

df["yield_ratio_candidate"] = np.nan

df.loc[
    valid_target,
    "yield_ratio_candidate"
] = (
    production.loc[valid_target] /
    area.loc[valid_target]
)

df["target_available"] = (
    valid_target &
    np.isfinite(df["yield_ratio_candidate"])
)

df["target_review_required"] = (
    df["target_available"] &
    (
        df["yield_ratio_candidate"].lt(1) |
        df["yield_ratio_candidate"].gt(12)
    )
)

df["target_status"] = np.select(
    [
        ~df["target_available"],
        df["target_review_required"]
    ],
    [
        "missing_or_invalid",
        "manual_review_required"
    ],
    default="candidate"
)

# Do not claim verified ton/ha units yet.

df["target_unit_verified"] = False

require(
    int(df["target_available"].sum()) == 749,
    "Target count differs from Phase 12B."
)

require(
    int(df["target_review_required"].sum()) == 2,
    "Review flag count differs from Phase 12B."
)

print(
    "Available target candidates:",
    int(df["target_available"].sum())
)

print(
    "Missing target candidates:",
    int((~df["target_available"]).sum())
)

print(
    "Manual review required:",
    int(df["target_review_required"].sum())
)

# ==========================================================
# 4. RECONSTRUCT HISTORICAL AREA FEATURES
# ==========================================================

print("\n[4/8] Reconstructing area history...")

lookup = df.set_index(
    ["series_id", "year"]
)["area_original"].to_dict()

for lag in [1, 2, 3]:

    column = f"area_lag{lag}_original"

    df[column] = [
        lookup.get(
            (series, year - lag),
            np.nan
        )
        for series, year in zip(
            df["series_id"],
            df["year"]
        )
    ]

    invalid = (
        df[column].le(0) |
        ~np.isfinite(df[column])
    )

    df.loc[invalid, column] = np.nan

    df[f"area_lag{lag}_source_year"] = (
        df["year"] - lag
    ).where(df[column].notna())

    print(
        f"{column}: "
        f"{int(df[column].notna().sum())} available"
    )

# Only lag2 is a candidate for the V1 protocol.
# Lag1 and lag3 are retained for auditing.

df["area_lag2_available"] = (
    df["area_lag2_original"].notna()
)

df["area_unit_verified"] = False

df["area_publication_verified"] = False

# Verify every lag against the original source.

for row in df.itertuples():

    if pd.notna(row.area_lag2_original):

        expected = lookup[
            (row.series_id, row.year - 2)
        ]

        require(
            np.isclose(
                row.area_lag2_original,
                expected,
                rtol=0,
                atol=1e-12
            ),
            f"Area lag mismatch: {row.sample_id}"
        )

        require(
            row.area_lag2_source_year ==
            row.year - 2,
            "Invalid historical source year."
        )

print("Historical area verification: PASS")

# ==========================================================
# 5. WEATHER STAGING
# ==========================================================

print("\n[5/8] Preparing weather candidates...")

weather_columns = [
    "sunshine_hours_original",
    "rainfall_original",
    "humidity_original",
    "temperature_original"
]

df["weather_complete"] = (
    df[weather_columns].notna().all(axis=1) &
    np.isfinite(df[weather_columns]).all(axis=1)
)

df["weather_range_valid"] = (
    df["sunshine_hours_original"].ge(0) &
    df["rainfall_original"].ge(0) &
    df["humidity_original"].between(0, 100) &
    df["temperature_original"].between(-10, 60)
)

df["weather_cutoff_verified"] = False

# Sunshine hours must not be renamed solar_total.
# No soil or weather variables are fabricated.

require(
    df["weather_complete"].all(),
    "Missing or nonfinite weather data."
)

require(
    df["weather_range_valid"].all(),
    "Weather screening failed."
)

print("Weather completeness: PASS")
print("Weather observation cutoff: UNVERIFIED")

# ==========================================================
# 6. PROVISIONAL TEMPORAL SPLIT
# ==========================================================

print("\n[6/8] Assigning provisional temporal splits...")

df["proposed_split"] = np.select(
    [
        df["year"].le(2019),
        df["year"].between(2020, 2021),
        df["year"].between(2022, 2024)
    ],
    [
        "train",
        "validation",
        "test"
    ],
    default="outside_scope"
)

require(
    not df["proposed_split"].eq(
        "outside_scope"
    ).any(),
    "Unexpected year outside scope."
)

# This is a staging split, not a final locked split.
# No model is fitted or evaluated.

split_summary = (
    df.groupby("proposed_split")
    .agg(
        rows=("sample_id", "size"),
        available_targets=("target_available", "sum"),
        review_flags=("target_review_required", "sum"),
        area_lag2_available=("area_lag2_available", "sum")
    )
    .reset_index()
)

print(split_summary.to_string(index=False))

export(
    split_summary,
    OUT / "provisional_split_summary.csv"
)

# ==========================================================
# 7. CHECK HISTORICAL WINDOW ELIGIBILITY
# ==========================================================

print("\n[7/8] Building candidate window manifest...")

panel = df.set_index(
    ["series_id", "year"]
)

windows = []

for row in df.itertuples():

    if not row.target_available:
        continue

    history_years = [
        row.year - 3,
        row.year - 2,
        row.year - 1
    ]

    history_keys = [
        (row.series_id, year)
        for year in history_years
    ]

    if not all(
        key in panel.index
        for key in history_keys
    ):
        continue

    history = panel.loc[history_keys]

    history_weather_ok = bool(
        history["weather_complete"].all() and
        history["weather_range_valid"].all()
    )

    history_area_ok = bool(
        history["area_lag2_available"].all()
    )

    windows.append({
        "sample_id": row.sample_id,
        "series_id": row.series_id,
        "province": row.province,
        "season": row.season,
        "target_year": row.year,
        "history_start": row.year - 3,
        "history_end": row.year - 1,
        "proposed_split": row.proposed_split,
        "target_review_required":
            bool(row.target_review_required),
        "history_weather_available":
            history_weather_ok,
        "history_area_lag2_available":
            history_area_ok,
        "current_area_lag2_available":
            bool(row.area_lag2_available),
        "training_approved": False
    })

windows = pd.DataFrame(windows)

require(
    len(windows) == 679,
    "Window count differs from Phase 12B."
)

windows["strict_candidate"] = (
    ~windows["target_review_required"] &
    windows["history_weather_available"] &
    windows["history_area_lag2_available"] &
    windows["current_area_lag2_available"]
)

require(
    (
        windows["history_end"] <
        windows["target_year"]
    ).all(),
    "Future historical context detected."
)

print(f"Candidate windows: {len(windows)}")

print(
    "Strict candidate windows:",
    int(windows["strict_candidate"].sum())
)

window_summary = (
    windows.groupby("proposed_split")
    .agg(
        candidate_windows=("sample_id", "size"),
        strict_candidates=("strict_candidate", "sum")
    )
    .reset_index()
)

print(window_summary.to_string(index=False))

export(
    windows,
    DATA_OUT / "candidate_window_manifest.csv"
)

export(
    window_summary,
    OUT / "window_coverage_summary.csv"
)

# ==========================================================
# 8. EXPORT STAGING DATA AND CONTRACT
# ==========================================================

print("\n[8/8] Exporting standardized staging dataset...")

df["training_approved"] = False

df["integration_approved"] = False

export(
    df,
    DATA_OUT / "mekong_standardized_staging.csv"
)

export(
    df.loc[~df["target_available"]],
    OUT / "missing_target_records.csv"
)

export(
    df.loc[df["target_review_required"]],
    OUT / "yield_records_for_manual_review.csv"
)

# Feature allowlist is provisional.
# Raw target fields are never approved inputs.

contract = {
    "status": "staging_only",
    "group_keys": [
        "region",
        "province",
        "season"
    ],
    "time_key": "year",
    "target_candidate": "yield_ratio_candidate",
    "proposed_input_candidates": [
        "region",
        "province",
        "season",
        "year",
        "temperature_original",
        "humidity_original",
        "rainfall_original",
        "sunshine_hours_original",
        "area_lag2_original"
    ],
    "forbidden_model_inputs": [
        "production_original",
        "area_original",
        "yield_ratio_candidate",
        "target_available",
        "target_review_required",
        "target_status"
    ],
    "target_history_as_input": False,
    "target_imputation": False,
    "weather_cutoff_verified": False,
    "units_verified": False,
    "soil_features_available": False,
    "training_approved": False
}

save_json(
    DATA_OUT / "staging_feature_contract.json",
    contract
)

require(
    sha256(source_path) == source_hash,
    "Original source file was modified."
)

summary = {
    "phase": "12C_MEKONG_STANDARDIZATION",
    "source_integrity_pass": True,
    "rows": int(len(df)),
    "provinces": int(df["province"].nunique()),
    "series": int(df["series_id"].nunique()),
    "first_year": int(df["year"].min()),
    "last_year": int(df["year"].max()),
    "available_target_candidates": int(
        df["target_available"].sum()
    ),
    "missing_targets": int(
        (~df["target_available"]).sum()
    ),
    "target_review_required": int(
        df["target_review_required"].sum()
    ),
    "area_lag2_available": int(
        df["area_lag2_available"].sum()
    ),
    "candidate_windows": int(len(windows)),
    "strict_candidate_windows": int(
        windows["strict_candidate"].sum()
    ),
    "provisional_split": json.loads(
        split_summary.to_json(orient="records")
    ),
    "window_summary": json.loads(
        window_summary.to_json(orient="records")
    ),
    "original_source_modified": False,
    "v1_test_data_loaded": False,
    "v1_model_modified": False,
    "model_retraining": False,
    "target_history_as_input": False,
    "target_imputation": False,
    "synthetic_features_created": False,
    "weather_cutoff_verified": False,
    "units_verified": False,
    "integration_approved": False,
    "training_approved": False,
    "complete": True,
    "data_path": str(DATA_OUT),
    "report_path": str(OUT)
}

save_json(
    OUT / "summary.json",
    summary
)

print("\nRECORDS REQUIRING MANUAL REVIEW:")

print(
    df.loc[
        df["target_review_required"],
        [
            "sample_id",
            "province",
            "year",
            "season",
            "area_original",
            "production_original",
            "yield_ratio_candidate"
        ]
    ].to_string(index=False)
)

output_manifest = []

for folder in [OUT, DATA_OUT]:

    for path in sorted(folder.glob("*")):

        if path.is_file():

            output_manifest.append({
                "file": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256(path)
            })

save_json(
    OUT / "output_manifest.json",
    output_manifest
)

print("\n" + "=" * 70)
print("FINAL STANDARDIZATION SUMMARY")
print("=" * 70)

print(json.dumps(
    summary,
    ensure_ascii=False,
    indent=2
))

print("\nSTATUS: STANDARDIZATION COMPLETE")
print("TRAINING APPROVAL: PENDING")
print("V1 ARTIFACTS PRESERVED")
print("=" * 70)
