import json
import hashlib
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd


# ============================================================
# PHASE 04A - DATA INTEGRATION AND FEATURE ENGINEERING
# ============================================================

ROOT = Path(r"D:\CropYield-TFT")

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUTPUT = ROOT / "data" / "processed" / RUN_ID
REPORT = ROOT / "reports" / "phase04a" / RUN_ID

KEYS = ["province", "year", "season"]

TARGET = "yield_ton_ha"

WEATHER_COLUMNS = [
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR",
    "ALLSKY_SFC_SW_DWN",
    "WS2M",
    "GWETROOT",
]

SOIL_COLUMNS = [
    "soil_ph",
    "soil_soc_g_kg",
    "soil_nitrogen_g_kg",
    "soil_clay_pct",
    "soil_sand_pct",
    "soil_silt_pct",
]

CULTIVATION_COLUMNS = [
    "area_lag2_ha",
    "area_source_year",
]

SOURCE_MANIFEST = []


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def register_source(name, path):
    path = Path(path)

    require(
        path.is_file(),
        f"Source does not exist: {path}"
    )

    SOURCE_MANIFEST.append({
        "name": name,
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    })


def load_summary(phase, success_key="complete"):
    base = ROOT / "reports" / phase

    require(
        base.is_dir(),
        f"Missing report directory: {base}"
    )

    candidates = sorted(
        base.glob("*/summary.json"),
        reverse=True
    )

    for path in candidates:
        info = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        if info.get(success_key) is True:
            register_source(
                f"{phase}_summary",
                path
            )

            print(f"{phase}: PASS")
            print(f"  {path}")

            return info

    raise RuntimeError(
        f"No successful summary found for {phase}"
    )


def read_dataset(name, info, field):
    require(
        field in info and info[field],
        f"Missing dataset field: {field}"
    )

    path = Path(info[field])

    if not path.is_absolute():
        path = ROOT / path

    register_source(name, path)

    data = pd.read_csv(
        path,
        encoding="utf-8-sig",
        low_memory=False
    )

    print(f"{name}: {len(data):,} rows")

    return data


def check_columns(df, columns, name):
    missing = [
        column for column in columns
        if column not in df.columns
    ]

    require(
        not missing,
        f"{name}: missing columns {missing}"
    )


def normalize_keys(df, name):
    check_columns(df, KEYS, name)

    require(
        not df[KEYS].isna().any().any(),
        f"{name}: missing key values"
    )

    df = df.copy()

    df["province"] = (
        df["province"]
        .astype(str)
        .str.strip()
    )

    df["season"] = (
        df["season"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    year = pd.to_numeric(
        df["year"],
        errors="raise"
    )

    require(
        np.isfinite(year).all()
        and (year % 1 == 0).all(),
        f"{name}: invalid year"
    )

    df["year"] = year.astype(int)

    require(
        df["province"].ne("").all(),
        f"{name}: empty province"
    )

    require(
        set(df["season"]) == {"spring", "mua"},
        f"{name}: unexpected seasons"
    )

    return df


def numeric_columns(df, columns, name):
    check_columns(df, columns, name)

    for column in columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

        require(
            np.isfinite(
                df[column].to_numpy(dtype=float)
            ).all(),
            f"{name}: missing or invalid {column}"
        )

    return df


def get_keys(df):
    return set(
        df[KEYS].itertuples(
            index=False,
            name=None
        )
    )


def check_unique(df, columns, name):
    duplicates = df.duplicated(
        subset=columns
    ).sum()

    require(
        duplicates == 0,
        f"{name}: {duplicates} duplicate keys"
    )


def check_key_match(df, expected, name):
    actual = get_keys(df)

    missing = expected - actual
    extra = actual - expected

    require(
        not missing and not extra,
        f"{name}: missing={len(missing)}, "
        f"extra={len(extra)}"
    )


def assign_split(year):
    if 2010 <= year <= 2019:
        return "train"

    if 2020 <= year <= 2021:
        return "validation"

    if 2022 <= year <= 2024:
        return "test"

    raise ValueError(
        f"Year outside study period: {year}"
    )


def save_csv(df, path):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def save_json(data, path):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


print("=" * 70)
print("PHASE 04A - DATA INTEGRATION AND FEATURE ENGINEERING")
print("=" * 70)


# ============================================================
# 1. LOAD VALIDATED REPORTS
# ============================================================

print("\n[1/9] Loading validated phase reports...")

phase02 = load_summary("phase02")

phase03a = load_summary(
    "phase03a",
    "cultivation_numeric_checks_complete"
)

phase03b2 = load_summary("phase03b2")

phase03c3 = load_summary("phase03c3")


# ============================================================
# 2. LOAD DATASETS
# ============================================================

print("\n[2/9] Loading source datasets...")

yield_data = read_dataset(
    "rice_yield",
    phase02,
    "yield_dataset"
)

cultivation = read_dataset(
    "cultivation",
    phase03a,
    "cultivation_dataset"
)

windows = read_dataset(
    "forecast_windows",
    phase03b2,
    "forecast_windows_dataset"
)

weather = read_dataset(
    "season_weather_daily",
    phase03b2,
    "weather_sequences_dataset"
)

soil = read_dataset(
    "soil",
    phase03c3,
    "soil_dataset"
)


# ============================================================
# 3. VALIDATE KEYS AND FEATURE VALUES
# ============================================================

print("\n[3/9] Validating sample keys and numeric fields...")

yield_data = normalize_keys(
    yield_data, "yield"
)

cultivation = normalize_keys(
    cultivation, "cultivation"
)

windows = normalize_keys(
    windows, "windows"
)

weather = normalize_keys(
    weather, "weather"
)

yield_data = numeric_columns(
    yield_data,
    [TARGET],
    "yield"
)

cultivation = numeric_columns(
    cultivation,
    CULTIVATION_COLUMNS,
    "cultivation"
)

weather = numeric_columns(
    weather,
    WEATHER_COLUMNS,
    "weather"
)

check_columns(
    soil,
    ["province"] + SOIL_COLUMNS,
    "soil"
)

require(
    not soil["province"].isna().any(),
    "Soil contains missing province names"
)

soil["province"] = (
    soil["province"]
    .astype(str)
    .str.strip()
)

soil = numeric_columns(
    soil,
    SOIL_COLUMNS,
    "soil"
)

check_unique(yield_data, KEYS, "yield")
check_unique(cultivation, KEYS, "cultivation")
check_unique(windows, KEYS, "windows")
check_unique(soil, ["province"], "soil")

require(
    len(yield_data) == 330,
    "Expected exactly 330 yield labels"
)

provinces = sorted(
    yield_data["province"].unique()
)

require(
    len(provinces) == 11,
    "Expected exactly 11 provinces"
)

expected_keys = {
    (province, year, season)
    for province in provinces
    for year in range(2010, 2025)
    for season in ["spring", "mua"]
}

check_key_match(
    yield_data,
    expected_keys,
    "yield"
)

check_key_match(
    cultivation,
    expected_keys,
    "cultivation"
)

check_key_match(
    windows,
    expected_keys,
    "windows"
)

check_key_match(
    weather,
    expected_keys,
    "weather"
)

require(
    set(soil["province"]) == set(provinces),
    "Soil province keys do not match yield data"
)

require(
    (yield_data[TARGET] > 0).all(),
    "Non-positive yield labels"
)

require(
    (cultivation["area_lag2_ha"] > 0).all(),
    "Non-positive historical cultivation area"
)

require(
    (
        cultivation["area_source_year"]
        == cultivation["year"] - 2
    ).all(),
    "Historical cultivation year mismatch"
)

texture_sum = soil[
    [
        "soil_clay_pct",
        "soil_sand_pct",
        "soil_silt_pct",
    ]
].sum(axis=1)

require(
    (
        (texture_sum - 100).abs() <= 1
    ).all(),
    "Soil texture validation failed"
)

print("Key matching: PASS")
print("Unique independent labels: 330")
print("Historical cultivation lag: PASS")
print("Soil texture validation: PASS")


# ============================================================
# 4. VALIDATE FORECAST CUT-OFF
# ============================================================

print("\n[4/9] Validating temporal information...")

WINDOW_COLUMNS = [
    "plant_start_reference_date",
    "forecast_cutoff_date",
    "harvest_peak_reference_date",
    "forecast_horizon_days",
    "expected_weather_days",
]

check_columns(
    windows,
    KEYS + WINDOW_COLUMNS,
    "windows"
)

check_columns(
    weather,
    KEYS + ["date", "forecast_cutoff_date"],
    "weather"
)

windows = numeric_columns(
    windows,
    [
        "forecast_horizon_days",
        "expected_weather_days"
    ],
    "windows"
)

for column in [
    "plant_start_reference_date",
    "forecast_cutoff_date",
    "harvest_peak_reference_date",
]:
    dates = pd.to_datetime(
        windows[column],
        errors="raise"
    )

    require(
        not dates.isna().any(),
        f"Missing window dates: {column}"
    )

    windows[column] = dates.dt.normalize()

for column in [
    "date",
    "forecast_cutoff_date",
]:
    dates = pd.to_datetime(
        weather[column],
        errors="raise"
    )

    require(
        not dates.isna().any(),
        f"Missing weather dates: {column}"
    )

    weather[column] = dates.dt.normalize()

check_unique(
    weather,
    KEYS + ["date"],
    "weather"
)

require(
    len(weather) == 33044,
    "Unexpected number of weather rows"
)

calculated_horizon = (
    windows["harvest_peak_reference_date"]
    - windows["forecast_cutoff_date"]
).dt.days

require(
    (
        calculated_horizon == 30
    ).all(),
    "Forecast horizon must equal 30 days"
)

require(
    (
        windows["forecast_horizon_days"] == 30
    ).all(),
    "Stored forecast horizon mismatch"
)

require(
    (
        weather["date"]
        <= weather["forecast_cutoff_date"]
    ).all(),
    "Future weather data detected"
)

require(
    (
        weather["date"].dt.year
        == weather["year"]
    ).all(),
    "Weather date/year mismatch"
)

groups = {
    key: group.sort_values("date")
    for key, group in weather.groupby(
        KEYS,
        sort=False
    )
}

sequence_audit = []

for _, row in windows.iterrows():

    key = (
        row["province"],
        row["year"],
        row["season"]
    )

    group = groups[key]

    expected_dates = pd.date_range(
        start=row["plant_start_reference_date"],
        end=row["forecast_cutoff_date"],
        freq="D"
    )

    actual_dates = pd.DatetimeIndex(
        group["date"]
    )

    require(
        actual_dates.equals(expected_dates),
        f"Invalid weather sequence: {key}"
    )

    require(
        len(group) == row["expected_weather_days"],
        f"Sequence length mismatch: {key}"
    )

    require(
        (
            group["forecast_cutoff_date"]
            == row["forecast_cutoff_date"]
        ).all(),
        f"Forecast cutoff mismatch: {key}"
    )

    sequence_audit.append({
        "province": key[0],
        "year": key[1],
        "season": key[2],
        "weather_days": len(group),
        "first_date": str(
            actual_dates.min().date()
        ),
        "last_date": str(
            actual_dates.max().date()
        ),
        "forecast_cutoff_date": str(
            row["forecast_cutoff_date"].date()
        ),
        "valid": True
    })

print("Forecast windows: 330")
print("Daily weather rows: 33,044")
print("Missing weather dates: 0")
print("Duplicate weather dates: 0")
print("Future weather rows: 0")
print("Forecast cutoff validation: PASS")


# ============================================================
# 5. WEATHER FEATURE ENGINEERING
# ============================================================

print("\n[5/9] Creating weather features...")

weather = weather.sort_values(
    KEYS + ["date"]
).reset_index(drop=True)

# Rain day threshold is an explicitly defined
# descriptive feature, not an agronomic threshold.

weather["is_rain_day"] = (
    weather["PRECTOTCORR"] >= 1.0
).astype(int)

aggregates = (
    weather.groupby(KEYS, sort=False)
    .agg(
        weather_days=("date", "size"),

        temp_mean=("T2M", "mean"),
        temp_std=("T2M", "std"),
        temp_max=("T2M_MAX", "max"),
        temp_min=("T2M_MIN", "min"),

        humidity_mean=("RH2M", "mean"),
        humidity_std=("RH2M", "std"),

        rainfall_total=(
            "PRECTOTCORR", "sum"
        ),
        rainfall_mean=(
            "PRECTOTCORR", "mean"
        ),
        rain_days=("is_rain_day", "sum"),

        solar_mean=(
            "ALLSKY_SFC_SW_DWN", "mean"
        ),
        solar_total=(
            "ALLSKY_SFC_SW_DWN", "sum"
        ),

        wind_mean=("WS2M", "mean"),
        wind_max=("WS2M", "max"),

        root_wetness_mean=(
            "GWETROOT", "mean"
        ),
        root_wetness_min=(
            "GWETROOT", "min"
        ),
    )
    .reset_index()
)

WEATHER_FEATURES = [
    column
    for column in aggregates.columns
    if column not in KEYS
]

check_unique(
    aggregates,
    KEYS,
    "weather_aggregates"
)

require(
    len(aggregates) == 330,
    "Invalid number of aggregated samples"
)

print(
    "Weather aggregate features:",
    len(WEATHER_FEATURES)
)


# ============================================================
# 6. INTEGRATE ALL DATASETS
# ============================================================

print("\n[6/9] Integrating all data sources...")

samples = yield_data[
    KEYS + [TARGET]
].merge(
    windows[KEYS + WINDOW_COLUMNS],
    on=KEYS,
    how="inner",
    validate="one_to_one"
).merge(
    cultivation[
        KEYS + CULTIVATION_COLUMNS
    ],
    on=KEYS,
    how="inner",
    validate="one_to_one"
).merge(
    aggregates,
    on=KEYS,
    how="inner",
    validate="one_to_one"
).merge(
    soil[
        ["province"] + SOIL_COLUMNS
    ],
    on="province",
    how="inner",
    validate="many_to_one"
)

check_unique(samples, KEYS, "samples")

check_key_match(
    samples,
    expected_keys,
    "samples"
)

require(
    len(samples) == 330,
    "Samples lost during integration"
)

require(
    (
        samples["weather_days"]
        == samples["expected_weather_days"]
    ).all(),
    "Aggregated weather length mismatch"
)

samples = samples.sort_values(
    ["year", "province", "season"]
).reset_index(drop=True)

samples.insert(
    0,
    "sample_id",
    [
        f"S{i:04d}"
        for i in range(1, len(samples) + 1)
    ]
)

samples["split"] = samples["year"].map(
    assign_split
)

NUMERIC_FEATURES = (
    ["year"]
    + WEATHER_FEATURES
    + ["area_lag2_ha"]
    + SOIL_COLUMNS
)

CATEGORICAL_FEATURES = [
    "province",
    "season"
]

samples = numeric_columns(
    samples,
    NUMERIC_FEATURES + [TARGET],
    "integrated_samples"
)

require(
    not samples.isna().any().any(),
    "Missing cells in integrated samples"
)

print("Integrated samples: 330")
print("Lost samples: 0")
print("Missing cells: 0")
print("Duplicate sample keys: 0")


# ============================================================
# 7. BUILD TABULAR AND SEQUENCE DATASETS
# ============================================================

print("\n[7/9] Building model datasets...")

tabular_columns = (
    ["sample_id", "split"]
    + CATEGORICAL_FEATURES
    + NUMERIC_FEATURES
    + [TARGET]
)

tabular = samples[
    tabular_columns
].copy()

sequence = weather[
    KEYS + ["date"] + WEATHER_COLUMNS
].merge(
    samples[
        KEYS + [
            "sample_id",
            "split",
            "forecast_cutoff_date",
        ]
    ],
    on=KEYS,
    how="inner",
    validate="many_to_one"
)

sequence = sequence.sort_values(
    ["sample_id", "date"]
).reset_index(drop=True)

sequence["sequence_step"] = (
    sequence.groupby("sample_id")
    .cumcount() + 1
)

sequence["days_to_cutoff"] = (
    sequence["forecast_cutoff_date"]
    - sequence["date"]
).dt.days

sequence = sequence[
    [
        "sample_id",
        "split",
        "province",
        "year",
        "season",
        "date",
        "forecast_cutoff_date",
        "sequence_step",
        "days_to_cutoff",
    ]
    + WEATHER_COLUMNS
]

require(
    len(sequence) == 33044,
    "Sequence rows lost during integration"
)

require(
    sequence["sample_id"].nunique() == 330,
    "Invalid sequence count"
)

require(
    TARGET not in sequence.columns,
    "Yield target must not be repeated daily"
)

require(
    (sequence["days_to_cutoff"] >= 0).all(),
    "Future sequence observations detected"
)

require(
    not sequence.isna().any().any(),
    "Missing sequence values"
)

check_unique(
    sequence,
    ["sample_id", "sequence_step"],
    "sequence"
)

sample_index = samples[
    [
        "sample_id",
        "split",
    ]
    + KEYS
    + WINDOW_COLUMNS
    + ["area_source_year"]
    + [TARGET]
].copy()

static = samples[
    [
        "sample_id",
        "split",
        "province",
        "year",
        "season",
        "area_lag2_ha",
    ]
    + SOIL_COLUMNS
].copy()

print("Tabular rows:", len(tabular))
print("Sequence rows:", len(sequence))
print("Sequence targets:", len(sample_index))
print("Numeric features:", len(NUMERIC_FEATURES))
print(
    "Categorical features:",
    len(CATEGORICAL_FEATURES)
)


# ============================================================
# 8. VALIDATE CHRONOLOGICAL SPLIT
# ============================================================

print("\n[8/9] Checking chronological split...")

expected_counts = {
    "train": 220,
    "validation": 44,
    "test": 66
}

split_rows = []

for name, expected in expected_counts.items():

    subset = tabular[
        tabular["split"] == name
    ]

    seq_subset = sequence[
        sequence["split"] == name
    ]

    require(
        len(subset) == expected,
        f"Unexpected {name} sample count"
    )

    require(
        set(subset["sample_id"])
        == set(seq_subset["sample_id"]),
        f"{name}: sequence/sample mismatch"
    )

    split_rows.append({
        "split": name,
        "start_year": int(
            subset["year"].min()
        ),
        "end_year": int(
            subset["year"].max()
        ),
        "samples": len(subset),
        "weather_rows": len(seq_subset),
        "provinces": int(
            subset["province"].nunique()
        )
    })

split_summary = pd.DataFrame(
    split_rows
)

train = tabular[
    tabular["split"] == "train"
]

validation = tabular[
    tabular["split"] == "validation"
]

test = tabular[
    tabular["split"] == "test"
]

require(
    train["year"].max()
    < validation["year"].min(),
    "Train/validation time overlap"
)

require(
    validation["year"].max()
    < test["year"].min(),
    "Validation/test time overlap"
)

require(
    len(set(train["sample_id"])
        & set(validation["sample_id"])) == 0,
    "Train/validation sample overlap"
)

require(
    len(set(train["sample_id"])
        & set(test["sample_id"])) == 0,
    "Train/test sample overlap"
)

require(
    len(set(validation["sample_id"])
        & set(test["sample_id"])) == 0,
    "Validation/test sample overlap"
)

print(
    split_summary.to_string(index=False)
)


# ============================================================
# 9. EXPORT DATA AND AUDIT REPORTS
# ============================================================

print("\n[9/9] Exporting processed datasets...")

OUTPUT.mkdir(
    parents=True,
    exist_ok=False
)

REPORT.mkdir(
    parents=True,
    exist_ok=False
)

save_csv(
    tabular,
    OUTPUT / "tabular_samples.csv"
)

save_csv(
    sequence,
    OUTPUT / "weather_sequences_daily.csv"
)

save_csv(
    sample_index,
    OUTPUT / "sample_index.csv"
)

save_csv(
    static,
    OUTPUT / "sequence_static_features.csv"
)

for name in expected_counts:

    save_csv(
        tabular[
            tabular["split"] == name
        ],
        OUTPUT / f"tabular_{name}.csv"
    )

    save_csv(
        sequence[
            sequence["split"] == name
        ],
        OUTPUT / f"sequence_{name}.csv"
    )

save_csv(
    sample_index[
        ["sample_id"] + KEYS + ["split"]
    ],
    REPORT / "split_manifest.csv"
)

save_csv(
    split_summary,
    REPORT / "split_summary.csv"
)

save_csv(
    pd.DataFrame(sequence_audit),
    REPORT / "sequence_validation.csv"
)

schema = {
    "target": TARGET,
    "target_unit": "ton/ha",
    "sample_unit": "province-year-season",
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "daily_dynamic_features": WEATHER_COLUMNS,
    "soil_static_features": SOIL_COLUMNS,
    "cultivation_features": ["area_lag2_ha"],
    "weather_aggregate_features": WEATHER_FEATURES,

    "features_without_soil": [
        column
        for column in NUMERIC_FEATURES
        if column not in SOIL_COLUMNS
    ],

    "non_model_metadata": [
        "sample_id",
        "split",
        "area_source_year",
        "plant_start_reference_date",
        "forecast_cutoff_date",
        "harvest_peak_reference_date",
    ],

    "forecast_horizon_days": 30,

    "rain_day_definition":
        "PRECTOTCORR >= 1 mm/day",

    "normalization_applied": False,

    "target_repeated_daily": False,

    "split_strategy":
        "Chronological split by year",

    "test_used_for_model_selection": False,

    "limitations": [
        "Only 330 independent seasonal yield labels.",
        "Weather is represented by reference grids.",
        "RiceAtlas calendars are static references.",
        "Soil features are static regional estimates.",
        "Soil is not crop-area-weighted.",
        "Historical publication vintages are unverified.",
        "Historical area availability is assumed using lag 2.",
        "Exact annual farming practices are not observed.",
        "Forecast horizon is based on reference harvest dates.",
    ]
}

save_json(
    schema,
    OUTPUT / "feature_schema.json"
)

save_json(
    SOURCE_MANIFEST,
    REPORT / "source_manifest.json"
)

output_manifest = []

for file in sorted(OUTPUT.iterdir()):

    if file.is_file():
        output_manifest.append({
            "name": file.name,
            "size_bytes": file.stat().st_size,
            "sha256": sha256_file(file)
        })

save_json(
    output_manifest,
    REPORT / "output_manifest.json"
)

summary = {
    "provinces": len(provinces),
    "years": 15,
    "start_year": 2010,
    "end_year": 2024,
    "seasons": 2,

    "independent_yield_labels": len(samples),
    "tabular_samples": len(tabular),

    "weather_sequences": int(
        sequence["sample_id"].nunique()
    ),

    "daily_weather_rows": len(sequence),

    "daily_weather_features":
        len(WEATHER_COLUMNS),

    "weather_aggregate_features":
        len(WEATHER_FEATURES),

    "soil_features": len(SOIL_COLUMNS),

    "numeric_features": len(NUMERIC_FEATURES),

    "categorical_features":
        len(CATEGORICAL_FEATURES),

    "total_candidate_model_features":
        len(NUMERIC_FEATURES)
        + len(CATEGORICAL_FEATURES),

    "forecast_horizon_days": 30,

    "train_samples": len(train),
    "validation_samples": len(validation),
    "test_samples": len(test),

    "minimum_sequence_days": int(
        samples["weather_days"].min()
    ),

    "maximum_sequence_days": int(
        samples["weather_days"].max()
    ),

    "missing_cells": int(
        tabular.isna().sum().sum()
        + sequence.isna().sum().sum()
    ),

    "duplicate_sample_keys": int(
        samples.duplicated(KEYS).sum()
    ),

    "future_weather_rows": int(
        (sequence["days_to_cutoff"] < 0).sum()
    ),

    "lost_samples": 330 - len(samples),

    "target_repeated_daily": False,

    "normalization_applied": False,

    "chronological_split_verified": True,

    "publication_vintage_verified": False,

    "complete": True,

    "processed_path": str(OUTPUT),
    "report_path": str(REPORT),

    "tabular_dataset": str(
        OUTPUT / "tabular_samples.csv"
    ),

    "sequence_dataset": str(
        OUTPUT / "weather_sequences_daily.csv"
    ),

    "sample_index": str(
        OUTPUT / "sample_index.csv"
    ),

    "feature_schema": str(
        OUTPUT / "feature_schema.json"
    )
}

save_json(
    summary,
    REPORT / "summary.json"
)

print("\n" + "=" * 70)
print("FINAL DATA INTEGRATION SUMMARY")
print("=" * 70)

print(json.dumps(
    summary,
    ensure_ascii=False,
    indent=2
))

print("\nSPLIT SUMMARY:")

print(
    split_summary.to_string(index=False)
)

print("\nPROCESSED FILES:")

for file in sorted(OUTPUT.iterdir()):
    print(
        f"{file.name:35s}"
        f" {file.stat().st_size:,} bytes"
    )

print("\nSTATUS: DATA INTEGRATION PASS")
print("=" * 70)
