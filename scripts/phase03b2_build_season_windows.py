import json
import unicodedata
import re
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now(
    timezone.utc
).strftime("%Y%m%d_%H%M%S_%f")

OUT_DIR = ROOT / "data" / "interim" / RUN_ID

REPORT_DIR = (
    ROOT / "reports" / "phase03b2" / RUN_ID
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FORECAST_HORIZON = 30

KEYS = [
    "province",
    "year",
    "season"
]

PARAMETERS = [
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR",
    "ALLSKY_SFC_SW_DWN",
    "WS2M",
    "GWETROOT",
]

PROVINCE_MAPPING = {
    "Hà Nội": [
        "Ha Noi City|Hanoi",
        "Ha Tay"
    ],
    "Hải Phòng": [
        "Hai Phong City|Haiphong"
    ],
    "Quảng Ninh": ["Quang Ninh"],
    "Vĩnh Phúc": ["Vinh Phuc"],
    "Bắc Ninh": ["Bac Ninh"],
    "Hải Dương": ["Hai Duong"],
    "Hưng Yên": ["Hung Yen"],
    "Thái Bình": ["Thai Binh"],
    "Hà Nam": ["Ha Nam"],
    "Nam Định": ["Nam Dinh"],
    "Ninh Bình": ["Ninh Binh"]
}

SEASON_MAPPING = {
    "winterspring": "spring",
    "summer": "mua"
}

DATE_FIELDS = [
    ("PLANT_ST", "plant_start_doy"),
    ("PLANT_PK", "plant_peak_doy"),
    ("PLANT_END", "plant_end_doy"),
    ("HARV_ST", "harvest_start_doy"),
    ("HARV_PK", "harvest_peak_doy"),
    ("HARV_END", "harvest_end_doy")
]


def normalize(value):

    value = str(value).strip().lower()

    value = value.replace("đ", "d")

    value = unicodedata.normalize(
        "NFD",
        value
    )

    value = "".join(
        char for char in value
        if unicodedata.category(char) != "Mn"
    )

    return re.sub(
        r"[^a-z0-9]+",
        "",
        value
    )


def save_csv(df, path):

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


def latest_summary(phase):

    files = sorted(
        (ROOT / "reports" / phase).glob(
            "*/summary.json"
        ),
        reverse=True
    )

    if not files:
        raise FileNotFoundError(
            f"No completed summary for {phase}"
        )

    with open(
        files[0],
        encoding="utf-8"
    ) as file:

        return json.load(file)


def doy_to_date(year, doy):

    if not 1 <= int(doy) <= 365:
        raise ValueError(f"Invalid DOY: {doy}")

    # Explicit convention:
    # fixed month/day reference derived from a non-leap year.

    reference = (
        pd.Timestamp("2001-01-01")
        + pd.Timedelta(days=int(doy) - 1)
    )

    return pd.Timestamp(
        year=int(year),
        month=reference.month,
        day=reference.day
    )


print("=" * 65)
print("PHASE 03B2 - SEASON WINDOW CONSTRUCTION")
print("=" * 65)


# ============================================================
# 2. LOAD PREVIOUS DATASETS
# ============================================================

print("\n[1/7] Loading validated datasets...")

phase01 = latest_summary("phase01")
phase02 = latest_summary("phase02")
phase03b = latest_summary("phase03b")

if not phase01.get("complete"):
    raise RuntimeError("Phase 01 incomplete.")

if not phase02.get("complete"):
    raise RuntimeError("Phase 02 incomplete.")

if not phase03b.get("zip_integrity_pass"):
    raise RuntimeError("RiceAtlas ZIP not verified.")

yield_path = Path(
    phase01["dataset_path"]
)

weather_path = Path(
    phase02["weather_dataset"]
)

calendar_path = (
    Path(phase03b["output_path"])
    / "riceatlas_vietnam_attributes.csv"
)

if Path(
    phase02["yield_dataset"]
).resolve() != yield_path.resolve():

    raise RuntimeError(
        "Dataset lineage mismatch."
    )

yield_df = pd.read_csv(
    yield_path,
    encoding="utf-8-sig"
)

weather = pd.read_csv(
    weather_path,
    encoding="utf-8-sig"
)

calendar = pd.read_csv(
    calendar_path,
    encoding="utf-8-sig"
)

weather["date"] = pd.to_datetime(
    weather["date"],
    errors="raise"
)

if len(yield_df) != 330:
    raise RuntimeError(
        "Unexpected yield label count."
    )

if len(weather) != 60269:
    raise RuntimeError(
        "Unexpected weather row count."
    )

if yield_df.duplicated(KEYS).any():
    raise RuntimeError(
        "Duplicate yield keys."
    )

if weather.duplicated(
    ["province", "date"]
).any():
    raise RuntimeError(
        "Duplicate weather keys."
    )

if set(yield_df["province"]) != set(
    PROVINCE_MAPPING
):
    raise RuntimeError(
        "Unexpected province mapping."
    )

print("Yield labels:", len(yield_df))
print("Weather rows:", len(weather))
print("RiceAtlas Vietnam records:", len(calendar))


# ============================================================
# 3. MAP HISTORICAL PROVINCE NAMES
# ============================================================

print("\n[2/7] Mapping RiceAtlas provinces...")

calendar["_region_key"] = calendar[
    "SUB_REGION"
].map(normalize)

calendar_rows = []
mapping_audit = []

for province, aliases in PROVINCE_MAPPING.items():

    matched_records = []

    for alias in aliases:

        selected = calendar.loc[
            calendar["_region_key"]
            == normalize(alias)
        ]

        if len(selected) != 1:

            raise RuntimeError(
                f"Expected one record for {alias}. "
                f"Found {len(selected)}."
            )

        matched_records.append(
            selected.iloc[0]
        )

    per_source_calendars = []

    for row in matched_records:

        if int(row["NUM_CROP"]) != 2:

            raise RuntimeError(
                f"Unexpected crop count for "
                f"{row['SUB_REGION']}"
            )

        season_records = {}

        for slot in [1, 2]:

            season_name = str(
                row[f"NAME{slot}"]
            )

            season = SEASON_MAPPING.get(
                normalize(season_name)
            )

            if season is None:

                raise RuntimeError(
                    f"Unexpected season "
                    f"{season_name} for {province}"
                )

            if season in season_records:

                raise RuntimeError(
                    f"Duplicate season for {province}"
                )

            values = {}

            for source_prefix, target in DATE_FIELDS:

                raw_value = float(
                    row[f"{source_prefix}{slot}"]
                )

                if (
                    not np.isfinite(raw_value)
                    or not raw_value.is_integer()
                ):

                    raise RuntimeError(
                        f"Invalid DOY for {province}"
                    )

                value = int(raw_value)

                if not 1 <= value <= 365:

                    raise RuntimeError(
                        f"DOY outside expected range: "
                        f"{province}, {season}, {value}"
                    )

                values[target] = value

            ordered = list(values.values())

            if ordered != sorted(ordered):

                raise RuntimeError(
                    f"Calendar ordering invalid: "
                    f"{province}, {season}"
                )

            season_records[season] = {
                "source_season": season_name,
                **values
            }

        if set(season_records) != {
            "spring",
            "mua"
        }:

            raise RuntimeError(
                f"Season coverage invalid: {province}"
            )

        per_source_calendars.append(
            season_records
        )

        mapping_audit.append({
            "province": province,
            "riceatlas_region": row["REGION"],
            "riceatlas_subregion": row["SUB_REGION"],
            "source_record_index": int(
                row["_record_index"]
            ),
            "num_crop": int(row["NUM_CROP"])
        })

    # Hanoi and Ha Tay are combined only if
    # the reference calendars are identical.

    first = per_source_calendars[0]

    for other in per_source_calendars[1:]:

        if other != first:

            raise RuntimeError(
                f"Different reference calendars "
                f"for merged region: {province}"
            )

    for season, values in first.items():

        calendar_rows.append({
            "province": province,
            "season": season,
            "source_regions": "|".join(aliases),
            "source_record_indices": "|".join(
                str(int(row["_record_index"]))
                for row in matched_records
            ),
            **values
        })

    print(
        f"{province}: 2 seasons, "
        f"{len(aliases)} source region(s)"
    )

reference_calendar = pd.DataFrame(
    calendar_rows
)

if len(reference_calendar) != 22:
    raise RuntimeError(
        "Expected 22 reference calendars."
    )

if reference_calendar.duplicated(
    ["province", "season"]
).any():
    raise RuntimeError(
        "Duplicate province-season calendar."
    )

save_csv(
    reference_calendar,
    OUT_DIR / "rice_calendar_reference.csv"
)

save_csv(
    pd.DataFrame(mapping_audit),
    REPORT_DIR / "province_mapping_audit.csv"
)


# ============================================================
# 4. CREATE ONE WINDOW PER YIELD LABEL
# ============================================================

print("\n[3/7] Constructing forecast windows...")

windows = yield_df[KEYS].merge(
    reference_calendar,
    on=["province", "season"],
    how="left",
    validate="many_to_one"
)

date_columns = [
    target for _, target in DATE_FIELDS
]

if windows[date_columns].isna().any().any():

    raise RuntimeError(
        "Some yield labels have no calendar."
    )

for _, doy_column in DATE_FIELDS:

    date_column = doy_column.replace(
        "_doy",
        "_reference_date"
    )

    windows[date_column] = [

        doy_to_date(year, doy)

        for year, doy in zip(
            windows["year"],
            windows[doy_column]
        )
    ]

windows["forecast_cutoff_date"] = (
    windows["harvest_peak_reference_date"]
    - pd.Timedelta(days=FORECAST_HORIZON)
)

windows["forecast_horizon_days"] = (
    FORECAST_HORIZON
)

windows["expected_weather_days"] = (

    (
        windows["forecast_cutoff_date"]

        - windows["plant_start_reference_date"]
    ).dt.days + 1
)

if (
    windows["forecast_cutoff_date"]
    < windows["plant_peak_reference_date"]
).any():

    raise RuntimeError(
        "Forecast cutoff before peak planting."
    )

if (
    windows["forecast_cutoff_date"]
    >= windows["harvest_start_reference_date"]
).any():

    raise RuntimeError(
        "Forecast cutoff must precede "
        "reference harvest start."
    )

if (
    windows["expected_weather_days"] <= 0
).any():

    raise RuntimeError(
        "Invalid weather window length."
    )

save_csv(
    windows,
    OUT_DIR / "season_forecast_windows.csv"
)

print("Forecast windows:", len(windows))


# ============================================================
# 5. EXTRACT WEATHER BEFORE FORECAST CUTOFF
# ============================================================

print("\n[4/7] Extracting weather sequences...")

weather_groups = {

    province: group.set_index("date").sort_index()

    for province, group in weather.groupby(
        "province"
    )
}

sequence_frames = []
coverage_rows = []

for _, row in windows.iterrows():

    province = row["province"]
    year = int(row["year"])
    season = row["season"]

    start = row[
        "plant_start_reference_date"
    ]

    cutoff = row[
        "forecast_cutoff_date"
    ]

    expected_dates = pd.date_range(
        start,
        cutoff,
        freq="D"
    )

    source = weather_groups[province]

    missing_dates = expected_dates.difference(
        source.index
    )

    weather_columns = PARAMETERS + [
        "weather_point_id"
    ]

    selected = source.reindex(
        expected_dates
    )[weather_columns].copy()

    selected.index.name = "date"

    selected = selected.reset_index()

    selected.insert(
        0,
        "province",
        province
    )

    selected.insert(
        1,
        "year",
        year
    )

    selected.insert(
        2,
        "season",
        season
    )

    selected["season_day"] = np.arange(
        1,
        len(selected) + 1
    )

    selected["forecast_cutoff_date"] = cutoff

    selected["days_to_forecast"] = (
        cutoff - selected["date"]
    ).dt.days

    if (selected["date"] > cutoff).any():

        raise RuntimeError(
            "Future weather leakage detected."
        )

    missing_cells = int(
        selected[PARAMETERS]
        .isna()
        .sum()
        .sum()
    )

    coverage_rows.append({
        "province": province,
        "year": year,
        "season": season,
        "expected_days": len(expected_dates),
        "missing_dates": len(missing_dates),
        "missing_weather_cells": missing_cells,
        "future_weather_rows": int(
            (selected["date"] > cutoff).sum()
        )
    })

    sequence_frames.append(selected)

sequences = pd.concat(
    sequence_frames,
    ignore_index=True
)

coverage = pd.DataFrame(
    coverage_rows
)

save_csv(
    coverage,
    REPORT_DIR / "sequence_coverage.csv"
)


# ============================================================
# 6. VALIDATE SEQUENCE QUALITY
# ============================================================

print("\n[5/7] Running sequence validation...")

duplicate_rows = int(
    sequences.duplicated(
        KEYS + ["date"]
    ).sum()
)

future_rows = int(
    (
        sequences["date"]
        > sequences["forecast_cutoff_date"]
    ).sum()
)

missing_dates_total = int(
    coverage["missing_dates"].sum()
)

missing_cells_total = int(
    coverage["missing_weather_cells"].sum()
)

sequence_count = sequences[
    KEYS
].drop_duplicates().shape[0]

expected_daily_rows = int(
    windows["expected_weather_days"].sum()
)

key_comparison = yield_df[
    KEYS
].merge(
    sequences[KEYS].drop_duplicates(),
    on=KEYS,
    how="outer",
    indicator=True,
    validate="one_to_one"
)

same_keys = bool(
    key_comparison["_merge"]
    .eq("both")
    .all()
)

save_csv(
    key_comparison,
    REPORT_DIR / "sequence_key_audit.csv"
)

complete = (
    sequence_count == 330
    and len(windows) == 330
    and len(sequences) == expected_daily_rows
    and same_keys
    and duplicate_rows == 0
    and future_rows == 0
    and missing_dates_total == 0
    and missing_cells_total == 0
)

save_csv(
    coverage[
        (
            coverage["missing_dates"] > 0
        )
        | (
            coverage["missing_weather_cells"] > 0
        )
        | (
            coverage["future_weather_rows"] > 0
        )
    ],
    REPORT_DIR / "sequence_issues.csv"
)


# ============================================================
# 7. SAVE PROCESSED INTERMEDIATE DATA
# ============================================================

print("\n[6/7] Exporting weather sequences...")

# No yield target is copied to daily weather records.

if "yield_ton_ha" in sequences.columns:

    raise RuntimeError(
        "Yield labels must not be repeated "
        "on daily observations."
    )

save_csv(
    sequences,
    OUT_DIR / "season_weather_daily.csv"
)

sequences.to_parquet(
    OUT_DIR / "season_weather_daily.parquet",
    index=False
)

save_json({
    "method": (
        "RiceAtlas fixed reference calendar"
    ),
    "doy_convention": (
        "Convert DOY through non-leap year 2001 "
        "then reuse month and day in target year."
    ),
    "season_mapping": {
        "Winter-spring": "spring",
        "Summer": "mua"
    },
    "forecast_horizon_days": FORECAST_HORIZON,
    "forecast_origin": (
        "End of day, 30 days before reference "
        "peak harvest date."
    ),
    "weather_start": (
        "Reference planting start date."
    ),
    "weather_end": (
        "Forecast cutoff date, inclusive."
    ),
    "actual_future_weather_used": False,
    "riceatlas_is_annual_observed_calendar": False,
    "boundary_limitation": (
        "Hanoi and Ha Tay reference calendars "
        "are identical, but historical boundaries "
        "are not fully harmonized."
    ),
    "retrospective_research": True
}, REPORT_DIR / "forecast_protocol.json")


# ============================================================
# 8. FINAL RESULTS
# ============================================================

print("\n[7/7] FINAL RESULTS")
print("=" * 65)

summary = {
    "provinces": len(PROVINCE_MAPPING),
    "source_regions_mapped": len(mapping_audit),
    "reference_calendars": len(reference_calendar),
    "independent_yield_labels": len(yield_df),
    "forecast_windows": len(windows),
    "weather_sequences": sequence_count,
    "expected_daily_rows": expected_daily_rows,
    "actual_daily_rows": len(sequences),
    "forecast_horizon_days": FORECAST_HORIZON,
    "minimum_sequence_days": int(
        coverage["expected_days"].min()
    ),
    "maximum_sequence_days": int(
        coverage["expected_days"].max()
    ),
    "average_sequence_days": float(
        coverage["expected_days"].mean()
    ),
    "missing_weather_dates": missing_dates_total,
    "missing_weather_cells": missing_cells_total,
    "duplicate_daily_rows": duplicate_rows,
    "future_weather_rows": future_rows,
    "sequence_keys_match_yield": same_keys,
    "complete": bool(complete),
    "soil_data_collected": False,
    "reference_calendar": str(
        OUT_DIR / "rice_calendar_reference.csv"
    ),
    "forecast_windows_dataset": str(
        OUT_DIR / "season_forecast_windows.csv"
    ),
    "weather_sequences_dataset": str(
        OUT_DIR / "season_weather_daily.csv"
    ),
    "report_path": str(REPORT_DIR)
}

save_json(
    summary,
    REPORT_DIR / "summary.json"
)

print(json.dumps(
    summary,
    ensure_ascii=False,
    indent=2
))

print("\nREFERENCE CALENDAR PREVIEW:")

print(
    reference_calendar[
        [
            "province",
            "season",
            "plant_start_doy",
            "harvest_peak_doy"
        ]
    ].to_string(index=False)
)

print("\nFORECAST WINDOW EXAMPLES:")

print(
    windows[
        KEYS + [
            "plant_start_reference_date",
            "forecast_cutoff_date",
            "harvest_peak_reference_date",
            "expected_weather_days"
        ]
    ].head(10).to_string(index=False)
)

if complete:

    print(
        "\nSTATUS: SEASON WINDOW VALIDATION PASS"
    )

else:

    print(
        "\nSTATUS: QUALITY REVIEW REQUIRED"
    )

print("=" * 65)

