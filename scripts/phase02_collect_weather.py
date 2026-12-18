import json
import time
import math
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import urlopen, Request
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError

import pandas as pd
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

START = "20100101"
END = "20241231"

API = "https://power.larc.nasa.gov/api/temporal/daily/point"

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

# Approximate reference coordinates.
# Not province averages or official weather stations.

PROVINCES = [
    ("Ha Noi", "Hà Nội", 20.95, 105.80),
    ("Hai Phong", "Hải Phòng", 20.85, 106.68),
    ("Quang Ninh", "Quảng Ninh", 21.33, 107.40),
    ("Vinh Phuc", "Vĩnh Phúc", 21.30, 105.57),
    ("Bac Ninh", "Bắc Ninh", 21.08, 106.10),
    ("Hai Duong", "Hải Dương", 20.94, 106.32),
    ("Hung Yen", "Hưng Yên", 20.82, 106.02),
    ("Thai Binh", "Thái Bình", 20.45, 106.34),
    ("Ha Nam", "Hà Nam", 20.54, 105.93),
    ("Nam Dinh", "Nam Định", 20.27, 106.25),
    ("Ninh Binh", "Ninh Bình", 20.25, 105.98),
]

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

RAW_DIR = ROOT / "data" / "raw" / "nasa_power"
OUT_DIR = ROOT / "data" / "interim" / RUN_ID
REPORT_DIR = ROOT / "reports" / "phase02" / RUN_ID

for directory in [RAW_DIR, OUT_DIR, REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


def save_csv(df, path):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def round_grid(value, resolution):
    return round(
        math.floor(value / resolution + 0.5)
        * resolution,
        4
    )


def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ============================================================
# 2. CHECK PHASE 01
# ============================================================

print("=" * 65)
print("PHASE 02 - NASA POWER WEATHER COLLECTION")
print("=" * 65)

summaries = sorted(
    (ROOT / "reports" / "phase01").glob(
        "*/summary.json"
    ),
    reverse=True
)

if not summaries:
    raise RuntimeError(
        "Phase 01 summary not found."
    )

with open(
    summaries[0],
    encoding="utf-8"
) as file:
    phase01 = json.load(file)

if not phase01.get("complete"):
    raise RuntimeError(
        "Phase 01 is incomplete."
    )

yield_path = Path(phase01["dataset_path"])

if not yield_path.exists():
    raise FileNotFoundError(yield_path)

yield_df = pd.read_csv(
    yield_path,
    encoding="utf-8-sig"
)

if len(yield_df) != 330:
    raise RuntimeError(
        "Unexpected number of yield samples."
    )

expected_provinces = {
    province[1]
    for province in PROVINCES
}

if set(yield_df["province"]) != expected_provinces:
    raise RuntimeError(
        "Province names differ from phase 01."
    )

if yield_df.duplicated(
    ["province", "year", "season"]
).any():
    raise RuntimeError(
        "Duplicate yield keys found."
    )

print("\n[1/6] PHASE 01 VALIDATION: PASS")
print("Yield samples:", len(yield_df))


# ============================================================
# 3. BUILD REFERENCE POINT MAPPING
# ============================================================

print("\n[2/6] Creating weather reference points...")

mapping_rows = []

for ascii_name, province, lat, lon in PROVINCES:

    grid_lat = round_grid(lat, 0.5)
    grid_lon = round_grid(lon, 0.625)

    point_id = f"P_{grid_lat:.3f}_{grid_lon:.3f}"

    mapping_rows.append({
        "province": province,
        "province_ascii": ascii_name,
        "reference_latitude": lat,
        "reference_longitude": lon,
        "latitude": grid_lat,
        "longitude": grid_lon,
        "weather_point_id": point_id,
        "sampling_method": (
            "approximate_reference_grid"
        )
    })

mapping = pd.DataFrame(mapping_rows)

points = mapping[
    [
        "weather_point_id",
        "latitude",
        "longitude"
    ]
].drop_duplicates().reset_index(drop=True)

save_csv(
    mapping,
    REPORT_DIR / "province_weather_mapping.csv"
)

save_csv(
    points,
    REPORT_DIR / "weather_points.csv"
)

print("Provinces:", len(mapping))
print("Unique reference points:", len(points))

DATES = pd.date_range(
    "2010-01-01",
    "2024-12-31",
    freq="D"
)

DATE_KEYS = DATES.strftime("%Y%m%d")


# ============================================================
# 4. DOWNLOAD NASA POWER DATA
# ============================================================

def get_payload(path, url):

    if path.exists():
        print("  Using cached JSON")

        with open(
            path,
            encoding="utf-8"
        ) as file:
            return json.load(file), True

    for attempt in range(1, 5):

        try:
            request = Request(
                url,
                headers={
                    "User-Agent": "CropYieldTFT-Research/1.0"
                }
            )

            with urlopen(
                request,
                timeout=180
            ) as response:

                raw = response.read()

            data = json.loads(
                raw.decode("utf-8")
            )

            values = data.get(
                "properties", {}
            ).get("parameter", {})

            missing = [
                parameter
                for parameter in PARAMETERS
                if parameter not in values
            ]

            if missing:
                raise RuntimeError(
                    f"Missing API parameters: {missing}"
                )

            temporary = path.with_suffix(".tmp")

            temporary.write_bytes(raw)
            temporary.replace(path)

            time.sleep(2)

            return data, False

        except HTTPError as exc:

            body = exc.read().decode(
                "utf-8",
                errors="replace"
            )

            print(
                f"HTTP {exc.code}: {body[:500]}"
            )

            if exc.code not in [
                429, 500, 502, 503, 504
            ]:
                raise

            delay = 10 * attempt

            retry_after = exc.headers.get(
                "Retry-After"
            )

            if retry_after and retry_after.isdigit():
                delay = max(
                    delay,
                    int(retry_after)
                )

            if attempt < 4:
                print("Retry after", delay, "seconds")
                time.sleep(delay)

        except (
            URLError,
            TimeoutError,
            OSError
        ) as exc:

            print(f"Attempt {attempt}: {exc}")

            if attempt < 4:
                time.sleep(10 * attempt)

    raise RuntimeError(
        "NASA POWER download failed after retries."
    )


print("\n[3/6] Downloading daily weather...")

frames = []
manifest = []
units_records = []

for index, point in points.iterrows():

    point_id = point["weather_point_id"]
    latitude = float(point["latitude"])
    longitude = float(point["longitude"])

    print(
        f"\n[{index + 1}/{len(points)}] "
        f"{point_id}: {latitude}, {longitude}",
        flush=True
    )

    query = {
        "parameters": ",".join(PARAMETERS),
        "community": "AG",
        "longitude": longitude,
        "latitude": latitude,
        "start": START,
        "end": END,
        "format": "JSON",
        "time-standard": "LST"
    }

    url = API + "?" + urlencode(query)

    cache_id = hashlib.sha256(
        url.encode("utf-8")
    ).hexdigest()[:16]

    raw_path = RAW_DIR / (
        f"{point_id}_{cache_id}.json"
    )

    payload, cached = get_payload(
        raw_path,
        url
    )

    parameter_data = payload[
        "properties"
    ]["parameter"]

    header = payload.get("header", {})

    fill_value = header.get(
        "fill_value",
        -999
    )

    metadata = payload.get(
        "parameters", {}
    )

    weather = pd.DataFrame({
        "date": DATES
    })

    for parameter in PARAMETERS:

        values = pd.Series(
            parameter_data[parameter]
        )

        values = values.reindex(DATE_KEYS)

        values = pd.to_numeric(
            values,
            errors="coerce"
        )

        values = values.replace(
            [fill_value, -999, -9999],
            np.nan
        )

        values = values.where(
            np.isfinite(values),
            np.nan
        )

        weather[parameter] = values.to_numpy()

        units_records.append({
            "weather_point_id": point_id,
            "parameter": parameter,
            "units": metadata.get(
                parameter, {}
            ).get("units", "UNKNOWN"),
            "longname": metadata.get(
                parameter, {}
            ).get("longname", "")
        })

    weather["weather_point_id"] = point_id

    frames.append(weather)

    manifest.append({
        "weather_point_id": point_id,
        "requested_latitude": latitude,
        "requested_longitude": longitude,
        "api_url": url,
        "raw_file": str(raw_path),
        "sha256": sha256_file(raw_path),
        "cached": cached,
        "header": header,
        "geometry": payload.get("geometry"),
        "parameters": metadata
    })

    print("Daily rows:", len(weather))
    print(
        "Missing cells:",
        int(
            weather[PARAMETERS]
            .isna()
            .sum()
            .sum()
        )
    )


# ============================================================
# 5. WEATHER QUALITY CONTROL
# ============================================================

print("\n[4/6] Checking data quality...")

point_weather = pd.concat(
    frames,
    ignore_index=True
)

if point_weather.duplicated(
    ["weather_point_id", "date"]
).any():
    raise RuntimeError(
        "Duplicate point-date keys found."
    )

expected_point_rows = len(points) * len(DATES)

if len(point_weather) != expected_point_rows:
    raise RuntimeError(
        "Unexpected point-date row count."
    )

units = pd.DataFrame(units_records)

save_csv(
    units,
    REPORT_DIR / "parameter_units.csv"
)

unknown_units = units[
    units["units"] == "UNKNOWN"
]

unit_conflicts = units.groupby(
    "parameter"
)["units"].nunique()

unit_conflicts = unit_conflicts[
    unit_conflicts > 1
]

missing_records = []

for point_id, group in point_weather.groupby(
    "weather_point_id"
):
    for parameter in PARAMETERS:

        missing_records.append({
            "weather_point_id": point_id,
            "parameter": parameter,
            "expected_days": len(DATES),
            "missing_days": int(
                group[parameter].isna().sum()
            )
        })

missing_report = pd.DataFrame(
    missing_records
)

save_csv(
    missing_report,
    REPORT_DIR / "missing_weather.csv"
)

# Flag suspicious values without deleting observations.

checks = {
    "negative_rain": (
        point_weather["PRECTOTCORR"] < 0
    ),
    "negative_radiation": (
        point_weather["ALLSKY_SFC_SW_DWN"] < 0
    ),
    "negative_wind": (
        point_weather["WS2M"] < 0
    ),
    "invalid_humidity": (
        (point_weather["RH2M"] < 0)
        | (point_weather["RH2M"] > 100)
    ),
    "invalid_root_wetness": (
        (point_weather["GWETROOT"] < 0)
        | (point_weather["GWETROOT"] > 1)
    ),
    "invalid_temperature_order": (
        (
            point_weather["T2M_MIN"]
            > point_weather["T2M_MAX"]
        )
        | (
            point_weather["T2M"]
            < point_weather["T2M_MIN"]
        )
        | (
            point_weather["T2M"]
            > point_weather["T2M_MAX"]
        )
    )
}

flag_frames = []

for name, mask in checks.items():

    flagged = point_weather.loc[
        mask,
        [
            "weather_point_id",
            "date"
        ] + PARAMETERS
    ].copy()

    flagged["issue"] = name

    flag_frames.append(flagged)

quality_flags = pd.concat(
    flag_frames,
    ignore_index=True
)

save_csv(
    quality_flags,
    REPORT_DIR / "quality_flags.csv"
)


# ============================================================
# 6. LINK WEATHER TO PROVINCES
# ============================================================

print("\n[5/6] Linking weather to provinces...")

province_weather = mapping.merge(
    point_weather,
    on="weather_point_id",
    how="inner"
)

province_weather["year"] = (
    province_weather["date"].dt.year
)

province_weather["month"] = (
    province_weather["date"].dt.month
)

province_weather = province_weather.sort_values(
    ["province", "date"]
).reset_index(drop=True)

duplicates = province_weather.duplicated(
    ["province", "date"]
).sum()

expected_rows = len(PROVINCES) * len(DATES)

coverage = province_weather.groupby(
    "province"
).size().reset_index(
    name="days"
)

save_csv(
    coverage,
    REPORT_DIR / "province_coverage.csv"
)

point_missing = int(
    point_weather[PARAMETERS]
    .isna()
    .sum()
    .sum()
)

province_missing = int(
    province_weather[PARAMETERS]
    .isna()
    .sum()
    .sum()
)

# Keep raw point data separately from province linkage.

save_csv(
    point_weather,
    OUT_DIR / "weather_daily_points.csv"
)

save_csv(
    province_weather,
    OUT_DIR / "weather_daily_provinces.csv"
)

province_weather.to_parquet(
    OUT_DIR / "weather_daily_provinces.parquet",
    index=False
)

weather_statistics = (
    province_weather[PARAMETERS]
    .describe()
    .transpose()
    .reset_index()
    .rename(columns={"index": "parameter"})
)

save_csv(
    weather_statistics,
    REPORT_DIR / "weather_statistics.csv"
)

save_json(
    manifest,
    REPORT_DIR / "source_manifest.json"
)

complete = (
    len(province_weather) == expected_rows
    and duplicates == 0
    and point_missing == 0
    and len(quality_flags) == 0
    and len(unknown_units) == 0
    and len(unit_conflicts) == 0
)

summary = {
    "source": "NASA POWER Daily Point API",
    "community": "AG",
    "time_standard": "LST",
    "start": START,
    "end": END,
    "provinces": len(mapping),
    "unique_weather_points": len(points),
    "days_per_province": len(DATES),
    "weather_parameters": PARAMETERS,
    "yield_samples": len(yield_df),
    "unique_point_rows": len(point_weather),
    "expected_province_rows": expected_rows,
    "actual_province_rows": len(province_weather),
    "duplicate_province_dates": int(duplicates),
    "missing_point_weather_cells": point_missing,
    "missing_province_weather_cells": province_missing,
    "quality_flags": len(quality_flags),
    "unknown_units": len(unknown_units),
    "conflicting_units": len(unit_conflicts),
    "complete": bool(complete),
    "yield_dataset": str(yield_path),
    "weather_dataset": str(
        OUT_DIR / "weather_daily_provinces.csv"
    ),
    "report_path": str(REPORT_DIR),
    "sampling_limitation": (
        "Reference-grid data; not crop-area-weighted "
        "province averages."
    )
}

save_json(
    summary,
    REPORT_DIR / "summary.json"
)


# ============================================================
# 7. FINAL REPORT
# ============================================================

print("\n[6/6] FINAL RESULTS")
print("=" * 65)

print("Provinces:", len(mapping))
print("Unique weather points:", len(points))
print("Days per province:", len(DATES))
print("Weather variables:", len(PARAMETERS))
print("Independent yield labels:", len(yield_df))

print("\nExpected province rows:", expected_rows)
print("Actual province rows:", len(province_weather))
print("Duplicate rows:", duplicates)
print("Missing point cells:", point_missing)
print("Missing province cells:", province_missing)
print("Quality flags:", len(quality_flags))
print("Unknown units:", len(unknown_units))
print("Conflicting units:", len(unit_conflicts))

print("\nPARAMETER UNITS:")

print(
    units[["parameter", "units"]]
    .drop_duplicates()
    .to_string(index=False)
)

print("\nFIRST 5 SAMPLES:")

print(
    province_weather[
        ["province", "date"] + PARAMETERS
    ].head().to_string(index=False)
)

print("\nCOVERAGE BY PROVINCE:")

print(coverage.to_string(index=False))

print("\nOutput:", OUT_DIR)
print("Reports:", REPORT_DIR)

if complete:
    print("\nSTATUS: WEATHER COLLECTION COMPLETE")
else:
    print("\nSTATUS: QUALITY REVIEW REQUIRED")

print("=" * 65)

