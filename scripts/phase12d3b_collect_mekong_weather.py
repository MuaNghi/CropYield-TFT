from pathlib import Path
from datetime import datetime
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd
import requests

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

PREVIOUS = (
    ROOT / "reports" / "phase12d3a" /
    "20261223_084103_370824"
)

OUT = (
    ROOT / "reports" /
    "phase12d3b" / RUN_ID
)

DATA = (
    ROOT / "data" / "external" /
    "mekong_weather_daily" / RUN_ID
)

CACHE = (
    ROOT / "data" / "external" /
    "mekong_nasa_power_cache"
)

for directory in [OUT, DATA, CACHE]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

API = (
    "https://power.larc.nasa.gov"
    "/api/temporal/daily/point"
)

START = "19940101"
END = "20241231"

PARAMETERS = [
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR",
    "ALLSKY_SFC_SW_DWN",
    "WS2M",
    "GWETROOT"
]

EXPECTED_UNITS = {
    "T2M": "C",
    "T2M_MAX": "C",
    "T2M_MIN": "C",
    "RH2M": "%",
    "PRECTOTCORR": "mm/day",
    "ALLSKY_SFC_SW_DWN": "MJ/m^2/day",
    "WS2M": "m/s",
    "GWETROOT": "1"
}

EXPECTED_DATES = pd.date_range(
    "1994-01-01",
    "2024-12-31",
    freq="D"
)

# Smaller requests for easier retry and caching.
PERIODS = [
    ("19940101", "19991231"),
    ("20000101", "20041231"),
    ("20050101", "20091231"),
    ("20100101", "20141231"),
    ("20150101", "20191231"),
    ("20200101", "20241231")
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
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
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def export(df, path):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def round_grid(value, resolution):
    return round(
        math.floor(
            value / resolution + 0.5
        ) * resolution,
        4
    )


print("=" * 75)
print("PHASE 12D3B - MEKONG NASA POWER COLLECTION")
print("1994-2024 | 13 PROVINCES | 8 PARAMETERS")
print("NO MODEL TRAINING - NO V1 MODIFICATION")
print("=" * 75)

# ==========================================================
# 2. VERIFY PHASE 12D3A
# ==========================================================

print("\n[1/8] Verifying Phase 12D3A...")

previous = read_json(
    PREVIOUS / "summary.json"
)

require(
    previous["complete"]
    and previous["pilot_pass"],
    "Previous weather pilot did not pass."
)

require(
    previous["coordinate_candidates"] == 13,
    "Unexpected coordinate count."
)

manifest = read_json(
    PREVIOUS / "output_manifest.json"
)

protected = {}

for entry in manifest:

    path = Path(entry["file"])

    require(
        path.is_file(),
        f"Missing source file: {path}"
    )

    require(
        sha256(path) == entry["sha256"],
        f"Checksum mismatch: {path}"
    )

    protected[str(path)] = entry["sha256"]

    print(f"{path.name}: SHA256 PASS")

v1_script = (
    ROOT / "scripts" /
    "phase02_collect_weather.py"
)

protected[str(v1_script)] = sha256(
    v1_script
)

# ==========================================================
# 3. BUILD V1-COMPATIBLE GRID MAPPING
# ==========================================================

print("\n[2/8] Building weather grid mapping...")

coordinates = pd.read_csv(
    PREVIOUS /
    "mekong_coordinate_candidates.csv",
    encoding="utf-8-sig"
)

require(
    len(coordinates) == 13,
    "Expected 13 provinces."
)

require(
    coordinates["province"].is_unique,
    "Duplicate province names."
)

require(
    coordinates[
        "inside_source_geometry"
    ].astype(str).str.lower().eq("true").all(),
    "Unverified reference geometry."
)

mapping = coordinates[
    ["province", "latitude", "longitude"]
].copy()

mapping = mapping.rename(columns={
    "latitude": "reference_latitude",
    "longitude": "reference_longitude"
})

mapping["latitude"] = mapping[
    "reference_latitude"
].map(
    lambda x: round_grid(x, 0.5)
)

mapping["longitude"] = mapping[
    "reference_longitude"
].map(
    lambda x: round_grid(x, 0.625)
)

mapping["weather_point_id"] = mapping.apply(
    lambda row:
        f"P_{row['latitude']:.3f}_"
        f"{row['longitude']:.3f}",
    axis=1
)

mapping["region"] = "mekong_delta"

mapping["sampling_method"] = (
    "riceatlas_reference_rounded_to_v1_grid"
)

mapping["province_average"] = False

points = mapping[
    [
        "weather_point_id",
        "latitude",
        "longitude"
    ]
].drop_duplicates().reset_index(drop=True)

export(
    mapping,
    OUT / "province_weather_mapping.csv"
)

export(
    points,
    OUT / "unique_weather_points.csv"
)

print(mapping.to_string(index=False))

print("\nProvinces:", len(mapping))
print("Unique weather points:", len(points))
print("Expected days:", len(EXPECTED_DATES))

print(
    "Planned request chunks:",
    len(points) * len(PERIODS)
)

shared = (
    mapping.groupby("weather_point_id")
    ["province"]
    .agg(lambda values: ", ".join(values))
    .reset_index(name="provinces")
)

shared["province_count"] = (
    mapping.groupby("weather_point_id")
    .size()
    .reindex(shared["weather_point_id"])
    .to_numpy()
)

export(
    shared,
    OUT / "shared_weather_points.csv"
)

print("\nSHARED WEATHER POINTS:")
print(shared.to_string(index=False))

# ==========================================================
# 4. WEATHER RESPONSE VALIDATION
# ==========================================================

print("\n[3/8] Preparing API validation...")

session = requests.Session()

session.headers.update({
    "User-Agent":
        "CropYield-TFT-ICTU-Research/2.0"
})


def validate_payload(
    payload,
    point_id,
    start,
    end
):

    dates = pd.date_range(
        pd.to_datetime(start, format="%Y%m%d"),
        pd.to_datetime(end, format="%Y%m%d"),
        freq="D"
    )

    keys = dates.strftime("%Y%m%d").tolist()

    expected_keys = set(keys)

    source = payload[
        "properties"
    ]["parameter"]

    metadata = payload.get(
        "parameters", {}
    )

    header = payload.get("header", {})

    require(
        header.get("time_standard") == "LST",
        "Unexpected or missing time standard."
    )

    fill_value = float(
        header.get("fill_value", -999)
    )

    frame = pd.DataFrame({
        "weather_point_id": point_id,
        "date": dates
    })

    for parameter in PARAMETERS:

        require(
            parameter in source,
            f"Missing parameter: {parameter}"
        )

        values = source[parameter]

        require(
            set(values) == expected_keys,
            f"Date coverage mismatch: {parameter}"
        )

        unit = metadata.get(
            parameter, {}
        ).get("units")

        require(
            str(unit) == EXPECTED_UNITS[parameter],
            f"Unexpected unit: {parameter}: {unit}"
        )

        series = pd.to_numeric(
            pd.Series(
                [values[key] for key in keys]
            ),
            errors="coerce"
        )

        invalid = (
            series.isna()
            | ~np.isfinite(series)
            | series.eq(fill_value)
            | series.eq(-999)
        )

        require(
            not invalid.any(),
            f"Missing values: {parameter}: "
            f"{int(invalid.sum())}"
        )

        frame[parameter] = series.to_numpy()

    quality = quality_audit(frame)

    require(
        all(v == 0 for v in quality.values()),
        f"Physical quality failure: {quality}"
    )

    return frame


def quality_audit(frame):

    return {
        "duplicate_point_dates": int(
            frame.duplicated(
                ["weather_point_id", "date"]
            ).sum()
        ),
        "negative_rainfall": int(
            frame["PRECTOTCORR"].lt(0).sum()
        ),
        "negative_solar": int(
            frame[
                "ALLSKY_SFC_SW_DWN"
            ].lt(0).sum()
        ),
        "negative_wind": int(
            frame["WS2M"].lt(0).sum()
        ),
        "humidity_outside_range": int(
            (
                frame["RH2M"].lt(0)
                | frame["RH2M"].gt(100)
            ).sum()
        ),
        "root_wetness_outside_range": int(
            (
                frame["GWETROOT"].lt(0)
                | frame["GWETROOT"].gt(1)
            ).sum()
        ),
        "temperature_min_above_max": int(
            frame["T2M_MIN"].gt(
                frame["T2M_MAX"]
            ).sum()
        ),
        "temperature_mean_outside_range": int(
            (
                frame["T2M"].lt(
                    frame["T2M_MIN"]
                )
                | frame["T2M"].gt(
                    frame["T2M_MAX"]
                )
            ).sum()
        )
    }


def atomic_write(path, content):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_bytes(content)

    temporary.replace(path)


def download_chunk(point, start, end):

    point_id = point["weather_point_id"]

    params = {
        "parameters": ",".join(PARAMETERS),
        "community": "AG",
        "longitude": float(point["longitude"]),
        "latitude": float(point["latitude"]),
        "start": start,
        "end": end,
        "format": "JSON",
        "time-standard": "LST"
    }

    request = requests.Request(
        "GET",
        API,
        params=params
    ).prepare()

    url = request.url

    cache_id = hashlib.sha256(
        url.encode("utf-8")
    ).hexdigest()[:20]

    raw_path = CACHE / (
        f"{point_id}_{start}_{end}_"
        f"{cache_id}.json"
    )

    checksum_path = raw_path.with_suffix(
        ".sha256"
    )

    if (
        raw_path.is_file()
        and checksum_path.is_file()
    ):

        try:

            expected = checksum_path.read_text(
                encoding="utf-8"
            ).strip()

            require(
                sha256(raw_path) == expected,
                "Cache checksum mismatch."
            )

            payload = read_json(raw_path)

            frame = validate_payload(
                payload,
                point_id,
                start,
                end
            )

            return frame, {
                "weather_point_id": point_id,
                "start": start,
                "end": end,
                "rows": len(frame),
                "cached": True,
                "request_url": url,
                "raw_file": str(raw_path),
                "sha256": sha256(raw_path),
                "header": payload.get("header"),
                "geometry": payload.get("geometry"),
                "parameters": payload.get("parameters")
            }

        except Exception as error:

            print(
                "Cache invalid; downloading again:",
                error
            )

    last_error = None

    for attempt in range(1, 5):

        try:

            response = session.get(
                url,
                timeout=(30, 240)
            )

            response.raise_for_status()

            payload = response.json()

            frame = validate_payload(
                payload,
                point_id,
                start,
                end
            )

            atomic_write(
                raw_path,
                response.content
            )

            digest = sha256(raw_path)

            atomic_write(
                checksum_path,
                digest.encode("utf-8")
            )

            time.sleep(2)

            return frame, {
                "weather_point_id": point_id,
                "start": start,
                "end": end,
                "rows": len(frame),
                "cached": False,
                "request_url": url,
                "raw_file": str(raw_path),
                "sha256": digest,
                "header": payload.get("header"),
                "geometry": payload.get("geometry"),
                "parameters": payload.get("parameters")
            }

        except Exception as error:

            last_error = str(error)

            print(
                f"Attempt {attempt}/4 failed:",
                last_error,
                flush=True
            )

            if attempt < 4:
                time.sleep(10 * attempt)

    raise RuntimeError(last_error)


# ==========================================================
# 5. DOWNLOAD ALL WEATHER POINTS
# ==========================================================

print("\n[4/8] Downloading NASA POWER data...")

frames = []
metadata_rows = []
failures = []

total_requests = (
    len(points) * len(PERIODS)
)

counter = 0

for _, point in points.iterrows():

    for start, end in PERIODS:

        counter += 1

        point_id = point["weather_point_id"]

        print(
            f"\n[{counter}/{total_requests}] "
            f"{point_id} | {start}-{end}",
            flush=True
        )

        try:

            frame, metadata = download_chunk(
                point,
                start,
                end
            )

            frames.append(frame)
            metadata_rows.append(metadata)

            status = (
                "CACHE HIT"
                if metadata["cached"]
                else "DOWNLOAD PASS"
            )

            print(
                f"{status}: {len(frame)} days",
                flush=True
            )

        except Exception as error:

            failures.append({
                "weather_point_id": point_id,
                "start": start,
                "end": end,
                "error": str(error)
            })

            print(
                "CHUNK FAILED:",
                error,
                flush=True
            )

        save_json(
            OUT / "download_progress.json",
            {
                "attempted_chunks": counter,
                "total_chunks": total_requests,
                "successful_chunks": len(frames),
                "failed_chunks": len(failures)
            }
        )

        save_json(
            OUT / "api_response_metadata.json",
            metadata_rows
        )

        save_json(
            OUT / "download_failures.json",
            failures
        )

if failures:

    save_json(
        OUT / "summary.json",
        {
            "phase": "12D3B_WEATHER_COLLECTION",
            "complete": False,
            "successful_chunks": len(frames),
            "failed_chunks": len(failures),
            "cache_path": str(CACHE),
            "training_approved": False,
            "integration_approved": False
        }
    )

    raise RuntimeError(
        "Some chunks failed. "
        "Run this script again to reuse valid cache."
    )

require(
    len(frames) == total_requests,
    "Incomplete download."
)

# ==========================================================
# 6. VALIDATE GRID-LEVEL WEATHER DATA
# ==========================================================

print("\n[5/8] Validating grid-level weather...")

grid_weather = pd.concat(
    frames,
    ignore_index=True
).sort_values(
    ["weather_point_id", "date"]
).reset_index(drop=True)

expected_grid_rows = (
    len(points) * len(EXPECTED_DATES)
)

require(
    len(grid_weather) == expected_grid_rows,
    "Unexpected grid-level row count."
)

require(
    not grid_weather.duplicated(
        ["weather_point_id", "date"]
    ).any(),
    "Duplicate grid dates."
)

require(
    not grid_weather[
        PARAMETERS
    ].isna().any().any(),
    "Missing weather data."
)

for point_id, group in grid_weather.groupby(
    "weather_point_id"
):

    actual_dates = pd.DatetimeIndex(
        group["date"]
    )

    require(
        actual_dates.equals(EXPECTED_DATES),
        f"Incomplete dates: {point_id}"
    )

quality = quality_audit(grid_weather)

require(
    all(v == 0 for v in quality.values()),
    "Grid-level quality audit failed."
)

save_json(
    OUT / "weather_quality_audit.json",
    quality
)

export(
    grid_weather,
    DATA / "mekong_grid_weather_daily.csv"
)

print("Grid-level rows:", len(grid_weather))
print("Grid-level quality: PASS")

# ==========================================================
# 7. EXPAND WEATHER TO PROVINCE LEVEL
# ==========================================================

print("\n[6/8] Building province-level weather...")

province_weather = mapping.merge(
    grid_weather,
    on="weather_point_id",
    how="inner",
    validate="many_to_many"
)

province_weather["year"] = (
    province_weather["date"].dt.year
)

province_weather = (
    province_weather.sort_values(
        ["province", "date"]
    ).reset_index(drop=True)
)

expected_province_rows = (
    len(mapping) * len(EXPECTED_DATES)
)

require(
    len(province_weather) ==
    expected_province_rows,
    "Province-level row count mismatch."
)

require(
    not province_weather.duplicated(
        ["province", "date"]
    ).any(),
    "Duplicate province dates."
)

require(
    not province_weather[
        PARAMETERS
    ].isna().any().any(),
    "Province-level missing data."
)

for province, group in province_weather.groupby(
    "province"
):

    require(
        pd.DatetimeIndex(
            group["date"]
        ).equals(EXPECTED_DATES),
        f"Date coverage failure: {province}"
    )

export(
    province_weather,
    DATA / "mekong_province_weather_daily.csv"
)

coverage = (
    province_weather.groupby(
        ["province", "year"]
    ).agg(
        weather_days=("date", "size"),
        first_date=("date", "min"),
        last_date=("date", "max")
    ).reset_index()
)

coverage["expected_days"] = coverage[
    "year"
].map(
    lambda y: len(
        pd.date_range(
            f"{y}-01-01",
            f"{y}-12-31",
            freq="D"
        )
    )
)

coverage["complete"] = (
    coverage["weather_days"] ==
    coverage["expected_days"]
)

require(
    coverage["complete"].all(),
    "Annual coverage audit failed."
)

export(
    coverage,
    OUT / "province_year_coverage.csv"
)

print(
    "Province-level rows:",
    len(province_weather)
)

print(
    "Province-year groups:",
    len(coverage)
)

print("Annual coverage: PASS")

# ==========================================================
# 8. EXPORT DESCRIPTIVE STATISTICS
# ==========================================================

print("\n[7/8] Exporting weather statistics...")

statistics = []

for parameter in PARAMETERS:

    values = province_weather[parameter]

    statistics.append({
        "parameter": parameter,
        "unit": EXPECTED_UNITS[parameter],
        "rows": len(values),
        "missing": int(values.isna().sum()),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std())
    })

statistics = pd.DataFrame(statistics)

export(
    statistics,
    OUT / "weather_parameter_statistics.csv"
)

print(
    statistics.to_string(index=False)
)

# ==========================================================
# 9. FINAL VERIFICATION
# ==========================================================

print("\n[8/8] Verifying protected source files...")

for path, expected in protected.items():

    require(
        sha256(Path(path)) == expected,
        f"Protected source changed: {path}"
    )

for metadata in metadata_rows:

    require(
        sha256(
            Path(metadata["raw_file"])
        ) == metadata["sha256"],
        "Downloaded raw file changed."
    )

summary = {
    "phase": "12D3B_WEATHER_COLLECTION",
    "source": "NASA POWER Daily Point API",
    "api": API,
    "community": "AG",
    "time_standard": "LST",
    "start_date": "1994-01-01",
    "end_date": "2024-12-31",
    "provinces": len(mapping),
    "unique_weather_points": len(points),
    "latitude_grid_resolution": 0.5,
    "longitude_grid_resolution": 0.625,
    "sampling_method":
        "riceatlas_reference_rounded_to_v1_grid",
    "weather_parameters": PARAMETERS,
    "days_per_province": len(EXPECTED_DATES),
    "grid_weather_rows": len(grid_weather),
    "province_weather_rows": len(province_weather),
    "province_weather_values":
        len(province_weather) * len(PARAMETERS),
    "province_year_groups": len(coverage),
    "planned_chunks": total_requests,
    "successful_chunks": len(metadata_rows),
    "cached_chunks": sum(
        m["cached"] for m in metadata_rows
    ),
    "new_downloads": sum(
        not m["cached"] for m in metadata_rows
    ),
    "failed_chunks": len(failures),
    "missing_weather_values": int(
        province_weather[
            PARAMETERS
        ].isna().sum().sum()
    ),
    "physical_quality_pass": True,
    "annual_coverage_pass": True,
    "weather_units_verified": True,
    "protected_files_verified": len(protected),
    "full_weather_download_complete": True,
    "weather_imputation": False,
    "province_average_weather": False,
    "season_mapping_approved": False,
    "forecast_cutoff_verified": False,
    "weather_publication_vintage_verified": False,
    "target_units_verified": False,
    "v1_test_data_loaded": False,
    "v1_model_modified": False,
    "model_retraining": False,
    "integration_approved": False,
    "training_approved": False,
    "complete": True,
    "data_path": str(DATA),
    "report_path": str(OUT),
    "cache_path": str(CACHE)
}

save_json(
    OUT / "summary.json",
    summary
)

output_manifest = []

for folder in [OUT, DATA]:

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

print("\n" + "=" * 75)
print("FINAL WEATHER COLLECTION SUMMARY")
print("=" * 75)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\nSTATUS: FULL WEATHER COLLECTION PASS")
print("NEXT: PHASE 12D4 - SOILGRIDS")
print("TRAINING APPROVAL: PENDING")
print("V1 ARTIFACTS PRESERVED")
print("=" * 75)
