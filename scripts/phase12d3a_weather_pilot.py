from pathlib import Path
from datetime import datetime
import hashlib
import json
import time

import geopandas as gpd
import pandas as pd
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

PREVIOUS = (
    ROOT / "reports" / "phase12d2" /
    "20261223_083935_449180"
)

GEO_AUDIT = (
    ROOT / "reports" / "phase12d1" /
    "20261223_083754_976655"
)

OUT = ROOT / "reports" / "phase12d3a" / RUN_ID

RAW = (
    ROOT / "data" / "external" /
    "mekong_weather_pilot" / RUN_ID
)

OUT.mkdir(parents=True, exist_ok=False)
RAW.mkdir(parents=True, exist_ok=False)

API = (
    "https://power.larc.nasa.gov"
    "/api/temporal/daily/point"
)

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

PILOT_YEARS = [
    1994, 1995, 2000, 2010, 2024
]

SOURCE_ZIP = (
    ROOT / "data" / "raw" /
    "riceatlas" / "RiceCalendar_v1.zip"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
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


print("=" * 75)
print("PHASE 12D3A - NASA POWER WEATHER PILOT")
print("COORDINATE AUDIT AND HISTORICAL AVAILABILITY")
print("NO MODEL TRAINING - NO V1 MODIFICATION")
print("=" * 75)

# ==========================================================
# 1. VERIFY PREVIOUS PHASE
# ==========================================================

print("\n[1/8] Verifying Phase 12D2...")

previous = read_json(
    PREVIOUS / "summary.json"
)

require(
    previous["complete"],
    "Previous phase incomplete."
)

require(
    previous["calendar_records"] == 39,
    "Unexpected calendar record count."
)

manifest = read_json(
    PREVIOUS / "output_manifest.json"
)

protected = {}

for entry in manifest:

    path = Path(entry["file"])

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    require(
        sha256(path) == entry["sha256"],
        f"Checksum mismatch: {path}"
    )

    protected[str(path)] = entry["sha256"]

    print(f"{path.name}: SHA256 PASS")

require(
    sha256(SOURCE_ZIP) ==
    previous["riceatlas_source_sha256"],
    "RiceAtlas source checksum mismatch."
)

protected[str(SOURCE_ZIP)] = sha256(
    SOURCE_ZIP
)

# ==========================================================
# 2. READ RICEATLAS GEOMETRY
# ==========================================================

print("\n[2/8] Loading RiceAtlas geometry...")

calendar_candidates = (
    GEO_AUDIT /
    "mekong_calendar_candidates.csv"
)

protected[str(calendar_candidates)] = sha256(
    calendar_candidates
)

candidates = pd.read_csv(
    calendar_candidates,
    encoding="utf-8-sig"
)

require(
    len(candidates) == 13,
    "Expected 13 province candidates."
)

geo_uri = (
    "zip://" +
    SOURCE_ZIP.as_posix() +
    "!RiceCalendar_v1.shp"
)

geo = gpd.read_file(geo_uri)

require(
    geo.crs is not None,
    "RiceAtlas CRS missing."
)

geo = geo.to_crs("EPSG:4326")

require(
    len(geo) == 2722,
    "Unexpected RiceAtlas record count."
)

print("RiceAtlas records:", len(geo))
print("CRS:", geo.crs)

# ==========================================================
# 3. BUILD PROVINCE COORDINATE CANDIDATES
# ==========================================================

print("\n[3/8] Building coordinate candidates...")

coordinate_rows = []

for _, row in candidates.iterrows():

    province = row["audit_province"]

    source_index = int(
        row["source_record_index"]
    )

    record = geo.loc[source_index]

    require(
        str(record["OBJECTID"]) ==
        str(row["OBJECTID"]),
        f"Source record mismatch: {province}"
    )

    country = str(
        record["COUNTRY"]
    ).lower().replace(" ", "")

    require(
        country == "vietnam",
        f"Country mismatch: {province}"
    )

    geometry = record.geometry

    require(
        geometry is not None
        and not geometry.is_empty,
        f"Empty geometry: {province}"
    )

    require(
        geometry.is_valid,
        f"Invalid geometry: {province}"
    )

    point = geometry.representative_point()

    lat = float(point.y)
    lon = float(point.x)

    inside = bool(
        geometry.covers(point)
    )

    require(
        inside,
        f"Point outside geometry: {province}"
    )

    require(
        8 <= lat <= 12
        and 102 <= lon <= 108,
        f"Coordinate outside regional bounds: {province}"
    )

    coordinate_rows.append({
        "province": province,
        "region": "mekong_delta",
        "source_objectid": int(
            record["OBJECTID"]
        ),
        "latitude": lat,
        "longitude": lon,
        "point_method":
            "riceatlas_representative_point",
        "inside_source_geometry": inside,
        "coordinate_approved": False
    })

coordinates = pd.DataFrame(
    coordinate_rows
).sort_values("province")

require(
    len(coordinates) == 13,
    "Coordinate count mismatch."
)

require(
    not coordinates[
        "province"
    ].duplicated().any(),
    "Duplicate province coordinates."
)

export(
    coordinates,
    OUT / "mekong_coordinate_candidates.csv"
)

print(
    coordinates[
        [
            "province",
            "latitude",
            "longitude",
            "inside_source_geometry"
        ]
    ].to_string(index=False)
)

# ==========================================================
# 4. INSPECT V1 WEATHER CONFIGURATION
# ==========================================================

print("\n[4/8] Inspecting V1 weather configuration...")

v1_script = (
    ROOT / "scripts" /
    "phase02_collect_weather.py"
)

protected[str(v1_script)] = sha256(
    v1_script
)

lines = v1_script.read_text(
    encoding="utf-8-sig"
).splitlines()

# Capture configuration context, not credentials.

context = []

for number, line in enumerate(
    lines, start=1
):

    if (
        number <= 100
        or 110 <= number <= 205
        or 340 <= number <= 375
    ):

        lowered = line.lower()

        if any(
            key in lowered
            for key in [
                "password",
                "secret",
                "token",
                "api_key",
                "authorization"
            ]
        ):
            continue

        context.append(
            f"{number:04d}: {line}"
        )

(OUT / "v1_weather_config_context.txt").write_text(
    "\n".join(context),
    encoding="utf-8"
)

print(
    "V1 configuration context exported."
)

# ==========================================================
# 5. PREPARE NASA POWER REQUEST
# ==========================================================

print("\n[5/8] Preparing NASA POWER pilot...")

pilot = coordinates.loc[
    coordinates["province"].eq("An Giang")
].iloc[0]

latitude = float(pilot["latitude"])
longitude = float(pilot["longitude"])

session = requests.Session()

session.headers.update({
    "User-Agent":
        "CropYield-TFT-ICTU-Research/2.0"
})


def download_year(year):

    params = {
        "parameters": ",".join(PARAMETERS),
        "community": "AG",
        "longitude": longitude,
        "latitude": latitude,
        "start": f"{year}0101",
        "end": f"{year}1231",
        "format": "JSON",
        "time-standard": "LST"
    }

    last_error = None

    for attempt in range(1, 5):

        try:

            response = session.get(
                API,
                params=params,
                timeout=(20, 180)
            )

            response.raise_for_status()

            raw_path = (
                RAW /
                f"an_giang_{year}.json"
            )

            raw_path.write_bytes(
                response.content
            )

            payload = response.json()

            require(
                "properties" in payload,
                "API properties missing."
            )

            require(
                "parameter" in
                payload["properties"],
                "API parameter data missing."
            )

            return payload, response.url

        except Exception as error:

            last_error = str(error)

            print(
                f"Year {year}, attempt "
                f"{attempt}: {last_error}"
            )

            if attempt < 4:
                time.sleep(5 * attempt)

    raise RuntimeError(last_error)


# ==========================================================
# 6. DOWNLOAD HISTORICAL PILOT YEARS
# ==========================================================

print("\n[6/8] Downloading pilot years...")

audit_rows = []
daily_frames = []
metadata_rows = []
failures = []

for year in PILOT_YEARS:

    print(f"\nDownloading An Giang {year}...")

    try:

        payload, request_url = download_year(
            year
        )

        parameters = payload[
            "properties"
        ]["parameter"]

        expected_dates = pd.date_range(
            f"{year}-01-01",
            f"{year}-12-31",
            freq="D"
        )

        expected_keys = set(
            expected_dates.strftime("%Y%m%d")
        )

        fill_value = float(
            payload.get(
                "header", {}
            ).get("fill_value", -999)
        )

        parameter_meta = payload.get(
            "parameters", {}
        )

        frame = pd.DataFrame({
            "date": expected_dates
        })

        for parameter in PARAMETERS:

            source = parameters.get(
                parameter, {}
            )

            actual_keys = set(source)

            raw_values = pd.Series(
                [
                    source.get(key, np.nan)
                    for key in
                    expected_dates.strftime(
                        "%Y%m%d"
                    )
                ]
            )

            values = pd.to_numeric(
                raw_values,
                errors="coerce"
            )

            values = values.mask(
                values.eq(fill_value)
                | values.eq(-999)
                | ~np.isfinite(values)
            )

            frame[parameter] = values

            valid = values.dropna()

            metadata = parameter_meta.get(
                parameter, {}
            )

            audit_rows.append({
                "year": year,
                "parameter": parameter,
                "expected_days": len(
                    expected_dates
                ),
                "returned_date_keys": len(
                    actual_keys
                ),
                "missing_date_keys": len(
                    expected_keys - actual_keys
                ),
                "extra_date_keys": len(
                    actual_keys - expected_keys
                ),
                "valid_days": int(
                    values.notna().sum()
                ),
                "missing_days": int(
                    values.isna().sum()
                ),
                "minimum": (
                    float(valid.min())
                    if len(valid) else None
                ),
                "maximum": (
                    float(valid.max())
                    if len(valid) else None
                ),
                "unit": metadata.get("units"),
                "parameter_present":
                    parameter in parameters
            })

            print(
                f"{parameter}: "
                f"{values.notna().sum()}/"
                f"{len(expected_dates)} valid"
            )

        frame.insert(0, "province", "An Giang")

        frame.insert(1, "year", year)

        daily_frames.append(frame)

        metadata_rows.append({
            "year": year,
            "request_url": request_url,
            "header": payload.get("header"),
            "geometry": payload.get("geometry"),
            "parameters": parameter_meta,
            "raw_sha256": sha256(
                RAW / f"an_giang_{year}.json"
            )
        })

    except Exception as error:

        failures.append({
            "year": year,
            "error": str(error)
        })

        print(
            f"PILOT YEAR FAILED: {error}"
        )

    time.sleep(2)

# ==========================================================
# 7. WEATHER QUALITY AUDIT
# ==========================================================

print("\n[7/8] Checking weather quality...")

audit = pd.DataFrame(
    audit_rows,
    columns=[
        "year",
        "parameter",
        "expected_days",
        "returned_date_keys",
        "missing_date_keys",
        "extra_date_keys",
        "valid_days",
        "missing_days",
        "minimum",
        "maximum",
        "unit",
        "parameter_present"
    ]
)

export(
    audit,
    OUT / "weather_availability_audit.csv"
)

save_json(
    OUT / "api_response_metadata.json",
    metadata_rows
)

save_json(
    OUT / "download_failures.json",
    failures
)

quality = {}

if daily_frames:

    daily = pd.concat(
        daily_frames,
        ignore_index=True
    )

    quality = {
        "duplicate_dates": int(
            daily[
                ["province", "date"]
            ].duplicated().sum()
        ),
        "negative_rainfall": int(
            daily["PRECTOTCORR"].lt(0).sum()
        ),
        "negative_solar": int(
            daily[
                "ALLSKY_SFC_SW_DWN"
            ].lt(0).sum()
        ),
        "negative_wind": int(
            daily["WS2M"].lt(0).sum()
        ),
        "humidity_outside_range": int(
            (
                daily["RH2M"].lt(0)
                | daily["RH2M"].gt(100)
            ).sum()
        ),
        "root_wetness_outside_range": int(
            (
                daily["GWETROOT"].lt(0)
                | daily["GWETROOT"].gt(1)
            ).sum()
        ),
        "temperature_min_above_max": int(
            daily["T2M_MIN"].gt(
                daily["T2M_MAX"]
            ).sum()
        ),
        "temperature_mean_outside_range": int(
            (
                daily["T2M"].lt(
                    daily["T2M_MIN"]
                )
                | daily["T2M"].gt(
                    daily["T2M_MAX"]
                )
            ).sum()
        )
    }

    export(
        daily,
        RAW / "weather_pilot_daily.csv"
    )

    daily_count = len(daily)

else:

    daily_count = 0

save_json(
    OUT / "weather_quality_audit.json",
    quality
)

print(
    audit.to_string(index=False)
)

print("\nQUALITY AUDIT:")

print(
    json.dumps(
        quality,
        indent=2
    )
)

# ==========================================================
# 8. FINAL VERIFICATION
# ==========================================================

print("\n[8/8] Verifying protected files...")

for path, expected in protected.items():

    require(
        sha256(Path(path)) == expected,
        f"Protected file changed: {path}"
    )

expected_audit_rows = (
    len(PILOT_YEARS) *
    len(PARAMETERS)
)

availability_pass = bool(
    len(audit) == expected_audit_rows
    and not failures
    and audit["missing_days"].eq(0).all()
    and audit["missing_date_keys"].eq(0).all()
    and audit["extra_date_keys"].eq(0).all()
    and audit["parameter_present"].all()
)

units_consistent = bool(
    len(audit) == expected_audit_rows
    and audit["unit"].notna().all()
    and audit.groupby(
        "parameter"
    )["unit"].nunique().eq(1).all()
)

quality_pass = bool(
    quality
    and all(
        value == 0
        for value in quality.values()
    )
)

summary = {
    "phase": "12D3A_NASA_POWER_PILOT",
    "source": "NASA POWER Daily Point API",
    "api": API,
    "coordinate_candidates": len(
        coordinates
    ),
    "coordinate_method":
        "riceatlas_representative_point",
    "pilot_province": "An Giang",
    "pilot_years": PILOT_YEARS,
    "weather_parameters": PARAMETERS,
    "pilot_daily_rows": daily_count,
    "successful_years": len(daily_frames),
    "failed_years": len(failures),
    "availability_audit_rows": len(audit),
    "historical_pilot_availability_pass":
        availability_pass,
    "units_consistent_across_pilot_years":
        units_consistent,
    "physical_quality_pass": quality_pass,
    "pilot_pass": (
        availability_pass
        and units_consistent
        and quality_pass
    ),
    "protected_files_verified": len(
        protected
    ),
    "coordinates_approved": False,
    "full_weather_download_approved": False,
    "full_weather_download_complete": False,
    "season_mapping_approved": False,
    "forecast_cutoff_verified": False,
    "target_units_verified": False,
    "target_imputation": False,
    "weather_imputation": False,
    "v1_model_modified": False,
    "v1_test_data_loaded": False,
    "model_retraining": False,
    "integration_approved": False,
    "training_approved": False,
    "complete": True,
    "data_path": str(RAW),
    "report_path": str(OUT)
}

save_json(
    OUT / "summary.json",
    summary
)

manifest = []

for folder in [OUT, RAW]:

    for path in sorted(folder.glob("*")):

        if path.is_file():

            manifest.append({
                "file": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256(path)
            })

save_json(
    OUT / "output_manifest.json",
    manifest
)

print("\n" + "=" * 75)
print("FINAL NASA POWER PILOT SUMMARY")
print("=" * 75)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

if summary["pilot_pass"]:

    print("\nSTATUS: WEATHER PILOT PASS")

else:

    print("\nSTATUS: WEATHER PILOT NEEDS REVIEW")

print("FULL WEATHER DOWNLOAD: PENDING")
print("TRAINING APPROVAL: PENDING")
print("V1 ARTIFACTS PRESERVED")
print("=" * 75)
