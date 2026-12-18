import json
import math
import time
import hashlib
import shutil
import zipfile
import tempfile

from pathlib import Path
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import shapefile
import rasterio

from rasterio.mask import raster_geometry_mask
from pyproj import CRS, Transformer
from shapely.geometry import shape, mapping
from shapely.ops import transform, unary_union
from shapely.validation import make_valid


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now(
    timezone.utc
).strftime("%Y%m%d_%H%M%S_%f")

RAW_DIR = ROOT / "data" / "raw" / "soilgrids"
OUT_DIR = ROOT / "data" / "interim" / RUN_ID

REPORT_DIR = (
    ROOT / "reports" / "phase03c" / RUN_ID
)

for directory in [
    RAW_DIR,
    OUT_DIR,
    REPORT_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

DEPTH = "5-15cm"

RESOLUTION = 250

MIN_COVERAGE = 0.50

LAYERS = {
    "phh2o": {
        "feature": "soil_ph",
        "factor": 10,
        "unit": "pH",
        "minimum": 0,
        "maximum": 14
    },
    "soc": {
        "feature": "soil_soc_g_kg",
        "factor": 10,
        "unit": "g/kg",
        "minimum": 0,
        "maximum": 1000
    },
    "nitrogen": {
        "feature": "soil_nitrogen_g_kg",
        "factor": 100,
        "unit": "g/kg",
        "minimum": 0,
        "maximum": 1000
    },
    "clay": {
        "feature": "soil_clay_pct",
        "factor": 10,
        "unit": "%",
        "minimum": 0,
        "maximum": 100
    },
    "sand": {
        "feature": "soil_sand_pct",
        "factor": 10,
        "unit": "%",
        "minimum": 0,
        "maximum": 100
    },
    "silt": {
        "feature": "soil_silt_pct",
        "factor": 10,
        "unit": "%",
        "minimum": 0,
        "maximum": 100
    }
}

WCS_CRS = (
    "http://www.opengis.net/def/crs/EPSG/0/152160"
)

NATIVE_CRS = CRS.from_proj4(
    "+proj=igh +lat_0=0 +lon_0=0 "
    "+datum=WGS84 +units=m +no_defs"
)


def save_json(data, path):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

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


def latest_summary(phase):

    summaries = sorted(
        (ROOT / "reports" / phase).glob(
            "*/summary.json"
        ),
        reverse=True
    )

    if not summaries:

        raise RuntimeError(
            f"Missing summary: {phase}"
        )

    with open(
        summaries[0],
        encoding="utf-8"
    ) as file:

        return json.load(file)


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


print("=" * 65)
print("PHASE 03C - SOILGRIDS REGIONAL SOIL COLLECTION")
print("=" * 65)


# ============================================================
# 2. CHECK PREVIOUS PHASES
# ============================================================

print("\n[1/6] Validating previous phases...")

phase03b = latest_summary("phase03b")
phase03b2 = latest_summary("phase03b2")

if not phase03b.get("zip_integrity_pass"):

    raise RuntimeError(
        "RiceAtlas archive was not verified."
    )

if not phase03b2.get("complete"):

    raise RuntimeError(
        "Season window validation incomplete."
    )

mapping_path = (
    Path(phase03b2["report_path"])
    / "province_mapping_audit.csv"
)

province_audit = pd.read_csv(
    mapping_path,
    encoding="utf-8-sig"
)

if province_audit["province"].nunique() != 11:

    raise RuntimeError(
        "Expected 11 provinces."
    )

zip_path = (
    ROOT
    / "data"
    / "raw"
    / "riceatlas"
    / "RiceCalendar_v1.zip"
)

manifest_path = (
    Path(phase03b["report_path"])
    / "source_manifest.json"
)

with open(
    manifest_path,
    encoding="utf-8"
) as file:

    riceatlas_manifest = json.load(file)

zip_entry = next(
    (
        entry
        for entry in riceatlas_manifest
        if entry["filename"]
        == "RiceCalendar_v1.zip"
    ),
    None
)

if not zip_entry:

    raise RuntimeError(
        "RiceAtlas source hash not found."
    )

if sha256_file(zip_path) != zip_entry["sha256"]:

    raise RuntimeError(
        "RiceAtlas archive hash mismatch."
    )

print("RiceAtlas archive SHA256: PASS")
print("Season windows: PASS")
print("Target provinces: 11")


# ============================================================
# 3. BUILD PROVINCE REFERENCE GEOMETRIES
# ============================================================

print("\n[2/6] Reading reference geometries...")

geometries = {}

required_extensions = [
    ".shp",
    ".shx",
    ".dbf",
    ".prj"
]


def polygon_only(geometry):

    geometry = make_valid(geometry)

    if geometry.geom_type in [
        "Polygon",
        "MultiPolygon"
    ]:

        return geometry

    if hasattr(geometry, "geoms"):

        parts = [

            polygon_only(part)

            for part in geometry.geoms

            if part.geom_type in [
                "Polygon",
                "MultiPolygon",
                "GeometryCollection"
            ]
        ]

        parts = [
            part
            for part in parts
            if not part.is_empty
        ]

        if parts:
            return unary_union(parts)

    raise ValueError(
        "No valid polygon geometry found."
    )


with tempfile.TemporaryDirectory(
    dir=RAW_DIR
) as temporary:

    temporary = Path(temporary)

    with zipfile.ZipFile(zip_path) as archive:

        members = archive.namelist()

        for extension in required_extensions:

            filename = (
                "RiceCalendar_v1" + extension
            )

            matches = [

                member

                for member in members

                if Path(member).name == filename
            ]

            if len(matches) != 1:

                raise RuntimeError(
                    f"Missing or ambiguous {filename}"
                )

            destination = temporary / filename

            with archive.open(matches[0]) as src:

                with open(
                    destination,
                    "wb"
                ) as dst:

                    shutil.copyfileobj(src, dst)

    source_crs = CRS.from_wkt(
        (
            temporary
            / "RiceCalendar_v1.prj"
        ).read_text(
            encoding="utf-8-sig"
        )
    )

    reader = shapefile.Reader(
        str(
            temporary
            / "RiceCalendar_v1.shp"
        ),
        encoding="utf-8"
    )

    try:

        for province, group in province_audit.groupby(
            "province"
        ):

            parts = []

            for _, item in group.iterrows():

                index = int(
                    item["source_record_index"]
                )

                shape_record = reader.shapeRecord(
                    index
                )

                attributes = (
                    shape_record.record.as_dict()
                )

                actual_region = str(
                    attributes["SUB_REGION"]
                ).strip()

                expected_region = str(
                    item["riceatlas_subregion"]
                ).strip()

                if actual_region != expected_region:

                    raise RuntimeError(
                        f"Geometry attribute mismatch: "
                        f"{province}"
                    )

                polygon = shape(
                    shape_record.shape.__geo_interface__
                )

                polygon = polygon_only(
                    polygon
                )

                if polygon.is_empty:

                    raise RuntimeError(
                        f"Empty polygon: {province}"
                    )

                parts.append(polygon)

            geometries[province] = polygon_only(
                unary_union(parts)
            )

            print(
                province,
                "geometry: PASS"
            )

    finally:

        reader.close()


# ============================================================
# 4. CREATE SOILGRIDS DOWNLOAD BOUNDING BOX
# ============================================================

print("\n[3/6] Building regional bounding box...")

to_native = Transformer.from_crs(
    source_crs,
    NATIVE_CRS,
    always_xy=True
)

native_geometries = {

    province: transform(
        to_native.transform,
        geometry
    )

    for province, geometry in geometries.items()
}

combined = unary_union(
    list(native_geometries.values())
)

xmin, ymin, xmax, ymax = combined.bounds

# Add a small buffer and align to 250 m grid.

xmin = (
    math.floor(xmin / RESOLUTION)
    * RESOLUTION - 500
)

ymin = (
    math.floor(ymin / RESOLUTION)
    * RESOLUTION - 500
)

xmax = (
    math.ceil(xmax / RESOLUTION)
    * RESOLUTION + 500
)

ymax = (
    math.ceil(ymax / RESOLUTION)
    * RESOLUTION + 500
)

estimated_pixels = int(
    (xmax - xmin) / RESOLUTION
    * (ymax - ymin) / RESOLUTION
)

if not 0 < estimated_pixels < 15000000:

    raise RuntimeError(
        "Unexpected raster extent. "
        "Review boundary CRS."
    )

print(
    "Projected bounding box:",
    [xmin, ymin, xmax, ymax]
)

print(
    "Estimated pixels per layer:",
    estimated_pixels
)

save_json({
    "source_crs": source_crs.to_string(),
    "native_crs": NATIVE_CRS.to_string(),
    "bbox": [xmin, ymin, xmax, ymax],
    "estimated_pixels": estimated_pixels,
    "resolution_m": RESOLUTION,
    "depth": DEPTH
}, REPORT_DIR / "spatial_configuration.json")

to_wgs84 = Transformer.from_crs(
    source_crs,
    "EPSG:4326",
    always_xy=True
)

boundary_geojson = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {
                "province": province
            },
            "geometry": mapping(
                transform(
                    to_wgs84.transform,
                    geometry
                )
            )
        }

        for province, geometry in geometries.items()
    ]
}

save_json(
    boundary_geojson,
    OUT_DIR / "reference_province_boundaries.geojson"
)


# ============================================================
# 5. DOWNLOAD SOILGRIDS RASTERS
# ============================================================

def download_tiff(url, output):

    if output.exists():

        try:

            with rasterio.open(output) as src:

                if (
                    src.count >= 1
                    and src.crs is not None
                ):

                    print("  Using cached GeoTIFF")
                    return

        except Exception:

            pass

    temporary = output.with_suffix(".part")

    for attempt in range(1, 3):

        try:

            request = Request(
                url,
                headers={
                    "User-Agent":
                        "CropYieldTFT-Research/1.0"
                }
            )

            with urlopen(
                request,
                timeout=180
            ) as response:

                raw = response.read()

            valid_magic = raw[:4] in [
                b"II*\x00",
                b"MM\x00*",
                b"II+\x00",
                b"MM\x00+"
            ]

            if not valid_magic:

                preview = raw[:1000].decode(
                    "utf-8",
                    errors="replace"
                )

                raise RuntimeError(
                    f"WCS did not return GeoTIFF: "
                    f"{preview}"
                )

            temporary.write_bytes(raw)

            with rasterio.open(temporary) as src:

                if src.crs is None:

                    raise RuntimeError(
                        "Downloaded raster has no CRS."
                    )

            temporary.replace(output)

            print(
                "  Downloaded:",
                round(
                    len(raw) / 1024 / 1024,
                    2
                ),
                "MB"
            )

            time.sleep(2)

            return

        except HTTPError as error:

            body = error.read().decode(
                "utf-8",
                errors="replace"
            )

            print(
                f"HTTP {error.code}: "
                f"{body[:1000]}"
            )

            if error.code not in [
                429, 500, 502, 503, 504
            ]:

                raise

            if attempt == 2:
                raise

            time.sleep(20)

        except Exception as error:

            print(
                f"Attempt {attempt}: {error}"
            )

            if attempt == 2:
                raise

            time.sleep(10)


print("\n[4/6] Downloading SoilGrids layers...")

rasters = {}
source_manifest = []

for index, (property_name, config) in enumerate(
    LAYERS.items(),
    start=1
):

    coverage_id = (
        f"{property_name}_{DEPTH}_mean"
    )

    query = [

        ("map", f"/map/{property_name}.map"),
        ("SERVICE", "WCS"),
        ("VERSION", "2.0.1"),
        ("REQUEST", "GetCoverage"),
        ("COVERAGEID", coverage_id),
        ("FORMAT", "GEOTIFF_INT16"),
        ("SUBSET", f"X({xmin},{xmax})"),
        ("SUBSET", f"Y({ymin},{ymax})"),
        ("SUBSETTINGCRS", WCS_CRS),
        ("OUTPUTCRS", WCS_CRS)
    ]

    url = (
        "https://maps.isric.org/mapserv?"
        + urlencode(query)
    )

    cache_id = hashlib.sha256(
        url.encode("utf-8")
    ).hexdigest()[:12]

    output = RAW_DIR / (
        f"{coverage_id}_{cache_id}.tif"
    )

    print(
        f"\n[{index}/{len(LAYERS)}] "
        f"{coverage_id}",
        flush=True
    )

    try:

        download_tiff(url, output)

        with rasterio.open(output) as src:

            resolution = tuple(
                abs(value)
                for value in src.res
            )

            if not all(
                np.isclose(
                    value,
                    RESOLUTION,
                    rtol=0.05
                )
                for value in resolution
            ):

                raise RuntimeError(
                    f"Unexpected raster resolution: "
                    f"{resolution}"
                )

            source_manifest.append({
                "property": property_name,
                "coverage_id": coverage_id,
                "depth": DEPTH,
                "file": str(output),
                "sha256": sha256_file(output),
                "url": url,
                "width": src.width,
                "height": src.height,
                "resolution": list(resolution),
                "crs": src.crs.to_wkt(),
                "conversion_factor":
                    config["factor"],
                "output_unit":
                    config["unit"]
            })

        rasters[property_name] = output

        save_json(
            source_manifest,
            REPORT_DIR / "source_manifest.json"
        )

    except Exception as error:

        save_json({
            "failed_layer": coverage_id,
            "url": url,
            "error": str(error),
            "completed_layers": list(rasters)
        }, REPORT_DIR / "download_error.json")

        raise


# ============================================================
# 6. COMPUTE REGIONAL SOIL STATISTICS
# ============================================================

print("\n[5/6] Computing regional soil statistics...")

results = []
quality_rows = []

for province, geometry in geometries.items():

    record = {
        "province": province
    }

    print("\nProvince:", province)

    for property_name, config in LAYERS.items():

        with rasterio.open(
            rasters[property_name]
        ) as src:

            transformer = Transformer.from_crs(
                source_crs,
                CRS.from_wkt(
                    src.crs.to_wkt()
                ),
                always_xy=True
            )

            projected = transform(
                transformer.transform,
                geometry
            )

            bxmin, bymin, bxmax, bymax = (
                projected.bounds
            )

            bounds = src.bounds

            if (
                bxmin < bounds.left - RESOLUTION
                or bymin < bounds.bottom - RESOLUTION
                or bxmax > bounds.right + RESOLUTION
                or bymax > bounds.top + RESOLUTION
            ):

                raise RuntimeError(
                    f"Incomplete raster coverage: "
                    f"{province}"
                )

            outside_mask, _, window = (
                raster_geometry_mask(
                    src,
                    [mapping(projected)],
                    all_touched=False,
                    crop=True
                )
            )

            raw_data = src.read(
                1,
                window=window,
                masked=True
            )

            inside = ~outside_mask

            values = (
                raw_data.data.astype("float64")
                / config["factor"]
            )

            available = (
                inside
                & ~np.ma.getmaskarray(raw_data)
                & np.isfinite(values)
            )

            physical = (
                (values >= config["minimum"])
                & (values <= config["maximum"])
            )

            valid = available & physical

            sample = values[valid]

            total_pixels = int(
                inside.sum()
            )

            valid_pixels = int(
                valid.sum()
            )

            invalid_pixels = int(
                (available & ~physical).sum()
            )

            coverage = (
                valid_pixels / total_pixels
                if total_pixels > 0
                else 0.0
            )

            mean_value = (
                float(sample.mean())
                if len(sample) > 0
                else np.nan
            )

            record[
                config["feature"]
            ] = mean_value

            quality_rows.append({
                "province": province,
                "property": property_name,
                "feature": config["feature"],
                "unit": config["unit"],
                "depth": DEPTH,
                "total_polygon_pixels":
                    total_pixels,
                "valid_pixels":
                    valid_pixels,
                "invalid_pixels":
                    invalid_pixels,
                "coverage_fraction":
                    coverage,
                "mean":
                    mean_value,
                "std": (
                    float(sample.std())
                    if len(sample) > 0
                    else np.nan
                ),
                "minimum": (
                    float(sample.min())
                    if len(sample) > 0
                    else np.nan
                ),
                "maximum": (
                    float(sample.max())
                    if len(sample) > 0
                    else np.nan
                ),
                "review_required": bool(
                    coverage < MIN_COVERAGE
                    or invalid_pixels > 0
                    or len(sample) == 0
                )
            })

            print(
                f"  {property_name}: "
                f"mean={mean_value:.3f}, "
                f"coverage={coverage:.1%}"
            )

    results.append(record)

soil = pd.DataFrame(results).sort_values(
    "province"
)

quality = pd.DataFrame(quality_rows)

soil["texture_sum_pct"] = (

    soil["soil_clay_pct"]
    + soil["soil_sand_pct"]
    + soil["soil_silt_pct"]
)

texture_flags = soil[
    (
        soil["texture_sum_pct"] - 100
    ).abs() > 5
]

save_csv(
    soil[
        ["province"] + [
            config["feature"]
            for config in LAYERS.values()
        ]
    ],
    OUT_DIR / "soil_static_features.csv"
)

save_csv(
    soil,
    REPORT_DIR / "soil_full_statistics.csv"
)

save_csv(
    quality,
    REPORT_DIR / "soil_quality_report.csv"
)

save_csv(
    quality[
        quality["review_required"]
    ],
    REPORT_DIR / "soil_quality_issues.csv"
)

save_csv(
    texture_flags,
    REPORT_DIR / "texture_review_required.csv"
)


# ============================================================
# 7. FINAL VALIDATION
# ============================================================

print("\n[6/6] FINAL RESULTS")
print("=" * 65)

feature_names = [
    config["feature"]
    for config in LAYERS.values()
]

missing_cells = int(
    soil[feature_names]
    .isna()
    .sum()
    .sum()
)

duplicates = int(
    soil["province"].duplicated().sum()
)

quality_issues = int(
    quality["review_required"].sum()
)

expected_provinces = set(
    province_audit["province"]
)

complete = (
    len(soil) == 11
    and set(soil["province"])
        == expected_provinces
    and len(rasters) == len(LAYERS)
    and duplicates == 0
    and missing_cells == 0
    and quality_issues == 0
    and len(texture_flags) == 0
)

summary = {
    "source": "ISRIC SoilGrids",
    "access_method": "WCS",
    "depth": DEPTH,
    "resolution_m": RESOLUTION,
    "provinces": len(soil),
    "soil_variables": len(feature_names),
    "downloaded_rasters": len(rasters),
    "expected_feature_cells": 11 * len(feature_names),
    "missing_feature_cells": missing_cells,
    "duplicate_provinces": duplicates,
    "quality_review_rows": quality_issues,
    "texture_review_rows": len(texture_flags),
    "minimum_coverage_fraction": float(
        quality["coverage_fraction"].min()
    ),
    "complete": bool(complete),
    "aggregation": (
        "Mean of valid raster pixels inside "
        "RiceAtlas reference-region polygons."
    ),
    "crop_area_weighted": False,
    "annual_observed_soil_data": False,
    "historical_publication_vintage_verified": False,
    "soil_dataset": str(
        OUT_DIR / "soil_static_features.csv"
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

print("\nSOIL FEATURE TABLE:")

print(
    soil.round(3).to_string(index=False)
)

if complete:

    print(
        "\nSTATUS: SOIL DATA VALIDATION PASS"
    )

else:

    print(
        "\nSTATUS: SOIL QUALITY REVIEW REQUIRED"
    )

print("=" * 65)

