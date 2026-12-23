from pathlib import Path
from datetime import datetime
import hashlib
import json
import math
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests

from rasterio.features import geometry_mask
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]
RUN = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUT = ROOT / "reports" / "phase12d4b" / RUN
DATA = ROOT / "data" / "external" / "mekong_soil" / RUN
CACHE = ROOT / "data" / "external" / "mekong_soil_cache"

for folder in [OUT, DATA, CACHE]:
    folder.mkdir(parents=True, exist_ok=True)

AUDIT = (
    ROOT / "reports" / "phase12d4a"
    / "20261223_084841_048849"
)

CALENDAR = (
    ROOT / "reports" / "phase12d1"
    / "20261223_083754_976655"
    / "mekong_calendar_candidates.csv"
)

ZIP = ROOT / "data" / "raw" / "riceatlas" / "RiceCalendar_v1.zip"

DEPTH = "5-15cm"
RESOLUTION = 250
MIN_COVERAGE = 0.50
TEXTURE_TOLERANCE = 1.0
MAX_PARTIAL_INVALID = 0.01

WCS = "https://maps.isric.org/mapserv"
WCS_CRS = "http://www.opengis.net/def/crs/EPSG/0/152160"

LAYERS = {
    "phh2o": ("soil_ph", 10, 0.01, 14),
    "soc": ("soil_soc_g_kg", 10, 0, 1000),
    "nitrogen": ("soil_nitrogen_g_kg", 100, 0, 1000),
    "clay": ("soil_clay_pct", 10, 0, 100),
    "sand": ("soil_sand_pct", 10, 0, 100),
    "silt": ("soil_silt_pct", 10, 0, 100)
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def save_json(path, value):
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def export(df, path):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def main():

    print("=" * 65)
    print("PHASE 12D4B - MEKONG SOILGRIDS")
    print("13 PROVINCES | 6 SOIL VARIABLES")
    print("=" * 65)

    # 1. Verify previous resources.

    print("[1/7] Verifying source resources...")

    previous = json.loads(
        (AUDIT / "summary.json").read_text(
            encoding="utf-8-sig"
        )
    )

    require(
        previous["complete"],
        "Phase 12D4A incomplete."
    )

    protected = {}

    manifest = json.loads(
        (AUDIT / "output_manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )

    for item in manifest:
        path = Path(item["file"])

        require(
            sha256(path) == item["sha256"],
            f"Source checksum mismatch: {path}"
        )

        protected[path] = item["sha256"]

    require(ZIP.is_file(), "RiceAtlas ZIP missing.")
    require(CALENDAR.is_file(), "Calendar CSV missing.")

    protected[ZIP] = sha256(ZIP)
    protected[CALENDAR] = sha256(CALENDAR)

    # Reuse the actual CRS of the V1 rasters.

    old_rasters = sorted(
        (ROOT / "data" / "raw" / "soilgrids").glob("*.tif")
    )

    require(
        len(old_rasters) == 6,
        "Expected six original V1 rasters."
    )

    native_crs = None

    for path in old_rasters:

        protected[path] = sha256(path)

        with rasterio.open(path) as src:

            require(
                src.crs is not None,
                "V1 raster CRS missing."
            )

            if native_crs is None:
                native_crs = src.crs

            require(
                src.crs == native_crs,
                "V1 raster CRS mismatch."
            )

    require(
        native_crs.is_projected,
        "Expected projected SoilGrids CRS."
    )

    print("V1 native CRS:", native_crs)

    # 2. Extract the exact RiceAtlas records.

    print("[2/7] Extracting province polygons...")

    candidates = pd.read_csv(
        CALENDAR,
        encoding="utf-8-sig"
    )

    require(
        len(candidates) == 13,
        "Expected 13 RiceAtlas records."
    )

    require(
        candidates["audit_province"].is_unique,
        "Duplicate province mapping."
    )

    source = gpd.read_file(
        "zip://" + ZIP.as_posix()
        + "!RiceCalendar_v1.shp"
    )

    require(
        source.crs is not None,
        "RiceAtlas CRS missing."
    )

    require(
        "OBJECTID" in candidates.columns
        and "OBJECTID" in source.columns,
        "RiceAtlas OBJECTID missing."
    )

    require(
        candidates["OBJECTID"].is_unique,
        "Duplicate RiceAtlas object IDs."
    )

    records = []

    for _, row in candidates.iterrows():

        matched = source[
            source["OBJECTID"] == row["OBJECTID"]
        ]

        require(
            len(matched) == 1,
            f"Ambiguous geometry: {row['audit_province']}"
        )

        geom = matched.geometry.iloc[0]

        require(
            geom is not None and not geom.is_empty,
            "Empty source geometry."
        )

        records.append({
            "province": row["audit_province"],
            "OBJECTID": int(row["OBJECTID"]),
            "geometry": geom
        })

    regions = gpd.GeoDataFrame(
        records,
        geometry="geometry",
        crs=source.crs
    )

    regions["geometry"] = regions.geometry.make_valid()

    require(
        regions.geometry.geom_type.isin(
            ["Polygon", "MultiPolygon"]
        ).all(),
        "Unexpected geometry type."
    )

    regions.to_crs("EPSG:4326").to_file(
        DATA / "mekong_riceatlas_boundaries.geojson",
        driver="GeoJSON"
    )

    regions = regions.to_crs(native_crs)

    xmin, ymin, xmax, ymax = regions.total_bounds

    xmin = math.floor(xmin / 250) * 250 - 500
    ymin = math.floor(ymin / 250) * 250 - 500
    xmax = math.ceil(xmax / 250) * 250 + 500
    ymax = math.ceil(ymax / 250) * 250 + 500

    estimated_pixels = int(
        (xmax - xmin) / 250
        * (ymax - ymin) / 250
    )

    require(
        0 < estimated_pixels < 15000000,
        "Unexpected raster extent."
    )

    save_json(
        OUT / "spatial_configuration.json",
        {
            "provinces": len(regions),
            "bbox": [xmin, ymin, xmax, ymax],
            "native_crs": native_crs.to_wkt(),
            "estimated_pixels": estimated_pixels,
            "resolution_m": RESOLUTION,
            "depth": DEPTH
        }
    )

    print("Polygons:", len(regions))
    print("Estimated pixels:", estimated_pixels)

    # 3. Download six WCS raster layers.

    print("[3/7] Downloading SoilGrids rasters...")

    paths = {}
    sources = []

    session = requests.Session()

    def inspect_raster(path):

        with rasterio.open(path) as src:

            require(
                src.crs == native_crs,
                "Raster CRS differs from V1."
            )

            require(
                src.count == 1,
                "Unexpected raster band count."
            )

            require(
                all(
                    np.isclose(abs(x), 250, rtol=0.05)
                    for x in src.res
                ),
                "Unexpected raster resolution."
            )

            require(
                src.bounds.left <= regions.total_bounds[0]
                and src.bounds.bottom <= regions.total_bounds[1]
                and src.bounds.right >= regions.total_bounds[2]
                and src.bounds.top >= regions.total_bounds[3],
                "Incomplete polygon coverage."
            )

            return {
                "width": src.width,
                "height": src.height,
                "resolution": list(src.res),
                "nodata": str(src.nodata),
                "crs": src.crs.to_wkt(),
                "tags": src.tags()
            }

    for index, name in enumerate(LAYERS, 1):

        coverage = f"{name}_{DEPTH}_mean"

        params = [
            ("map", f"/map/{name}.map"),
            ("SERVICE", "WCS"),
            ("VERSION", "2.0.1"),
            ("REQUEST", "GetCoverage"),
            ("COVERAGEID", coverage),
            ("FORMAT", "GEOTIFF_INT16"),
            ("SUBSET", f"X({xmin},{xmax})"),
            ("SUBSET", f"Y({ymin},{ymax})"),
            ("SUBSETTINGCRS", WCS_CRS),
            ("OUTPUTCRS", WCS_CRS)
        ]

        url = requests.Request(
            "GET", WCS, params=params
        ).prepare().url

        key = hashlib.sha256(
            url.encode()
        ).hexdigest()[:16]

        path = CACHE / f"{coverage}_{key}.tif"
        checksum = path.with_suffix(".sha256")

        cached = False

        if path.exists() and checksum.exists():

            try:
                require(
                    sha256(path) ==
                    checksum.read_text().strip(),
                    "Cache checksum mismatch."
                )

                metadata = inspect_raster(path)
                cached = True

            except Exception:
                cached = False

        print(
            f"  [{index}/6] {coverage}",
            flush=True
        )

        if not cached:

            for attempt in range(1, 5):

                try:
                    response = session.get(
                        url,
                        timeout=(30, 300)
                    )

                    response.raise_for_status()

                    temp = path.with_suffix(".tmp.tif")
                    temp.write_bytes(response.content)

                    metadata = inspect_raster(temp)

                    temp.replace(path)

                    checksum.write_text(
                        sha256(path),
                        encoding="utf-8"
                    )

                    time.sleep(2)
                    break

                except Exception as error:

                    print(
                        f"  Attempt {attempt}/4: {error}",
                        flush=True
                    )

                    if attempt == 4:
                        raise

                    time.sleep(10 * attempt)

        paths[name] = path

        sources.append({
            "property": name,
            "coverage_id": coverage,
            "url": url,
            "file": str(path),
            "sha256": sha256(path),
            "cached": cached,
            "metadata": metadata
        })

        save_json(
            OUT / "raster_source_manifest.json",
            sources
        )

        print(
            "  CACHE HIT" if cached else "  DOWNLOAD PASS"
        )

    # 4. Verify raster alignment.

    print("[4/7] Checking raster alignment...")

    raw = {}
    available = {}
    reference = None

    for name, path in paths.items():

        with rasterio.open(path) as src:

            grid = (
                src.shape,
                src.transform,
                src.crs
            )

            if reference is None:
                reference = grid

            require(
                grid == reference,
                f"Raster grid mismatch: {name}"
            )

            raster = src.read(1, masked=True)

            raw[name] = raster.data.astype(np.float64)

            available[name] = (
                ~np.ma.getmaskarray(raster)
                & np.isfinite(raw[name])
            )

    shape, affine, crs = reference

    print("Raster shape:", shape)
    print("Grid alignment: PASS")

    # 5. Apply V1-compatible common pixel masks.

    print("[5/7] Building common pixel masks...")

    common_available = np.logical_and.reduce(
        list(available.values())
    )

    all_zero = (
        common_available
        & np.logical_and.reduce(
            [x == 0 for x in raw.values()]
        )
    )

    converted = {}
    physical = {}

    for name, config in LAYERS.items():

        feature, factor, lower, upper = config

        values = raw[name] / factor

        converted[name] = values

        physical[name] = (
            (values >= lower)
            & (values <= upper)
        )

    all_physical = np.logical_and.reduce(
        list(physical.values())
    )

    texture_sum = (
        converted["clay"]
        + converted["sand"]
        + converted["silt"]
    )

    texture_ok = (
        np.abs(texture_sum - 100)
        <= TEXTURE_TOLERANCE
    )

    partial_invalid = (
        common_available
        & ~all_zero
        & ~all_physical
    )

    other_physical = np.logical_and.reduce([
        physical[name]
        for name in LAYERS
        if name != "phh2o"
    ])

    identified_ph_zero = (
        partial_invalid
        & (raw["phh2o"] == 0)
        & other_physical
        & texture_ok
    )

    unexplained = (
        partial_invalid
        & ~identified_ph_zero
    )

    texture_bad = (
        common_available
        & ~all_zero
        & all_physical
        & ~texture_ok
    )

    valid_common = (
        common_available
        & ~all_zero
        & all_physical
        & texture_ok
    )

    # 6. Aggregate soil pixels by province.

    print("[6/7] Aggregating province soil features...")

    results = []
    audits = []

    for _, row in regions.iterrows():

        province = row["province"]

        inside = geometry_mask(
            [mapping(row.geometry)],
            out_shape=shape,
            transform=affine,
            invert=True,
            all_touched=False
        )

        total = int(inside.sum())

        require(total > 0, "Empty polygon pixel mask.")

        valid = inside & valid_common
        count = int(valid.sum())

        coverage = count / total

        partial = int(
            (inside & partial_invalid).sum()
        )

        partial_fraction = partial / total

        unknown = int(
            (inside & unexplained).sum()
        )

        bad_texture = int(
            (inside & texture_bad).sum()
        )

        review = (
            count == 0
            or coverage < MIN_COVERAGE
            or partial_fraction > MAX_PARTIAL_INVALID
            or unknown > 0
            or bad_texture > 0
        )

        record = {
            "province": province,
            "region": "mekong_delta"
        }

        for name, config in LAYERS.items():

            record[config[0]] = (
                float(converted[name][valid].mean())
                if count else np.nan
            )

        record["texture_sum_pct"] = (
            float(texture_sum[valid].mean())
            if count else np.nan
        )

        results.append(record)

        audits.append({
            "province": province,
            "total_pixels": total,
            "valid_common_pixels": count,
            "common_coverage_fraction": coverage,
            "all_six_zero_excluded": int(
                (inside & all_zero).sum()
            ),
            "partial_invalid_pixels": partial,
            "partial_invalid_fraction": partial_fraction,
            "identified_ph_zero": int(
                (inside & identified_ph_zero).sum()
            ),
            "unexplained_pixels": unknown,
            "texture_bad_pixels": bad_texture,
            "review_required": bool(review)
        })

        print(
            f"  {province}: "
            f"coverage={coverage:.2%}, "
            f"review={review}"
        )

    soil = pd.DataFrame(results)
    quality = pd.DataFrame(audits)

    features = [x[0] for x in LAYERS.values()]

    missing = int(
        soil[features].isna().sum().sum()
    )

    review_count = int(
        quality["review_required"].sum()
    )

    approved = (
        len(soil) == 13
        and soil["province"].is_unique
        and missing == 0
        and review_count == 0
    )

    export(
        soil,
        DATA / "mekong_soil_static_features.csv"
    )

    export(
        quality,
        OUT / "soil_pixel_quality.csv"
    )

    export(
        quality[quality["review_required"]],
        OUT / "soil_review_required.csv"
    )

    # 7. Verify protected resources and summarize.

    print("[7/7] Final verification...")

    for path, expected in protected.items():

        require(
            sha256(path) == expected,
            f"Protected source changed: {path}"
        )

    for item in sources:

        require(
            sha256(Path(item["file"])) == item["sha256"],
            "Downloaded raster checksum mismatch."
        )

    summary = {
        "phase": "12D4B_SOILGRIDS_COLLECTION",
        "source": "ISRIC SoilGrids WCS",
        "depth": DEPTH,
        "resolution_m": RESOLUTION,
        "provinces": len(soil),
        "rasters_verified": len(paths),
        "rasters_grid_aligned": True,
        "soil_variables": len(features),
        "expected_feature_cells": 78,
        "missing_feature_cells": missing,
        "minimum_common_coverage": float(
            quality["common_coverage_fraction"].min()
        ),
        "all_six_zero_excluded": int(
            quality["all_six_zero_excluded"].sum()
        ),
        "partial_invalid_pixels": int(
            quality["partial_invalid_pixels"].sum()
        ),
        "identified_ph_zero_pixels": int(
            quality["identified_ph_zero"].sum()
        ),
        "unexplained_pixels": int(
            quality["unexplained_pixels"].sum()
        ),
        "remaining_texture_bad_pixels": int(
            quality["texture_bad_pixels"].sum()
        ),
        "quality_review_rows": review_count,
        "common_mask_used": True,
        "texture_renormalized": False,
        "soil_imputation": False,
        "crop_area_weighted": False,
        "annual_observed_soil_data": False,
        "soil_version_verified": False,
        "historical_publication_vintage_verified": False,
        "soil_quality_pass": bool(approved),
        "protected_files_verified": len(protected),
        "v1_model_modified": False,
        "model_retraining": False,
        "integration_approved": False,
        "training_approved": False,
        "complete": bool(approved),
        "data_path": str(DATA),
        "report_path": str(OUT)
    }

    save_json(
        OUT / "summary.json",
        summary
    )

    report = (
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        )
        + "\n\nSOIL FEATURES\n"
        + soil.to_string(index=False)
        + "\n\nPIXEL QUALITY\n"
        + quality.to_string(index=False)
    )

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        report,
        encoding="utf-8"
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

    print("\n" + "=" * 65)
    print(
        "STATUS: SOIL COLLECTION PASS"
        if approved
        else "STATUS: SOIL QUALITY REVIEW REQUIRED"
    )

    print("Provinces:", len(soil))
    print("Missing cells:", missing)
    print("Review rows:", review_count)
    print("Training approval: PENDING")
    print("REPORT:", OUT / "REPORT_TO_CHATGPT.txt")
    print("=" * 65)


if __name__ == "__main__":

    try:
        main()

    except Exception:

        import traceback

        error = traceback.format_exc()

        (OUT / "REPORT_TO_CHATGPT.txt").write_text(
            error,
            encoding="utf-8"
        )

        print(error)
        print("ERROR REPORT:", OUT / "REPORT_TO_CHATGPT.txt")
        raise
