import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import rasterio

from rasterio.features import geometry_mask
from pyproj import CRS, Transformer
from shapely.geometry import shape, mapping
from shapely.ops import transform


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now(
    timezone.utc
).strftime("%Y%m%d_%H%M%S_%f")

OUT_DIR = ROOT / "data" / "interim" / RUN_ID

REPORT_DIR = (
    ROOT / "reports" / "phase03c2" / RUN_ID
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MIN_COVERAGE = 0.50

# Maximum texture closure error in percentage points.
# No renormalization is performed.

TEXTURE_TOLERANCE = 1.0

LAYERS = {
    "phh2o": {
        "feature": "soil_ph",
        "factor": 10,
        "min": 0.01,
        "max": 14
    },
    "soc": {
        "feature": "soil_soc_g_kg",
        "factor": 10,
        "min": 0,
        "max": 1000
    },
    "nitrogen": {
        "feature": "soil_nitrogen_g_kg",
        "factor": 100,
        "min": 0,
        "max": 1000
    },
    "clay": {
        "feature": "soil_clay_pct",
        "factor": 10,
        "min": 0,
        "max": 100
    },
    "sand": {
        "feature": "soil_sand_pct",
        "factor": 10,
        "min": 0,
        "max": 100
    },
    "silt": {
        "feature": "soil_silt_pct",
        "factor": 10,
        "min": 0,
        "max": 100
    }
}


def save_csv(df, path):

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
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


def load_json(path):

    with open(
        path,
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


print("=" * 70)
print("PHASE 03C2 - SOIL PIXEL QUALITY AUDIT")
print("=" * 70)


# ============================================================
# 2. LOAD SOIL SOURCE MANIFEST
# ============================================================

print("\n[1/6] Loading previous SoilGrids results...")

summaries = sorted(
    (
        ROOT
        / "reports"
        / "phase03c"
    ).glob("*/summary.json"),
    reverse=True
)

if not summaries:

    raise RuntimeError(
        "Phase 03C summary not found."
    )

previous = load_json(summaries[0])

previous_soil_path = Path(
    previous["soil_dataset"]
)

previous_report = Path(
    previous["report_path"]
)

previous_output = (
    previous_soil_path.parent
)

manifest = load_json(
    previous_report / "source_manifest.json"
)

boundaries_path = (
    previous_output
    / "reference_province_boundaries.geojson"
)

boundaries = load_json(
    boundaries_path
)

previous_soil = pd.read_csv(
    previous_soil_path,
    encoding="utf-8-sig"
)

if len(manifest) != 6:

    raise RuntimeError(
        "Expected six SoilGrids rasters."
    )

if len(boundaries["features"]) != 11:

    raise RuntimeError(
        "Expected 11 province geometries."
    )

print("Raster manifest:", len(manifest))
print("Province boundaries:", len(boundaries["features"]))


# ============================================================
# 3. VERIFY RASTERS AND GRID ALIGNMENT
# ============================================================

print("\n[2/6] Verifying rasters and grid alignment...")

arrays = {}
masks = {}
metadata_rows = []

reference_shape = None
reference_transform = None
reference_crs = None

for entry in manifest:

    property_name = entry["property"]

    if property_name not in LAYERS:

        raise RuntimeError(
            f"Unexpected layer: {property_name}"
        )

    path = Path(entry["file"])

    if not path.exists():

        raise FileNotFoundError(path)

    actual_hash = sha256_file(path)

    if actual_hash != entry["sha256"]:

        raise RuntimeError(
            f"SHA256 mismatch: {path.name}"
        )

    with rasterio.open(path) as src:

        if src.crs is None:

            raise RuntimeError(
                f"Missing CRS: {path.name}"
            )

        current_shape = (
            src.height,
            src.width
        )

        if reference_shape is None:

            reference_shape = current_shape
            reference_transform = src.transform
            reference_crs = src.crs

        else:

            same_grid = (
                current_shape == reference_shape
                and src.transform.almost_equals(
                    reference_transform
                )
                and src.crs == reference_crs
            )

            if not same_grid:

                raise RuntimeError(
                    f"Raster grid mismatch: "
                    f"{property_name}"
                )

        raster = src.read(
            1,
            masked=True
        )

        raw = raster.data.astype(
            np.float64
        )

        valid_mask = (
            ~np.ma.getmaskarray(raster)
            & np.isfinite(raw)
        )

        arrays[property_name] = raw

        masks[property_name] = valid_mask

        metadata_rows.append({
            "property": property_name,
            "file": str(path),
            "width": src.width,
            "height": src.height,
            "nodata": (
                str(src.nodata)
            ),
            "mask_flags": str(
                src.mask_flag_enums
            ),
            "raw_zero_pixels": int(
                (
                    valid_mask
                    & (raw == 0)
                ).sum()
            ),
            "masked_pixels": int(
                (~valid_mask).sum()
            ),
            "sha256_verified": True,
            "grid_aligned": True
        })

        print(
            property_name,
            "| SHA256: PASS",
            "| GRID: PASS",
            "| NODATA:", src.nodata
        )

if set(arrays) != set(LAYERS):

    raise RuntimeError(
        "Missing required soil layers."
    )

save_csv(
    pd.DataFrame(metadata_rows),
    REPORT_DIR / "raster_metadata_audit.csv"
)


# ============================================================
# 4. BUILD COMMON PIXEL MASKS
# ============================================================

print("\n[3/6] Inspecting pixel values...")

common_available = np.logical_and.reduce(
    list(masks.values())
)

all_six_zero = (
    common_available
    & np.logical_and.reduce([
        arrays[property_name] == 0
        for property_name in LAYERS
    ])
)

three_texture_zero = (
    common_available
    & (arrays["clay"] == 0)
    & (arrays["sand"] == 0)
    & (arrays["silt"] == 0)
)

texture_zero_other_nonzero = (
    three_texture_zero
    & ~all_six_zero
)

converted = {}

physically_valid = np.ones(
    reference_shape,
    dtype=bool
)

for property_name, config in LAYERS.items():

    values = (
        arrays[property_name]
        / config["factor"]
    )

    converted[property_name] = values

    physically_valid &= (
        np.isfinite(values)
        & (values >= config["min"])
        & (values <= config["max"])
    )

texture_sum = (
    converted["clay"]
    + converted["sand"]
    + converted["silt"]
)

unexplained_invalid = (
    common_available
    & ~all_six_zero
    & ~physically_valid
)

# Exclude explicitly masked cells and all-six-zero
# non-soil candidates. Do not adjust soil percentages.

common_valid = (
    common_available
    & ~all_six_zero
    & physically_valid
)

texture_bad = (
    common_valid
    & (
        np.abs(texture_sum - 100)
        > TEXTURE_TOLERANCE
    )
)

print(
    "All-six-zero pixels:",
    int(all_six_zero.sum())
)

print(
    "Unexplained invalid pixels:",
    int(unexplained_invalid.sum())
)

print(
    "Nonzero texture closure violations:",
    int(texture_bad.sum())
)


# ============================================================
# 5. COMPUTE PROVINCE STATISTICS
# ============================================================

print("\n[4/6] Computing region pixel audits...")

to_raster_crs = Transformer.from_crs(
    "EPSG:4326",
    CRS.from_wkt(
        reference_crs.to_wkt()
    ),
    always_xy=True
)

soil_results = []
quality_results = []
distribution_results = []

for feature in boundaries["features"]:

    province = feature[
        "properties"
    ]["province"]

    geom = shape(
        feature["geometry"]
    )

    projected = transform(
        to_raster_crs.transform,
        geom
    )

    inside = geometry_mask(
        [mapping(projected)],
        out_shape=reference_shape,
        transform=reference_transform,
        invert=True,
        all_touched=False
    )

    total_pixels = int(
        inside.sum()
    )

    if total_pixels == 0:

        raise RuntimeError(
            f"No pixels inside {province}"
        )

    valid = (
        inside
        & common_valid
    )

    valid_pixels = int(
        valid.sum()
    )

    masked_pixels = int(
        (
            inside
            & ~common_available
        ).sum()
    )

    zero_pixels = int(
        (
            inside
            & all_six_zero
        ).sum()
    )

    unexplained_count = int(
        (
            inside
            & unexplained_invalid
        ).sum()
    )

    texture_zero_mismatch = int(
        (
            inside
            & texture_zero_other_nonzero
        ).sum()
    )

    texture_bad_count = int(
        (
            inside
            & texture_bad
        ).sum()
    )

    coverage = (
        valid_pixels
        / total_pixels
    )

    texture_values = texture_sum[
        valid
    ]

    mean_texture = (
        float(texture_values.mean())
        if valid_pixels > 0
        else np.nan
    )

    record = {
        "province": province
    }

    for property_name, config in LAYERS.items():

        values = converted[
            property_name
        ][valid]

        record[
            config["feature"]
        ] = (
            float(values.mean())
            if len(values) > 0
            else np.nan
        )

    record["texture_sum_pct"] = mean_texture

    soil_results.append(record)

    review_required = (
        valid_pixels == 0
        or coverage < MIN_COVERAGE
        or unexplained_count > 0
        or texture_zero_mismatch > 0
        or texture_bad_count > 0
        or not np.isfinite(mean_texture)
        or abs(mean_texture - 100)
            > TEXTURE_TOLERANCE
    )

    quality_results.append({
        "province": province,
        "total_polygon_pixels":
            total_pixels,
        "metadata_masked_pixels":
            masked_pixels,
        "all_six_zero_excluded":
            zero_pixels,
        "valid_common_pixels":
            valid_pixels,
        "common_coverage_fraction":
            coverage,
        "texture_zero_other_nonzero":
            texture_zero_mismatch,
        "unexplained_invalid_pixels":
            unexplained_count,
        "texture_closure_bad_pixels":
            texture_bad_count,
        "mean_texture_sum_pct":
            mean_texture,
        "review_required":
            bool(review_required)
    })

    # Save the distribution of per-pixel texture totals.

    if valid_pixels > 0:

        sums, counts = np.unique(
            np.round(
                texture_values,
                1
            ),
            return_counts=True
        )

        for value, count in zip(
            sums,
            counts
        ):

            distribution_results.append({
                "province": province,
                "texture_sum_pct": float(value),
                "pixel_count": int(count)
            })

    print(
        f"{province} | "
        f"zero={zero_pixels} | "
        f"coverage={coverage:.2%} | "
        f"texture={mean_texture:.3f}% | "
        f"bad={texture_bad_count}"
    )

soil = pd.DataFrame(
    soil_results
).sort_values("province")

quality = pd.DataFrame(
    quality_results
)

distribution = pd.DataFrame(
    distribution_results
)

save_csv(
    quality,
    REPORT_DIR / "pixel_quality_audit.csv"
)

save_csv(
    distribution,
    REPORT_DIR / "texture_distribution.csv"
)

save_csv(
    quality[quality["review_required"]],
    REPORT_DIR / "pixel_review_required.csv"
)


# ============================================================
# 6. COMPARE BEFORE AND AFTER
# ============================================================

print("\n[5/6] Comparing before and after...")

before = previous_soil.copy()

before["texture_sum_pct"] = (
    before["soil_clay_pct"]
    + before["soil_sand_pct"]
    + before["soil_silt_pct"]
)

comparison = before.merge(
    soil,
    on="province",
    how="outer",
    suffixes=("_before", "_after"),
    validate="one_to_one"
)

comparison["texture_difference_before"] = (
    comparison["texture_sum_pct_before"]
    - 100
).abs()

comparison["texture_difference_after"] = (
    comparison["texture_sum_pct_after"]
    - 100
).abs()

save_csv(
    comparison,
    REPORT_DIR / "soil_before_after.csv"
)

print(
    comparison[
        [
            "province",
            "texture_sum_pct_before",
            "texture_sum_pct_after"
        ]
    ].round(3).to_string(index=False)
)

feature_names = [
    config["feature"]
    for config in LAYERS.values()
]

candidate_dataset = soil[
    ["province"] + feature_names
].copy()

save_csv(
    candidate_dataset,
    OUT_DIR / "soil_static_features_candidate.csv"
)


# ============================================================
# 7. FINAL QUALITY VALIDATION
# ============================================================

print("\n[6/6] FINAL RESULTS")
print("=" * 70)

review_rows = int(
    quality["review_required"].sum()
)

missing_cells = int(
    candidate_dataset[
        feature_names
    ].isna().sum().sum()
)

duplicate_provinces = int(
    candidate_dataset[
        "province"
    ].duplicated().sum()
)

total_zero_excluded = int(
    quality[
        "all_six_zero_excluded"
    ].sum()
)

total_closure_bad = int(
    quality[
        "texture_closure_bad_pixels"
    ].sum()
)

province_match = (
    set(candidate_dataset["province"])
    == set(previous_soil["province"])
)

complete = (
    len(candidate_dataset) == 11
    and province_match
    and missing_cells == 0
    and duplicate_provinces == 0
    and review_rows == 0
    and total_closure_bad == 0
)

approved_path = None

if complete:

    approved_path = (
        OUT_DIR / "soil_static_features.csv"
    )

    save_csv(
        candidate_dataset,
        approved_path
    )

if (
    total_zero_excluded > 0
    and total_closure_bad == 0
):

    diagnosis = (
        "All-six-zero non-soil cells were detected. "
        "Excluding them with a common mask "
        "resolved texture closure violations."
    )

else:

    diagnosis = (
        "Further review required before confirming "
        "the source of texture closure errors."
    )

summary = {
    "source": "ISRIC SoilGrids",
    "depth": "5-15cm",
    "rasters_verified": len(arrays),
    "rasters_grid_aligned": True,
    "provinces": len(candidate_dataset),
    "soil_variables": len(feature_names),
    "missing_feature_cells": missing_cells,
    "duplicate_provinces": duplicate_provinces,
    "all_six_zero_excluded": total_zero_excluded,
    "remaining_texture_bad_pixels":
        total_closure_bad,
    "quality_review_rows": review_rows,
    "minimum_common_coverage": float(
        quality[
            "common_coverage_fraction"
        ].min()
    ),
    "texture_tolerance_pct":
        TEXTURE_TOLERANCE,
    "texture_renormalized": False,
    "common_mask_used": True,
    "complete": bool(complete),
    "diagnosis": diagnosis,
    "approved_soil_dataset": (
        str(approved_path)
        if approved_path is not None
        else None
    ),
    "candidate_soil_dataset": str(
        OUT_DIR
        / "soil_static_features_candidate.csv"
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

print("\nUPDATED SOIL FEATURES:")

print(
    soil.round(3).to_string(index=False)
)

if complete:

    print(
        "\nSTATUS: SOIL PIXEL QUALITY VALIDATION PASS"
    )

else:

    print(
        "\nSTATUS: SOIL QUALITY REVIEW STILL REQUIRED"
    )

print("=" * 70)

