import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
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
    ROOT / "reports" / "phase03c3" / RUN_ID
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Review thresholds
MAX_PARTIAL_INVALID_FRACTION = 0.01
MIN_VALID_COVERAGE = 0.50
TEXTURE_TOLERANCE = 1.0

LAYERS = {
    "phh2o": ("soil_ph", 10, 0.01, 14),
    "soc": ("soil_soc_g_kg", 10, 0, 1000),
    "nitrogen": ("soil_nitrogen_g_kg", 100, 0, 1000),
    "clay": ("soil_clay_pct", 10, 0, 100),
    "sand": ("soil_sand_pct", 10, 0, 100),
    "silt": ("soil_silt_pct", 10, 0, 100)
}


def load_json(path):

    with open(path, encoding="utf-8") as file:

        return json.load(file)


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

    files = sorted(
        (ROOT / "reports" / phase).glob(
            "*/summary.json"
        ),
        reverse=True
    )

    if not files:

        raise RuntimeError(
            f"Missing phase summary: {phase}"
        )

    return load_json(files[0])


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
print("PHASE 03C3 - FINAL SOIL QUALITY APPROVAL")
print("=" * 70)


# ============================================================
# 2. LOAD PREVIOUS REPORTS
# ============================================================

print("\n[1/5] Loading soil audit results...")

phase03c = latest_summary(
    "phase03c"
)

phase03c2 = latest_summary(
    "phase03c2"
)

if phase03c2[
    "remaining_texture_bad_pixels"
] != 0:

    raise RuntimeError(
        "Unresolved texture closure errors."
    )

if phase03c2[
    "missing_feature_cells"
] != 0:

    raise RuntimeError(
        "Missing candidate soil features."
    )

candidate_path = Path(
    phase03c2["candidate_soil_dataset"]
)

candidate = pd.read_csv(
    candidate_path,
    encoding="utf-8-sig"
)

previous_audit = pd.read_csv(
    Path(phase03c2["report_path"])
    / "pixel_quality_audit.csv",
    encoding="utf-8-sig"
)

manifest = load_json(
    Path(phase03c["report_path"])
    / "source_manifest.json"
)

boundaries = load_json(
    Path(phase03c["soil_dataset"]).parent
    / "reference_province_boundaries.geojson"
)

print("Candidate provinces:", len(candidate))
print("Previous review rows:",
      phase03c2["quality_review_rows"])


# ============================================================
# 3. VERIFY AND LOAD ORIGINAL RASTERS
# ============================================================

print("\n[2/5] Verifying source rasters...")

raw_arrays = {}
available_masks = {}

reference_shape = None
reference_transform = None
reference_crs = None

for entry in manifest:

    name = entry["property"]

    path = Path(entry["file"])

    if sha256_file(path) != entry[
        "sha256"
    ]:

        raise RuntimeError(
            f"SHA256 mismatch: {name}"
        )

    with rasterio.open(path) as src:

        current_shape = (
            src.height,
            src.width
        )

        if reference_shape is None:

            reference_shape = current_shape
            reference_transform = src.transform
            reference_crs = src.crs

        else:

            if not (
                reference_shape == current_shape
                and reference_transform.almost_equals(
                    src.transform
                )
                and reference_crs == src.crs
            ):

                raise RuntimeError(
                    f"Grid mismatch: {name}"
                )

        values = src.read(
            1,
            masked=True
        )

        raw = values.data.astype(
            np.float64
        )

        raw_arrays[name] = raw

        available_masks[name] = (
            ~np.ma.getmaskarray(values)
            & np.isfinite(raw)
        )

    print(name, "| SHA256: PASS | GRID: PASS")

if set(raw_arrays) != set(LAYERS):

    raise RuntimeError(
        "Incorrect raster layer inventory."
    )


# ============================================================
# 4. IDENTIFY PARTIALLY INVALID PIXELS
# ============================================================

print("\n[3/5] Diagnosing partial invalid pixels...")

common_available = np.logical_and.reduce(
    list(available_masks.values())
)

all_six_zero = (

    common_available

    & np.logical_and.reduce([
        raw_arrays[name] == 0
        for name in LAYERS
    ])
)

converted = {

    name: (
        raw_arrays[name] / config[1]
    )

    for name, config in LAYERS.items()
}

physical_masks = {

    name: (
        np.isfinite(converted[name])
        & (converted[name] >= config[2])
        & (converted[name] <= config[3])
    )

    for name, config in LAYERS.items()
}

all_physical = np.logical_and.reduce(
    list(physical_masks.values())
)

other_physical = np.logical_and.reduce([

    physical_masks[name]

    for name in LAYERS

    if name != "phh2o"
])

texture_sum = (
    converted["clay"]
    + converted["sand"]
    + converted["silt"]
)

texture_valid = (
    np.abs(texture_sum - 100)
    <= TEXTURE_TOLERANCE
)

texture_all_zero = (
    (raw_arrays["clay"] == 0)
    & (raw_arrays["sand"] == 0)
    & (raw_arrays["silt"] == 0)
)

partial_invalid = (
    common_available
    & ~all_six_zero
    & ~all_physical
)

# Classify pH=0 as an excluded, implausible
# soil value only if the other properties pass
# physical checks and texture is valid or all zero.

identified_ph_zero = (
    partial_invalid
    & (raw_arrays["phh2o"] == 0)
    & other_physical
    & (
        texture_valid
        | texture_all_zero
    )
)

unexplained_invalid = (
    partial_invalid
    & ~identified_ph_zero
)

common_valid = (
    common_available
    & ~all_six_zero
    & all_physical
)

closure_bad = (
    common_valid
    & ~texture_valid
)

transformer = Transformer.from_crs(
    "EPSG:4326",
    CRS.from_wkt(
        reference_crs.to_wkt()
    ),
    always_xy=True
)

review_records = []
pixel_examples = []
recomputed_rows = []

for feature in boundaries[
    "features"
]:

    province = feature[
        "properties"
    ]["province"]

    geometry = shape(
        feature["geometry"]
    )

    projected = transform(
        transformer.transform,
        geometry
    )

    inside = geometry_mask(
        [mapping(projected)],
        out_shape=reference_shape,
        transform=reference_transform,
        invert=True,
        all_touched=False
    )

    total = int(
        inside.sum()
    )

    if total == 0:

        raise RuntimeError(
            f"No soil pixels: {province}"
        )

    valid = inside & common_valid

    valid_count = int(
        valid.sum()
    )

    partial_count = int(
        (
            inside
            & partial_invalid
        ).sum()
    )

    ph_zero_count = int(
        (
            inside
            & identified_ph_zero
        ).sum()
    )

    unexplained_count = int(
        (
            inside
            & unexplained_invalid
        ).sum()
    )

    closure_count = int(
        (
            inside
            & closure_bad
        ).sum()
    )

    coverage = (
        valid_count / total
    )

    partial_fraction = (
        partial_count / total
    )

    old = previous_audit.loc[
        previous_audit["province"]
        == province
    ]

    if len(old) != 1:

        raise RuntimeError(
            f"Missing previous audit: "
            f"{province}"
        )

    old_valid_count = int(
        old.iloc[0]["valid_common_pixels"]
    )

    same_mask_count = (
        old_valid_count == valid_count
    )

    requires_review = (

        valid_count == 0

        or unexplained_count != 0

        or closure_count != 0

        or partial_fraction
            > MAX_PARTIAL_INVALID_FRACTION

        or coverage
            < MIN_VALID_COVERAGE

        or not same_mask_count
    )

    review_records.append({
        "province": province,
        "total_pixels": total,
        "valid_pixels": valid_count,
        "partial_invalid_pixels": partial_count,
        "identified_ph_zero": ph_zero_count,
        "unexplained_pixels": unexplained_count,
        "closure_bad_pixels": closure_count,
        "partial_invalid_fraction":
            partial_fraction,
        "coverage_fraction": coverage,
        "previous_valid_count_matches":
            bool(same_mask_count),
        "review_required":
            bool(requires_review)
    })

    print(
        f"{province} | "
        f"partial={partial_count} | "
        f"pH_zero={ph_zero_count} | "
        f"unexplained={unexplained_count} | "
        f"coverage={coverage:.2%}"
    )

    record = {
        "province": province
    }

    for name, config in LAYERS.items():

        data = converted[name][valid]

        record[config[0]] = (
            float(data.mean())
            if len(data) > 0
            else np.nan
        )

    recomputed_rows.append(record)

    positions = np.argwhere(
        inside & partial_invalid
    )

    for pixel_row, pixel_col in positions[:1000]:

        example = {
            "province": province,
            "raster_row": int(pixel_row),
            "raster_col": int(pixel_col),
            "identified_ph_zero": bool(
                identified_ph_zero[
                    pixel_row,
                    pixel_col
                ]
            )
        }

        for name in LAYERS:

            example[name + "_raw"] = float(
                raw_arrays[name][
                    pixel_row,
                    pixel_col
                ]
            )

        example["texture_sum_pct"] = float(
            texture_sum[
                pixel_row,
                pixel_col
            ]
        )

        pixel_examples.append(example)

review = pd.DataFrame(
    review_records
)

recomputed = pd.DataFrame(
    recomputed_rows
)

save_csv(
    review,
    REPORT_DIR / "final_pixel_audit.csv"
)

save_csv(
    pd.DataFrame(pixel_examples),
    REPORT_DIR / "partial_invalid_pixel_examples.csv"
)


# ============================================================
# 5. VERIFY CANDIDATE FEATURES ARE UNCHANGED
# ============================================================

print("\n[4/5] Comparing recomputed soil features...")

feature_names = [
    config[0]
    for config in LAYERS.values()
]

comparison = candidate.merge(
    recomputed,
    on="province",
    how="outer",
    suffixes=(
        "_candidate",
        "_recomputed"
    ),
    indicator=True,
    validate="one_to_one"
)

same_keys = bool(
    comparison["_merge"]
    .eq("both")
    .all()
)

feature_errors = []

for feature_name in feature_names:

    difference = (
        comparison[
            feature_name + "_candidate"
        ]

        - comparison[
            feature_name + "_recomputed"
        ]
    ).abs()

    max_error = float(
        difference.max()
    )

    feature_errors.append({
        "feature": feature_name,
        "max_absolute_difference":
            max_error,
        "match": bool(
            difference.notna().all()
            and difference.le(1e-8).all()
        )
    })

feature_check = pd.DataFrame(
    feature_errors
)

save_csv(
    feature_check,
    REPORT_DIR / "feature_reproducibility.csv"
)

print(
    feature_check.to_string(
        index=False
    )
)

features_match = bool(
    feature_check["match"].all()
)

review_count = int(
    review["review_required"].sum()
)

missing_cells = int(
    recomputed[feature_names]
    .isna().sum().sum()
)

unexplained_count = int(
    review[
        "unexplained_pixels"
    ].sum()
)

closure_count = int(
    review[
        "closure_bad_pixels"
    ].sum()
)

partial_count = int(
    review[
        "partial_invalid_pixels"
    ].sum()
)

identified_count = int(
    review[
        "identified_ph_zero"
    ].sum()
)

complete = (
    len(candidate) == 11
    and len(recomputed) == 11
    and same_keys
    and features_match
    and review_count == 0
    and missing_cells == 0
    and unexplained_count == 0
    and closure_count == 0
)

approved_path = None

if complete:

    approved_path = (
        OUT_DIR / "soil_static_features.csv"
    )

    save_csv(
        candidate[
            ["province"] + feature_names
        ],
        approved_path
    )

save_csv(
    review[
        review["review_required"]
    ],
    REPORT_DIR / "remaining_quality_issues.csv"
)


# ============================================================
# 6. FINAL REPORT
# ============================================================

print("\n[5/5] FINAL RESULTS")
print("=" * 70)

summary = {
    "source": "ISRIC SoilGrids",
    "depth": "5-15cm",
    "provinces": len(recomputed),
    "soil_variables": len(feature_names),
    "rasters_verified": len(raw_arrays),
    "all_six_zero_previously_excluded":
        phase03c2["all_six_zero_excluded"],
    "partial_invalid_pixels":
        partial_count,
    "identified_ph_zero_pixels":
        identified_count,
    "unexplained_pixels":
        unexplained_count,
    "remaining_texture_bad_pixels":
        closure_count,
    "missing_feature_cells":
        missing_cells,
    "quality_review_rows":
        review_count,
    "minimum_common_coverage": float(
        review["coverage_fraction"].min()
    ),
    "maximum_partial_invalid_fraction": float(
        review["partial_invalid_fraction"].max()
    ),
    "review_threshold_partial_invalid_fraction":
        MAX_PARTIAL_INVALID_FRACTION,
    "texture_renormalized": False,
    "candidate_features_reproduced":
        features_match,
    "complete": bool(complete),
    "soil_dataset": (
        str(approved_path)
        if approved_path is not None
        else None
    ),
    "original_candidate": str(
        candidate_path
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

if complete:

    print(
        "\nSTATUS: FINAL SOIL QUALITY APPROVAL PASS"
    )

else:

    print(
        "\nSTATUS: ADDITIONAL SOIL REVIEW REQUIRED"
    )

print("=" * 70)

