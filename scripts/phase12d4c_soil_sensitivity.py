from pathlib import Path
from datetime import datetime
import hashlib
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parents[1]
RUN = "20261223_085236_159283"

PREV = ROOT / "reports" / "phase12d4b" / RUN
DATA = ROOT / "data" / "external" / "mekong_soil" / RUN

OUT = ROOT / "reports" / "phase12d4c" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
OUT.mkdir(parents=True)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def main():
    print("PHASE 12D4C - SOIL SENSITIVITY AUDIT")

    manifest = json.loads(
        (PREV / "output_manifest.json").read_text(encoding="utf-8-sig")
    )

    for item in manifest:
        require(
            sha256(Path(item["file"])) == item["sha256"],
            "Previous output checksum mismatch"
        )

    sources = json.loads(
        (PREV / "raster_source_manifest.json").read_text(encoding="utf-8-sig")
    )

    require(len(sources) == 6, "Expected six rasters")

    raw = {}
    masks = {}
    grid = None

    for item in sources:
        path = Path(item["file"])

        require(
            sha256(path) == item["sha256"],
            "Raster checksum mismatch"
        )

        with rasterio.open(path) as src:
            current = (src.shape, src.transform, src.crs)

            if grid is None:
                grid = current

            require(grid == current, "Raster alignment mismatch")

            arr = src.read(1, masked=True)
            name = item["property"]

            raw[name] = arr.data.astype(float)
            masks[name] = (
                ~np.ma.getmaskarray(arr)
                & np.isfinite(raw[name])
            )

    shape, transform, crs = grid

    regions = gpd.read_file(
        DATA / "mekong_riceatlas_boundaries.geojson"
    ).to_crs(crs)

    factors = {
        "phh2o": 10,
        "soc": 10,
        "nitrogen": 100,
        "clay": 10,
        "sand": 10,
        "silt": 10
    }

    values = {
        name: raw[name] / factor
        for name, factor in factors.items()
    }

    common = np.logical_and.reduce(list(masks.values()))

    all_zero = common & np.logical_and.reduce(
        [arr == 0 for arr in raw.values()]
    )

    other_ok = (
        (values["soc"] >= 0)
        & (values["soc"] <= 1000)
        & (values["nitrogen"] >= 0)
        & (values["nitrogen"] <= 1000)
    )

    for name in ["clay", "sand", "silt"]:
        other_ok &= (
            (values[name] >= 0)
            & (values[name] <= 100)
        )

    texture = (
        values["clay"]
        + values["sand"]
        + values["silt"]
    )

    base = (
        common
        & ~all_zero
        & other_ok
        & (np.abs(texture - 100) <= 1)
    )

    strict = (
        base
        & (values["phh2o"] >= 0.01)
        & (values["phh2o"] <= 14)
    )

    ph_zero = base & (raw["phh2o"] == 0)

    previous_quality = pd.read_csv(
        PREV / "soil_pixel_quality.csv"
    ).set_index("province")

    rows = []

    for _, region in regions.iterrows():
        province = region["province"]

        inside = geometry_mask(
            [mapping(region.geometry)],
            out_shape=shape,
            transform=transform,
            invert=True,
            all_touched=False
        )

        valid = inside & strict
        extra = inside & ph_zero
        expanded = valid | extra

        n_valid = int(valid.sum())
        n_extra = int(extra.sum())

        require(n_valid > 0, "No valid pixels")

        require(
            n_valid == int(previous_quality.loc[
                province, "valid_common_pixels"
            ]),
            f"Valid pixel replay mismatch: {province}"
        )

        require(
            n_extra == int(previous_quality.loc[
                province, "identified_ph_zero"
            ]),
            f"PH zero replay mismatch: {province}"
        )

        if n_extra == 0:
            continue

        for name in ["soc", "nitrogen", "clay", "sand", "silt"]:
            a = float(values[name][valid].mean())
            b = float(values[name][expanded].mean())
            c = float(values[name][extra].mean())

            change = abs(b - a) / abs(a) * 100 if a else None

            rows.append({
                "province": province,
                "variable": name,
                "strict_pixels": n_valid,
                "extra_ph_zero_pixels": n_extra,
                "strict_mean": a,
                "expanded_mean": b,
                "ph_zero_group_mean": c,
                "absolute_change": abs(b - a),
                "relative_change_pct": change
            })

    result = pd.DataFrame(rows)

    require(len(result) == 20, "Unexpected sensitivity row count")

    result.to_csv(
        OUT / "soil_sensitivity.csv",
        index=False,
        encoding="utf-8-sig"
    )

    can_tho = result[result["province"] == "C\u1ea7n Th\u01a1"]

    require(len(can_tho) == 5, "Can Tho results missing")

    summary = {
        "phase": "12D4C_SOIL_SENSITIVITY",
        "rasters_verified": len(sources),
        "provinces_replayed": len(regions),
        "pixel_counts_reproduced": True,
        "sensitivity_rows": len(result),
        "can_tho_max_relative_change_pct": float(
            can_tho["relative_change_pct"].max()
        ),
        "all_max_relative_change_pct": float(
            result["relative_change_pct"].max()
        ),
        "ph_imputation": False,
        "original_features_modified": False,
        "quality_threshold_changed": False,
        "soil_exception_approved": False,
        "integration_approved": False,
        "training_approved": False,
        "complete": True
    }

    for item in manifest + sources:
        require(
            sha256(Path(item["file"])) == item["sha256"],
            "Protected file changed"
        )

    text = (
        json.dumps(summary, indent=2)
        + "\n\nSENSITIVITY RESULTS\n"
        + result.to_string(index=False)
    )

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        text, encoding="utf-8"
    )

    print(text)
    print("\nSTATUS: SENSITIVITY AUDIT COMPLETE")
    print("SOIL EXCEPTION APPROVAL: PENDING")

try:
    main()
except Exception:
    import traceback
    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        traceback.format_exc(), encoding="utf-8"
    )
    raise
