from pathlib import Path
from datetime import datetime
import hashlib
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = "20261223_085236_159283"

PREV = ROOT / "reports" / "phase12d4b" / RUN
DATA = ROOT / "data" / "external" / "mekong_soil" / RUN

SENS = sorted(
    (ROOT / "reports" / "phase12d4c").iterdir()
)[-1]

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
OUT = ROOT / "reports" / "phase12d4d" / STAMP
DEST = ROOT / "data" / "external" / "mekong_soil_final" / STAMP

OUT.mkdir(parents=True)
DEST.mkdir(parents=True)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def main():
    print("PHASE 12D4D - FINAL SOIL CANDIDATE")

    manifest = read_json(PREV / "output_manifest.json")
    sources = read_json(PREV / "raster_source_manifest.json")

    for item in manifest + sources:
        require(
            sha256(Path(item["file"])) == item["sha256"],
            "Source checksum mismatch"
        )

    previous = read_json(PREV / "summary.json")
    sensitivity = read_json(SENS / "summary.json")

    require(sensitivity["complete"], "Sensitivity incomplete")
    require(sensitivity["pixel_counts_reproduced"], "Replay failed")
    require(previous["unexplained_pixels"] == 0, "Unknown pixel errors")
    require(previous["remaining_texture_bad_pixels"] == 0, "Texture errors")

    soil = pd.read_csv(DATA / "mekong_soil_static_features.csv")
    quality = pd.read_csv(PREV / "soil_pixel_quality.csv")
    changes = pd.read_csv(SENS / "soil_sensitivity.csv")

    features = [
        "soil_ph",
        "soil_soc_g_kg",
        "soil_nitrogen_g_kg",
        "soil_clay_pct",
        "soil_sand_pct",
        "soil_silt_pct"
    ]

    require(len(soil) == 13, "Invalid province count")
    require(soil["province"].is_unique, "Duplicate province")
    require(np.isfinite(soil[features]).all().all(), "Invalid soil values")
    require(len(changes) == 20, "Invalid sensitivity results")

    audit = soil.merge(
        quality,
        on="province",
        validate="one_to_one"
    )

    require(len(audit) == 13, "Quality mapping incomplete")

    require(
        audit["common_coverage_fraction"].ge(0.5).all(),
        "Insufficient coverage"
    )

    require(
        audit["unexplained_pixels"].eq(0).all(),
        "Unknown pixel errors"
    )

    require(
        audit["texture_bad_pixels"].eq(0).all(),
        "Texture closure errors"
    )

    require(
        audit["partial_invalid_pixels"].eq(
            audit["identified_ph_zero"]
        ).all(),
        "Unclassified invalid pixels"
    )

    can_tho = "C\u1ea7n Th\u01a1"

    flagged = audit.loc[
        audit["review_required"], "province"
    ].tolist()

    require(flagged == [can_tho], "Unexpected review provinces")

    ct = changes[changes["province"] == can_tho]

    require(len(ct) == 5, "Can Tho sensitivity incomplete")

    soc = changes[changes["variable"] == "soc"]

    require(
        len(soc) == 4
        and np.isclose(soc["ph_zero_group_mean"], 0).all(),
        "SOC zero group not reproduced"
    )

    audit["soil_quality_status"] = np.where(
        audit["review_required"],
        "conditional_review",
        "pass"
    )

    audit["soil_exception_approved"] = False
    audit["soil_imputed"] = False

    audit["soil_quality_note"] = np.where(
        audit["review_required"],
        "PH and SOC zero pixels excluded; SOC sensitivity 7.326 percent",
        "Strict common mask quality checks passed"
    )

    # Preserve original model feature values.
    output = DEST / "mekong_soil_static_features_candidate.csv"

    soil.to_csv(
        output,
        index=False,
        encoding="utf-8-sig"
    )

    replay = pd.read_csv(output)

    require(
        np.allclose(
            soil[features],
            replay[features],
            rtol=0,
            atol=1e-12
        ),
        "Soil feature values changed"
    )

    audit.to_csv(
        OUT / "soil_quality_register.csv",
        index=False,
        encoding="utf-8-sig"
    )

    changes.to_csv(
        OUT / "soil_sensitivity.csv",
        index=False,
        encoding="utf-8-sig"
    )

    for item in manifest + sources:
        require(
            sha256(Path(item["file"])) == item["sha256"],
            "Protected source changed"
        )

    summary = {
        "phase": "12D4D_SOIL_FINAL_CANDIDATE",
        "provinces": len(soil),
        "soil_variables": len(features),
        "feature_cells": len(soil) * len(features),
        "missing_feature_cells": 0,
        "strict_quality_pass_provinces": 12,
        "conditional_review_provinces": 1,
        "conditional_review_province": can_tho,
        "minimum_common_coverage": float(
            audit["common_coverage_fraction"].min()
        ),
        "can_tho_soc_sensitivity_pct": float(
            ct.loc[
                ct["variable"] == "soc",
                "relative_change_pct"
            ].iloc[0]
        ),
        "common_mask_preserved": True,
        "original_features_preserved": True,
        "quality_threshold_changed": False,
        "soil_imputation": False,
        "soil_exception_approved": False,
        "soil_version_verified": False,
        "historical_publication_vintage_verified": False,
        "candidate_ready": True,
        "integration_approved": False,
        "training_approved": False,
        "v1_model_modified": False,
        "complete": True,
        "soil_dataset": str(output),
        "soil_dataset_sha256": sha256(output),
        "report_path": str(OUT)
    }

    text = json.dumps(summary, ensure_ascii=False, indent=2)

    (OUT / "summary.json").write_text(text, encoding="utf-8")

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        text, encoding="utf-8"
    )

    files = [
        p for folder in [OUT, DEST]
        for p in folder.iterdir()
        if p.is_file()
    ]

    (OUT / "output_manifest.json").write_text(
        json.dumps([
            {
                "file": str(p),
                "bytes": p.stat().st_size,
                "sha256": sha256(p)
            }
            for p in files
        ], indent=2),
        encoding="utf-8"
    )

    print(text)
    print("STATUS: SOIL CANDIDATE READY")
    print("CAN THO: CONDITIONAL REVIEW")
    print("NEXT: PHASE 12D5")

try:
    main()
except Exception:
    import traceback
    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        traceback.format_exc(),
        encoding="utf-8"
    )
    raise
