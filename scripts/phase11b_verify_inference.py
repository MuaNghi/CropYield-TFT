import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from app.inference import (
    CropYieldInference,
    FINAL_REPORT,
    QUANTILES
)

def require(condition, message):

    if not condition:
        raise RuntimeError(message)

TOLERANCE = 1e-5

print("=" * 70)
print("PHASE 11B - LIVE TFT INFERENCE VERIFICATION")
print("=" * 70)

# ======================================================
# 1. LOAD ORIGINAL MODELS
# ======================================================

print("\n[1/5] Loading inference engine...")

engine = CropYieldInference()

# ======================================================
# 2. REPRODUCE ALL 110 SAVED HOLDOUT PREDICTIONS
# ======================================================

print("\n[2/5] Reproducing saved predictions...")

live = engine.predict_all()

references = []

for filename in [
    "validation_dl_predictions.csv",
    "test_dl_predictions.csv"
]:

    frame = pd.read_csv(
        FINAL_REPORT / filename,
        usecols=[
            "sample_id",
            "model",
            "p10",
            "p50",
            "p90"
        ]
    )

    frame = frame.loc[
        frame["model"].eq("TFT_Full")
    ].drop(columns="model")

    references.append(frame)

reference = pd.concat(
    references,
    ignore_index=True
)

require(
    len(reference) == 110
    and reference["sample_id"].is_unique,
    "Invalid saved TFT reference predictions"
)

joined = live.merge(
    reference,
    on="sample_id",
    how="inner",
    suffixes=("_live", "_saved"),
    validate="one_to_one"
)

require(
    len(joined) == 110,
    "Prediction cohort mismatch"
)

max_difference = 0.0

for quantile in QUANTILES:

    difference = (
        joined[f"{quantile}_live"]
        - joined[f"{quantile}_saved"]
    ).abs()

    joined[
        f"{quantile}_absolute_difference"
    ] = difference

    quantile_max = float(
        difference.max()
    )

    max_difference = max(
        max_difference,
        quantile_max
    )

    print(
        quantile,
        "| max difference:",
        f"{quantile_max:.12e}"
    )

require(
    max_difference <= TOLERANCE,
    "Live batch prediction differs from saved output"
)

print("110 frozen predictions reproduced: PASS")

# ======================================================
# 3. CHECK INDIVIDUAL REQUESTS
# ======================================================

print("\n[3/5] Checking individual prediction requests...")

examples = []

for year in [2020, 2022, 2024]:

    row = live.loc[
        live["year"].eq(year)
    ].iloc[0]

    result = engine.predict(
        row["province"],
        row["season"],
        year
    )

    for quantile in QUANTILES:

        require(
            abs(
                result[quantile]
                - float(row[quantile])
            ) <= TOLERANCE,
            "Single-sample prediction inconsistency"
        )

    examples.append(result)

    print(
        result["province"],
        result["season"],
        year,
        "| P50:",
        f"{result['p50']:.6f}",
        "| PASS"
    )

# ======================================================
# 4. VERIFY NO DEPENDENCY ON TARGET PLACEHOLDERS
# ======================================================

print("\n[4/5] Checking target independence...")

sample = examples[-1]

perturbed = engine.predict(
    sample["province"],
    sample["season"],
    sample["year"],
    placeholder=engine.placeholder + 10.0
)

placeholder_difference = max(
    abs(
        sample[quantile]
        - perturbed[quantile]
    )
    for quantile in QUANTILES
)

require(
    placeholder_difference <= TOLERANCE,
    "Unexpected model dependency on target placeholder"
)

print(
    "Target perturbation difference:",
    placeholder_difference
)

print("Target independence: PASS")

# ======================================================
# 5. EXPORT INFERENCE AUDIT
# ======================================================

print("\n[5/5] Exporting inference verification report...")

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

output = (
    ROOT
    / "reports/phase11b"
    / timestamp
)

output.mkdir(
    parents=True,
    exist_ok=False
)

joined.to_csv(
    output / "prediction_reproduction.csv",
    index=False,
    encoding="utf-8-sig"
)

with (
    output / "sample_live_predictions.json"
).open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        examples,
        file,
        indent=2,
        ensure_ascii=False
    )

summary = {
    "phase": "11B_LIVE_INFERENCE",
    "model": "TFT_Full",
    "checkpoints_loaded": 3,
    "ensemble_seeds": [42, 43, 44],
    "validation_predictions_reproduced": 44,
    "test_predictions_reproduced": 66,
    "total_reproduced_predictions": 110,
    "single_requests_verified": len(examples),
    "maximum_reproduction_difference": max_difference,
    "target_placeholder_difference": placeholder_difference,
    "prediction_tolerance": TOLERANCE,
    "actual_yield_used_as_inference_input": False,
    "training_labels_used_only_for_architecture_reconstruction": True,
    "raw_quantiles_preserved": True,
    "new_model_training": False,
    "test_based_model_selection": False,
    "evaluation_mode": "retrospective_replay",
    "supported_years": engine.options()["years"],
    "complete": True,
    "report_path": str(output)
}

with (
    output / "summary.json"
).open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=2,
        ensure_ascii=False
    )

print("\nFINAL INFERENCE SUMMARY:")

print(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    )
)

print("\nLIVE PREDICTION EXAMPLE:")

print(
    json.dumps(
        examples[-1],
        indent=2,
        ensure_ascii=False
    )
)

print("\nSTATUS: LIVE INFERENCE VERIFICATION PASS")
print("=" * 70)
