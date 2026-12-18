import ast
import json
import hashlib
import importlib.util

from pathlib import Path

ROOT = Path.cwd()

FINAL_REPORT = (
    ROOT
    / "reports/phase10b/20261218_085835_066"
)

TFT_REPORT = (
    ROOT
    / "reports/phase08a/20261218_082237_729154"
)

DATA_DIR = (
    ROOT
    / "data/deep_learning/20261218_081452_149796"
)

def require(condition, message):

    if not condition:
        raise RuntimeError(message)

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()

def show_functions(path, names):

    print("\n" + "=" * 70)
    print("SOURCE:", path.name)
    print("=" * 70)

    source = path.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    found = set()

    for node in ast.walk(tree):

        if (
            isinstance(node, ast.FunctionDef)
            and node.name in names
        ):

            found.add(node.name)

            print("\nFUNCTION:", node.name)

            print(
                ast.get_source_segment(
                    source,
                    node
                )
            )

    for name in names - found:

        print("NOT FOUND:", name)

print("=" * 70)
print("PHASE 11A - LIVE INFERENCE INTEGRATION PREFLIGHT")
print("=" * 70)

# ======================================================
# 1. VERIFY FINAL RESEARCH COMPLETION
# ======================================================

print("\n[1/7] Checking final research report...")

summary = read_json(
    FINAL_REPORT / "summary.json"
)

require(
    summary.get("complete") is True,
    "Final research evaluation incomplete"
)

require(
    summary.get("all_frozen_artifacts_preserved") is True,
    "Frozen model integrity not confirmed"
)

require(
    summary.get("primary_research_model") == "TFT_Full",
    "Unexpected primary model"
)

print("Research evaluation: PASS")
print("Primary model:", summary["primary_research_model"])
print(
    "Test MAE:",
    summary["primary_tft_test_metrics"]["mae"]
)

# ======================================================
# 2. VERIFY THE ORIGINAL TFT CHECKPOINTS
# ======================================================

print("\n[2/7] Checking TFT model registry...")

registry = read_json(
    TFT_REPORT / "model_registry.json"
)

print(
    json.dumps(
        registry,
        indent=2,
        ensure_ascii=False
    )
)

models = registry["models"]

require(
    len(models) == 3,
    "Expected three TFT ensemble checkpoints"
)

for entry in models:

    checkpoint = Path(entry["checkpoint"])

    if not checkpoint.is_absolute():

        checkpoint = ROOT / checkpoint

    require(
        checkpoint.exists(),
        f"Checkpoint missing: {checkpoint}"
    )

    require(
        sha256(checkpoint)
        == entry["checkpoint_sha256"],
        "Checkpoint checksum mismatch"
    )

    print(
        "SEED:",
        entry["seed"],
        "| SHA256: PASS"
    )

parameter_path = Path(
    registry["dataset_parameters"]
)

if not parameter_path.is_absolute():

    parameter_path = ROOT / parameter_path

require(
    parameter_path.exists(),
    "Dataset parameters missing"
)

require(
    sha256(parameter_path)
    == registry["dataset_parameters_sha256"],
    "Dataset parameter checksum mismatch"
)

print("Dataset parameters: SHA256 PASS")

# ======================================================
# 3. INSPECT MODEL CONFIGURATION
# ======================================================

print("\n[3/7] Model training configuration...")

protocol = read_json(
    TFT_REPORT / "experiment_protocol.json"
)

print(
    json.dumps(
        protocol,
        indent=2,
        ensure_ascii=False
    )
)

print("\nTFT DATA CONFIGURATION:")

config = read_json(
    DATA_DIR / "tft_data_config.json"
)

print(
    json.dumps(
        config,
        indent=2,
        ensure_ascii=False
    )
)

# ======================================================
# 4. CHECK DATASET PARAMETERS
# ======================================================

print("\n[4/7] Checking saved preprocessing parameters...")

import joblib

parameters = joblib.load(
    parameter_path
)

print(
    "Parameter keys:",
    sorted(parameters.keys())
)

for key in [
    "time_idx",
    "target",
    "group_ids",
    "min_encoder_length",
    "max_encoder_length",
    "min_prediction_length",
    "max_prediction_length",
    "static_categoricals",
    "static_reals",
    "time_varying_known_reals",
    "time_varying_unknown_reals",
    "min_prediction_idx"
]:

    print(
        key,
        ":",
        parameters.get(key)
    )

# ======================================================
# 5. INSPECT THE VERIFIED INFERENCE FUNCTIONS
# ======================================================

print("\n[5/7] Inspecting inference implementation...")

show_functions(
    ROOT / "scripts/phase10b_final_test.py",
    {
        "prepare_dl_context",
        "evaluate_tft"
    }
)

show_functions(
    ROOT / "scripts/phase08a_train_tft.py",
    {
        "make_model",
        "predict_dataset",
        "verify_windows"
    }
)

# ======================================================
# 6. CHECK EXISTING WEB AND ML LIBRARIES
# ======================================================

print("\n[6/7] Checking installed libraries...")

for name in [
    "torch",
    "pytorch_forecasting",
    "lightning",
    "pandas",
    "numpy",
    "joblib",
    "fastapi",
    "uvicorn",
    "streamlit",
    "plotly",
    "matplotlib"
]:

    available = (
        importlib.util.find_spec(name)
        is not None
    )

    print(
        f"{name:25s}",
        "INSTALLED" if available else "NOT INSTALLED"
    )

# ======================================================
# 7. PREPARE APPLICATION DIRECTORIES
# ======================================================

print("\n[7/7] Preparing application folders...")

for relative in [
    "app",
    "app/static",
    "app/templates",
    "reports/phase11a"
]:

    path = ROOT / relative

    path.mkdir(
        parents=True,
        exist_ok=True
    )

    print("READY:", path)

print("\n" + "=" * 70)
print("MODEL CHECKPOINTS VERIFIED: 3")
print("PREPROCESSING PARAMETERS VERIFIED: YES")
print("MODEL RETRAINING: NO")
print("DATASET MODIFIED: NO")
print("PHASE 11A PREFLIGHT: COMPLETE")
print("=" * 70)
