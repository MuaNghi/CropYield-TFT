from pathlib import Path
from datetime import datetime
import hashlib
import json
import traceback

ROOT = Path.cwd()
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
OUT = ROOT / "reports" / "phase15e" / STAMP
OUT.mkdir(parents=True, exist_ok=False)
REPORT = ROOT / "reports" / "REPORT_TO_CHATGPT.txt"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def save_json(name, data):
    (OUT / name).write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

def main():
    print("PHASE 15E - FREEZE V2 EXPERIMENT")

    audit = ROOT / "reports/phase15d/20261223_115200_908915"
    summary = json.loads(
        (audit / "summary.json").read_text(encoding="utf-8-sig")
    )

    assert summary["complete"] is True
    assert summary["models"] == 20
    assert summary["validation_samples"] == 94
    assert summary["test_metrics_computed"] is False

    phases = [
        "phase14a", "phase14b", "phase14c",
        "phase15b", "phase15c"
    ]

    inventory = []

    for phase in phases:
        folder = ROOT / "models" / "v2" / phase
        assert folder.is_dir(), str(folder)

        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file()
        )

        assert files, f"No artifacts: {phase}"

        print("Inventory:", phase, len(files))

        for p in files:
            inventory.append({
                "phase": phase,
                "file": p.relative_to(ROOT).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256(p)
            })

    data = ROOT / "data/integrated_v2/20261223_090518_398605"
    assert data.is_dir()

    dataset_inventory = []

    for p in sorted(data.rglob("*")):
        if p.is_file():
            dataset_inventory.append({
                "file": p.relative_to(ROOT).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256(p)
            })

    protocol = {
        "version": "V2",
        "primary_model": "TFT_Full",
        "primary_model_phase": "phase14c",
        "selection_reason": (
            "Research objective and validation evidence"
        ),
        "expected_model_configurations": 20,
        "seeds": [42, 43, 44],
        "train_tabular_samples": 786,
        "train_matched_samples": 641,
        "validation_matched_samples": 94,
        "expected_test_tabular_samples": 144,
        "expected_test_matched_samples": 142,
        "test_years": [2022, 2023, 2024],
        "primary_metric": "MAE",
        "secondary_metrics": [
            "RMSE", "R2", "MAPE", "WAPE", "bias"
        ],
        "quantiles": [0.1, 0.5, 0.9],
        "retain_extreme_targets": True,
        "target_history_allowed": False,
        "test_based_model_selection_allowed": False,
        "test_based_tuning_allowed": False,
        "matched_comparison_required": True,
        "regional_comparison_required": True,
        "retrospective_evaluation": True,
        "historical_publication_vintage_verified": False,
        "area_unit_metadata_verified": False,
        "combined_season_protocol_approved": False,
        "soil_exception_approved": False,
        "v1_test_previously_evaluated": True,
        "test_metrics_computed": False
    }

    save_json("frozen_protocol_v2.json", protocol)
    save_json("model_file_inventory.json", inventory)
    save_json("dataset_file_inventory.json", dataset_inventory)

    result = {
        "phase": "15E_V2_FREEZE",
        "primary_model": "TFT_Full",
        "expected_configurations": 20,
        "model_files_inventoried": len(inventory),
        "dataset_files_inventoried": len(dataset_inventory),
        "training_performed": False,
        "test_metrics_computed": False,
        "artifact_inventory_complete": True,
        "checkpoint_registry_verified": False,
        "final_test_execution_ready": False,
        "complete": True,
        "report_path": str(OUT)
    }

    save_json("summary.json", result)

    text = json.dumps(result, indent=2)
    text += "\n\nSTATUS: V2 FREEZE INVENTORY COMPLETE\n"

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        text, encoding="utf-8"
    )
    REPORT.write_text(text, encoding="utf-8")
    print(text)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        error = traceback.format_exc()
        REPORT.write_text(error, encoding="utf-8")
        print(error)
        raise
