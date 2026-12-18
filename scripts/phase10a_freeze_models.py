import ast
import json
import joblib

from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]

import phase08a_train_tft as base

# ============================================================
# PIN APPROVED EXPERIMENTS
# ============================================================

REPORTS = {
    "phase04a": (
        ROOT / "reports" / "phase04a"
        / "20261218_075710_601516"
    ),
    "phase06": (
        ROOT / "reports" / "phase06"
        / "20261218_080327_765220"
    ),
    "phase06b": (
        ROOT / "reports" / "phase06b"
        / "20261218_080748_990565"
    ),
    "phase07a": (
        ROOT / "reports" / "phase07a"
        / "20261218_081452_149796"
    ),
    "phase07b": (
        ROOT / "reports" / "phase07b"
        / "20261218_081937_380145"
    ),
    "phase08a": (
        ROOT / "reports" / "phase08a"
        / "20261218_082237_729154"
    ),
    "phase08b": (
        ROOT / "reports" / "phase08b"
        / "20261218_082750_842860"
    ),
    "phase09a": (
        ROOT / "reports" / "phase09a"
        / "20261218_083954_098136"
    ),
    "phase09b": (
        ROOT / "reports" / "phase09b"
        / "20261218_084246_485153"
    )
}

MODELS = {
    "phase06": (
        ROOT / "models" / "phase06"
        / "20261218_080327_765220"
    ),
    "phase07b": (
        ROOT / "models" / "phase07b"
        / "20261218_081937_380145"
    ),
    "phase08a": (
        ROOT / "models" / "phase08a"
        / "20261218_082237_729154"
    ),
    "phase08b_selected": (
        ROOT / "models" / "phase08b"
        / "20261218_082750_842860"
        / "selected"
    ),
    "phase09b": (
        ROOT / "models" / "phase09b"
        / "20261218_084246_485153"
    )
}

DATASET = (
    ROOT / "data" / "processed"
    / "20261218_075710_601516"
)

EXPECTED_MODELS = [
    "GlobalMean",
    "SeasonMean",
    "ProvinceSeasonMean",
    "LinearRegression_calendar",
    "Ridge_calendar",
    "Ridge_full",
    "Ridge_reduced",
    "RandomForest_full",
    "RandomForest_reduced",
    "XGBoost_full",
    "XGBoost_reduced",
    "ProvinceSeasonMean_matched",
    "Ridge_current_matched",
    "Ridge_history_matched",
    "LSTM_ensemble",
    "GRU_ensemble",
    "TFT_Full",
    "TFT_Regularized",
    "TFT_No_Weather",
    "TFT_No_Soil",
    "TFT_No_Cultivation"
]


def file_record(path, category):

    return {
        "category": category,
        "path": str(path.resolve()),
        "sha256": base.sha256(path),
        "bytes": path.stat().st_size
    }


def print_json_file(path):

    print("\nFILE:", path)

    if path.is_file():

        data = base.read_json(path)

        print(
            json.dumps(
                data,
                indent=2,
                ensure_ascii=False
            )
        )

    else:

        print("NOT FOUND")


# ============================================================
# SOURCE INSPECTION
# ============================================================

def inspect_python(path):

    source = path.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    print("\nSCRIPT:", path.name)

    definitions = []

    for node in ast.walk(tree):

        if isinstance(
            node,
            (ast.FunctionDef, ast.ClassDef)
        ):

            definitions.append((
                node.lineno,
                type(node).__name__,
                node.name
            ))

    for line, kind, name in sorted(definitions):

        print(
            f"{line:5d} | {kind:12s} | {name}"
        )

    if path.name.startswith("phase07b"):

        interesting = {
            "make_arrays",
            "RecurrentQuantileModel",
            "predict_model",
            "predict_quantiles",
            "transform_arrays"
        }

        for node in tree.body:

            if (
                isinstance(
                    node,
                    (ast.FunctionDef, ast.ClassDef)
                )
                and node.name in interesting
            ):

                print(
                    "\nSOURCE:",
                    node.name
                )

                print(
                    ast.get_source_segment(
                        source, node
                    )
                )

    lines = source.splitlines()

    markers = [
        "joblib.load(",
        "joblib.dump(",
        "torch.load(",
        "model_registry.json",
        "recurrent_config.json",
        "recurrent_preprocessors.joblib"
    ]

    selected_lines = set()

    for index, line in enumerate(lines):

        if any(
            marker in line
            for marker in markers
        ):

            selected_lines.update(
                range(
                    max(0, index - 7),
                    min(len(lines), index + 8)
                )
            )

    print("\nSERIALIZATION SOURCE EXCERPTS:")

    for index in sorted(selected_lines):

        print(
            f"{index + 1:5d}: {lines[index]}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 10A - FINAL EXPERIMENT FREEZE")
    print("NO TEST TARGETS LOADED")
    print("=" * 70)

    print("\n[1/6] Checking approved phase reports...")

    summaries = {}

    for phase, folder in REPORTS.items():

        file = folder / "summary.json"

        summary = base.read_json(file)

        if not summary.get("complete"):

            raise RuntimeError(
                f"Incomplete phase: {phase}"
            )

        if int(
            summary.get("test_samples_loaded", 0)
        ) != 0:

            raise RuntimeError(
                f"Unexpected test access: {phase}"
            )

        if summary.get("test_evaluated") is True:

            raise RuntimeError(
                f"Test already evaluated: {phase}"
            )

        summaries[phase] = summary

        print(f"{phase}: PASS")

    assert summaries["phase09b"][
        "paired_error_audit_pass"
    ]

    assert summaries["phase09a"][
        "prediction_reproduction_pass"
    ]

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_dir = (
        ROOT / "reports" / "phase10a" / run_id
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print("\n[2/6] Freezing model artifacts...")

    records = []

    suffixes = {
        ".joblib",
        ".pt",
        ".pth",
        ".ckpt",
        ".json",
        ".pkl",
        ".csv"
    }

    for name, directory in MODELS.items():

        if not directory.is_dir():

            raise RuntimeError(
                f"Missing model directory: {directory}"
            )

        files = sorted(
            path
            for path in directory.rglob("*")
            if (
                path.is_file()
                and path.suffix.lower()
                in suffixes
            )
        )

        if not files:

            raise RuntimeError(
                f"No model artifact found: {name}"
            )

        print(
            f"\nMODEL DIRECTORY: {name}"
        )

        for file in files:

            records.append(
                file_record(file, name)
            )

            print(
                f"  {file.relative_to(directory)} "
                f"| {file.stat().st_size:,} bytes"
            )

    print("\n[3/6] Freezing dataset references...")

    dataset_manifest = base.read_json(
        REPORTS["phase04a"] /
        "output_manifest.json"
    )

    dataset_names = [
        "tabular_train.csv",
        "tabular_validation.csv",
        "feature_schema.json",
        "tabular_test.csv"
    ]

    dataset_references = []

    for filename in dataset_names:

        expected = base.find_hash(
            dataset_manifest,
            filename
        )

        path = DATASET / filename

        if not path.is_file():

            raise RuntimeError(
                f"Missing dataset: {path}"
            )

        dataset_references.append({
            "path": str(path),
            "expected_sha256": expected
        })

        if filename == "tabular_test.csv":

            # Do not read or hash test contents here.
            print(
                f"{filename}: "
                "EXPECTED CHECKSUM RECORDED ONLY"
            )

            continue

        assert base.sha256(path) == expected

        records.append(
            file_record(path, "dataset")
        )

        print(
            f"{filename}: SHA256 PASS"
        )

    tft_manifest = base.read_json(
        REPORTS["phase07a"] /
        "output_manifest.json"
    )

    for filename in [
        "seasonal_panel_train.csv",
        "seasonal_panel_validation_context.csv",
        "train_window_manifest.csv",
        "validation_window_manifest.csv",
        "tft_data_config.json"
    ]:

        path = base.SOURCE / filename

        base.verify_source(
            tft_manifest,
            path
        )

        records.append(
            file_record(
                path,
                "tft_dataset"
            )
        )

    base.write_json(
        report_dir / "dataset_references.json",
        dataset_references
    )

    print("\n[4/6] Freezing registries and source code...")

    for phase, folder in REPORTS.items():

        for filename in [
            "summary.json",
            "model_registry.json",
            "final_model_registry.json",
            "experiment_protocol.json",
            "feature_sets.json",
            "recurrent_config.json",
            "validation_metrics.csv",
            "validation_comparison.csv",
            "final_validation_comparison.csv",
            "output_manifest.json",
            "ablation_protocol.json",
            "ablation_comparison.csv",
            "configuration_decision.json"
        ]:

            path = folder / filename

            if path.is_file():

                records.append(
                    file_record(
                        path,
                        "report_" + phase
                    )
                )

    source_files = sorted(
        path for path in
        (ROOT / "scripts").glob("*.py")
        if path.name.startswith(
            (
                "phase06",
                "phase07",
                "phase08",
                "phase09"
            )
        )
    )

    for file in source_files:

        records.append(
            file_record(
                file,
                "source_code"
            )
        )

    base.write_json(
        report_dir / "frozen_artifacts.json",
        records
    )

    print(
        f"Frozen files: {len(records)}"
    )

    print("\n[5/6] Inspecting saved model contracts...")

    for phase in [
        "phase06",
        "phase07b"
    ]:

        for filename in [
            "model_registry.json",
            "feature_sets.json",
            "experiment_protocol.json",
            "recurrent_config.json"
        ]:

            path = REPORTS[phase] / filename

            if path.is_file():

                print_json_file(path)

    recurrent_files = sorted(
        MODELS["phase07b"].rglob(
            "recurrent_preprocessors.joblib"
        )
    )

    if len(recurrent_files) != 1:

        raise RuntimeError(
            "Cannot uniquely identify recurrent preprocessors."
        )

    preprocessors = joblib.load(
        recurrent_files[0]
    )

    print("\nRECURRENT PREPROCESSOR CONTRACT:")

    print(
        f"File: {recurrent_files[0]}"
    )

    print(
        f"Type: {type(preprocessors).__name__}"
    )

    if isinstance(preprocessors, dict):

        for key, value in preprocessors.items():

            print(
                f"\n{key}: "
                f"{type(value).__name__}"
            )

            if isinstance(
                value,
                (str, int, float, bool, list, tuple)
            ):

                print(value)

            elif hasattr(
                value,
                "n_features_in_"
            ):

                print(
                    "n_features_in_:",
                    value.n_features_in_
                )

                if hasattr(value, "categories_"):

                    print(
                        "categories_:",
                        value.categories_
                    )

    print("\nMODEL CONFIG FILES:")

    for folder in [
        MODELS["phase07b"],
        REPORTS["phase07b"]
    ]:

        for path in sorted(
            folder.rglob("*config*.json")
        ):

            print_json_file(path)

    for file in source_files:

        if file.name.startswith(
            (
                "phase06",
                "phase07b"
            )
        ):

            inspect_python(file)

    print("\n[6/6] Writing final evaluation protocol...")

    protocol = {
        "phase": "10A_FINAL_MODEL_FREEZE",
        "primary_metric": "MAE",
        "secondary_metrics": [
            "RMSE",
            "R2",
            "MAPE",
            "bias"
        ],
        "quantile_metrics": [
            "pinball_loss",
            "coverage_p10_p90_pct",
            "mean_interval_width",
            "quantile_crossings"
        ],
        "expected_models": EXPECTED_MODELS,
        "expected_model_count": len(EXPECTED_MODELS),
        "primary_research_model": "TFT_Full",
        "internally_tuned_model": "TFT_Regularized",
        "ablation_models": [
            "TFT_No_Weather",
            "TFT_No_Soil",
            "TFT_No_Cultivation"
        ],
        "ablation_role": "secondary_analysis",
        "test_period": "2022-2024",
        "expected_test_samples": 66,
        "provinces": 11,
        "seasons": 2,
        "test_samples_loaded": 0,
        "test_file_contents_read": False,
        "model_retraining_allowed": False,
        "hyperparameter_changes_allowed": False,
        "test_based_model_selection_allowed": False,
        "target_history_as_input_allowed": False,
        "forecast_horizon_days": 30,
        "historical_reference_calendar": True,
        "publication_vintage_verified": False,
        "frozen_artifacts": str(
            report_dir / "frozen_artifacts.json"
        ),
        "dataset_references": str(
            report_dir / "dataset_references.json"
        ),
        "frozen_file_count": len(records),
        "complete": True,
        "report_path": str(report_dir)
    }

    base.write_json(
        report_dir / "evaluation_protocol.json",
        protocol
    )

    base.write_json(
        report_dir / "summary.json",
        protocol
    )

    print("\n" + "=" * 70)
    print("FINAL FREEZE SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            protocol,
            indent=2
        )
    )

    print("\nSTATUS: FINAL MODEL FREEZE COMPLETE")
    print("TEST DATA REMAINS UNTOUCHED")
    print("=" * 70)


if __name__ == "__main__":

    main()

