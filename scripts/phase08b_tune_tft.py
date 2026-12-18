import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

import phase08a_train_tft as base

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import TorchNormalizer

import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = base.ROOT

PHASE08A_ID = "20261218_082237_729154"

REPORT08A = (
    ROOT / "reports" / "phase08a" / PHASE08A_ID
)

TARGET = base.TARGET

# Require at least 2% improvement on inner validation
# before replacing the original architecture.
MIN_IMPROVEMENT_PCT = 2.0

BASE_CONFIG = dict(base.TFT_CONFIG)

CANDIDATES = {
    "TFT_Base": {
        "hidden_size": 8,
        "hidden_continuous_size": 4,
        "dropout": 0.2,
        "weight_decay": 0.001
    },
    "TFT_Regularized": {
        "hidden_size": 8,
        "hidden_continuous_size": 4,
        "dropout": 0.3,
        "weight_decay": 0.005
    },
    "TFT_Compact": {
        "hidden_size": 4,
        "hidden_continuous_size": 2,
        "dropout": 0.2,
        "weight_decay": 0.001
    }
}


def configure_model(name):

    config = dict(CANDIDATES[name])

    weight_decay = config.pop(
        "weight_decay"
    )

    base.TFT_CONFIG.clear()

    base.TFT_CONFIG.update(
        BASE_CONFIG
    )

    base.TFT_CONFIG.update(
        config
    )

    base.WEIGHT_DECAY = weight_decay

    return dict(base.TFT_CONFIG)


# ============================================================
# BUILD DATASETS
# ============================================================

def build_datasets(
    train_panel,
    val_panel,
    train_manifest,
    val_manifest,
    data_config,
    first_validation_year
):

    eligible = train_panel.loc[
        train_panel["sample_id"].isin(
            train_manifest["sample_id"]
        )
    ].copy()

    assert len(eligible) == len(
        train_manifest
    )

    target_std = float(
        eligible[TARGET].std(ddof=0)
    )

    assert target_std > 0

    normalizer = TorchNormalizer(
        method="standard"
    ).fit(
        eligible[TARGET]
    )

    training = TimeSeriesDataSet(
        train_panel,
        time_idx="time_idx",
        target=TARGET,
        group_ids=[
            "province",
            "season"
        ],
        min_encoder_length=3,
        max_encoder_length=3,
        min_prediction_length=1,
        max_prediction_length=1,
        static_categoricals=list(
            data_config["static_categoricals"]
        ),
        static_reals=list(
            data_config["static_reals"]
        ),
        time_varying_known_reals=list(
            data_config["time_varying_known_reals"]
        ),
        time_varying_unknown_reals=[],
        target_normalizer=normalizer,
        add_relative_time_idx=False,
        add_target_scales=False,
        add_encoder_length=False,
        allow_missing_timesteps=False,
        randomize_length=False
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        val_panel,
        min_prediction_idx=(
            first_validation_year - 2010
        ),
        predict=False,
        stop_randomization=True
    )

    base.verify_windows(
        training,
        train_manifest,
        "Training cohort"
    )

    base.verify_windows(
        validation,
        val_manifest,
        "Validation cohort"
    )

    assert TARGET not in training.reals

    return (
        training,
        validation,
        target_std
    )


# ============================================================
# TRAIN AN ENSEMBLE
# ============================================================

def train_ensemble(
    name,
    training,
    validation,
    val_panel,
    val_manifest,
    target_std,
    model_dir,
    report_dir
):

    configure_model(name)

    model_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    parameter_path = (
        model_dir / "tft_dataset_parameters.joblib"
    )

    joblib.dump(
        training.get_parameters(),
        parameter_path
    )

    predictions = []
    metrics = []
    training_history = []

    for seed in base.SEEDS:

        result, result_metrics, history = (
            base.train_seed(
                seed,
                training,
                validation,
                val_panel,
                val_manifest,
                target_std,
                model_dir
            )
        )

        predictions.append(result)

        metrics.append({
            "configuration": name,
            **result_metrics
        })

        training_history.extend([
            {
                "configuration": name,
                **row
            }
            for row in history
        ])

        result.to_csv(
            report_dir / f"predictions_seed_{seed}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        pd.DataFrame(metrics).to_csv(
            report_dir / "seed_metrics.csv",
            index=False,
            encoding="utf-8-sig"
        )

        pd.DataFrame(training_history).to_csv(
            report_dir / "training_history.csv",
            index=False,
            encoding="utf-8-sig"
        )

    ensemble = predictions[0][
        [
            "sample_id",
            "province",
            "season",
            "year",
            TARGET
        ]
    ].copy()

    stacked = []

    for prediction in predictions:

        assert np.array_equal(
            ensemble["sample_id"],
            prediction["sample_id"]
        )

        assert np.allclose(
            ensemble[TARGET],
            prediction[TARGET]
        )

        stacked.append(
            prediction[
                ["p10", "p50", "p90"]
            ].to_numpy(dtype=np.float64)
        )

    averaged = np.mean(
        np.stack(stacked),
        axis=0
    )

    ensemble[
        ["p10", "p50", "p90"]
    ] = averaged

    ensemble["error"] = (
        ensemble["p50"] - ensemble[TARGET]
    )

    ensemble["absolute_error"] = (
        ensemble["error"].abs()
    )

    ensemble_metrics = base.calculate_metrics(
        ensemble[TARGET],
        averaged
    )

    individual = pd.DataFrame(metrics)

    ensemble_metrics.update({
        "configuration": name,
        "training_targets": len(training),
        "validation_targets": len(validation),
        "seed_mae_mean": float(
            individual["mae"].mean()
        ),
        "seed_mae_std": float(
            individual["mae"].std(ddof=1)
        ),
        "parameters": int(
            individual["parameters"].iloc[0]
        ),
        "model_config": dict(
            base.TFT_CONFIG
        ),
        "weight_decay": base.WEIGHT_DECAY
    })

    ensemble.to_csv(
        report_dir / "ensemble_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    base.write_json(
        report_dir / "ensemble_metrics.json",
        ensemble_metrics
    )

    registry = {
        "architecture": "TemporalFusionTransformer",
        "configuration": name,
        "model_config": dict(
            base.TFT_CONFIG
        ),
        "weight_decay": base.WEIGHT_DECAY,
        "ensemble_method": "equal_weight_mean",
        "models": metrics,
        "dataset_parameters": str(parameter_path),
        "dataset_parameters_sha256": (
            base.sha256(parameter_path)
        ),
        "quantiles": base.QUANTILES,
        "raw_quantiles_preserved": True
    }

    base.write_json(
        report_dir / "model_registry.json",
        registry
    )

    return (
        ensemble,
        ensemble_metrics,
        registry
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 08B - TFT HYPERPARAMETER STUDY")
    print("INNER CHRONOLOGICAL VALIDATION")
    print("TEST DATA REMAINS UNTOUCHED")
    print("=" * 70)

    print("\n[1/6] Verifying Phase 08A artifacts...")

    original_summary = base.read_json(
        REPORT08A / "summary.json"
    )

    original_protocol = base.read_json(
        REPORT08A / "experiment_protocol.json"
    )

    original_registry = base.read_json(
        REPORT08A / "model_registry.json"
    )

    output_manifest = base.read_json(
        REPORT08A / "output_manifest.json"
    )

    assert original_summary["complete"]
    assert original_summary["test_samples_loaded"] == 0

    assert original_summary[
        "checkpoint_reproduction_pass"
    ]

    for name in [
        "summary.json",
        "experiment_protocol.json",
        "model_registry.json",
        "validation_predictions.csv",
        "validation_comparison.csv"
    ]:

        base.verify_source(
            output_manifest,
            REPORT08A / name
        )

    for model in original_registry["models"]:

        path = Path(
            model["checkpoint"]
        )

        actual = base.sha256(path)

        assert actual == model[
            "checkpoint_sha256"
        ]

        print(
            f"{path.name}: SHA256 PASS"
        )

    original_parameters = Path(
        original_registry["dataset_parameters"]
    )

    assert base.sha256(
        original_parameters
    ) == original_registry[
        "dataset_parameters_sha256"
    ]

    source_checksums = base.read_json(
        base.REPORT07A / "output_manifest.json"
    )

    for name in [
        "seasonal_panel_train.csv",
        "seasonal_panel_validation_context.csv",
        "train_window_manifest.csv",
        "validation_window_manifest.csv",
        "tft_data_config.json"
    ]:

        base.verify_source(
            source_checksums,
            base.SOURCE / name
        )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_dir = (
        ROOT / "reports" / "phase08b" / run_id
    )

    models_dir = (
        ROOT / "models" / "phase08b" / run_id
    )

    figures = report_dir / "figures"

    figures.mkdir(
        parents=True,
        exist_ok=False
    )

    models_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    plan = {
        "candidates": CANDIDATES,
        "seeds": base.SEEDS,
        "inner_train_years": "2010-2017",
        "inner_supervised_target_years": "2013-2017",
        "inner_validation_years": "2018-2019",
        "main_validation_years": "2020-2021",
        "selection_metric": "inner_ensemble_mae",
        "minimum_relative_improvement_pct": (
            MIN_IMPROVEMENT_PCT
        ),
        "candidate_final_training_policy": (
            "Retrain only selected non-base configuration"
        ),
        "base_selection_policy": (
            "Reuse verified Phase 08A checkpoints"
        ),
        "test_evaluated": False
    }

    base.write_json(
        report_dir / "tuning_protocol.json",
        plan
    )

    print("\n[2/6] Preparing inner chronological split...")

    data_config = base.read_json(
        base.SOURCE / "tft_data_config.json"
    )

    full_train_panel = pd.read_csv(
        base.SOURCE / "seasonal_panel_train.csv",
        encoding="utf-8-sig"
    )

    full_train_manifest = pd.read_csv(
        base.SOURCE / "train_window_manifest.csv",
        encoding="utf-8-sig"
    )

    assert len(full_train_panel) == 220

    assert len(full_train_manifest) == 154

    assert full_train_panel["year"].max() == 2019

    inner_train_panel = (
        full_train_panel.loc[
            full_train_panel["year"] <= 2017
        ].copy()
    )

    inner_val_panel = (
        full_train_panel.copy()
    )

    inner_train_manifest = (
        full_train_manifest.loc[
            full_train_manifest["target_year"] <= 2017
        ].reset_index(drop=True)
    )

    inner_val_manifest = (
        full_train_manifest.loc[
            full_train_manifest["target_year"] >= 2018
        ].reset_index(drop=True)
    )

    assert len(inner_train_panel) == 176

    assert len(inner_train_manifest) == 110

    assert len(inner_val_manifest) == 44

    assert (
        set(inner_train_manifest["sample_id"])
        .isdisjoint(
            inner_val_manifest["sample_id"]
        )
    )

    print(
        f"Inner training panel: {len(inner_train_panel)}"
    )

    print(
        f"Inner training targets: {len(inner_train_manifest)}"
    )

    print(
        f"Inner validation targets: {len(inner_val_manifest)}"
    )

    inner_train_manifest.to_csv(
        report_dir / "inner_train_manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    inner_val_manifest.to_csv(
        report_dir / "inner_validation_manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    training, validation, target_std = (
        build_datasets(
            inner_train_panel,
            inner_val_panel,
            inner_train_manifest,
            inner_val_manifest,
            data_config,
            first_validation_year=2018
        )
    )

    print("\n[3/6] Evaluating three TFT configurations...")

    inner_results = []

    for name in CANDIDATES:

        print("\n" + "=" * 60)
        print(f"CONFIGURATION: {name}")
        print(CANDIDATES[name])
        print("=" * 60)

        prediction, metrics, registry = (
            train_ensemble(
                name,
                training,
                validation,
                inner_val_panel,
                inner_val_manifest,
                target_std,
                models_dir / "inner" / name,
                report_dir / "inner" / name
            )
        )

        inner_results.append(metrics)

        pd.DataFrame(inner_results).to_csv(
            report_dir / "inner_comparison.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"{name} | "
            f"MAE={metrics['mae']:.4f} | "
            f"R2={metrics['r2']:.4f}",
            flush=True
        )

    table = pd.DataFrame(
        inner_results
    ).sort_values(
        "mae"
    ).reset_index(drop=True)

    table.to_csv(
        report_dir / "inner_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n[4/6] Selecting configuration...")

    display = [
        "configuration",
        "parameters",
        "mae",
        "rmse",
        "r2",
        "seed_mae_std"
    ]

    print(
        table[display]
        .round(4)
        .to_string(index=False)
    )

    base_mae = float(
        table.loc[
            table["configuration"] == "TFT_Base",
            "mae"
        ].iloc[0]
    )

    best_name = str(
        table.iloc[0]["configuration"]
    )

    best_mae = float(
        table.iloc[0]["mae"]
    )

    improvement = (
        (base_mae - best_mae)
        / base_mae * 100.0
    )

    if (
        best_name != "TFT_Base"
        and improvement >= MIN_IMPROVEMENT_PCT
    ):

        selected = best_name

        reason = (
            "Alternative exceeded predeclared "
            "inner-validation improvement threshold."
        )

    else:

        selected = "TFT_Base"

        reason = (
            "Retain original TFT because no alternative "
            "met the improvement threshold."
        )

    decision = {
        "best_inner_configuration": best_name,
        "base_inner_mae": base_mae,
        "best_inner_mae": best_mae,
        "best_inner_improvement_pct": improvement,
        "selected_configuration": selected,
        "selection_reason": reason,
        "minimum_improvement_pct": MIN_IMPROVEMENT_PCT,
        "selection_used_main_validation": False,
        "selection_used_test": False
    }

    base.write_json(
        report_dir / "configuration_decision.json",
        decision
    )

    print(
        json.dumps(
            decision,
            indent=2
        )
    )

    print("\n[5/6] Preparing final selected TFT...")

    main_val_manifest = pd.read_csv(
        base.SOURCE / "validation_window_manifest.csv",
        encoding="utf-8-sig"
    )

    if selected == "TFT_Base":

        print(
            "Reusing Phase 08A TFT checkpoints."
        )

        final_predictions = pd.read_csv(
            REPORT08A / "validation_predictions.csv",
            encoding="utf-8-sig"
        )

        final_metrics = dict(
            original_summary["tft_ensemble"]
        )

        final_registry = dict(
            original_registry
        )

        final_registry.update({
            "configuration": selected,
            "model_config": original_protocol[
                "model_config"
            ],
            "weight_decay": original_protocol[
                "weight_decay"
            ],
            "source_phase": "08A"
        })

        final_retraining_runs = 0

    else:

        main_val_panel = pd.read_csv(
            base.SOURCE /
            "seasonal_panel_validation_context.csv",
            encoding="utf-8-sig"
        )

        final_training, final_validation, final_std = (
            build_datasets(
                full_train_panel,
                main_val_panel,
                full_train_manifest,
                main_val_manifest,
                data_config,
                first_validation_year=2020
            )
        )

        final_predictions, final_metrics, final_registry = (
            train_ensemble(
                selected,
                final_training,
                final_validation,
                main_val_panel,
                main_val_manifest,
                final_std,
                models_dir / "selected",
                report_dir / "selected"
            )
        )

        final_registry[
            "source_phase"
        ] = "08B"

        final_retraining_runs = 3

    assert len(final_predictions) == 44

    assert set(
        final_predictions["sample_id"]
    ) == set(
        main_val_manifest["sample_id"]
    )

    final_predictions.to_csv(
        report_dir / "final_validation_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    final_registry.update({
        "selected_configuration": selected,
        "selected_on": "inner_validation_2018_2019",
        "quantiles": base.QUANTILES,
        "encoder_length": 3,
        "prediction_length": 1,
        "target": TARGET,
        "target_as_input": False,
        "test_evaluated": False
    })

    base.write_json(
        report_dir / "final_model_registry.json",
        final_registry
    )

    comparison = pd.read_csv(
        REPORT08A / "validation_comparison.csv",
        encoding="utf-8-sig"
    )

    if selected != "TFT_Base":

        selected_row = {
            "model": "TFT_Selected",
            "training_targets": 154,
            "history_used": True
        }

        for metric in [
            "mae",
            "rmse",
            "r2",
            "mape_pct",
            "coverage_p10_p90_pct",
            "mean_interval_width",
            "quantile_crossings",
            "pinball_loss",
            "bias"
        ]:

            selected_row[metric] = (
                final_metrics.get(metric)
            )

        comparison = pd.concat(
            [
                comparison,
                pd.DataFrame([selected_row])
            ],
            ignore_index=True
        )

    comparison = comparison.sort_values(
        "mae"
    ).reset_index(drop=True)

    comparison.to_csv(
        report_dir / "final_validation_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nFINAL VALIDATION COMPARISON:")

    print(
        comparison[
            [
                "model",
                "training_targets",
                "mae",
                "rmse",
                "r2",
                "mape_pct"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n[6/6] Generating research figures...")

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    chart = table.sort_values(
        "mae",
        ascending=False
    )

    colors = [
        "#25845E"
        if name == selected
        else "#7290B4"
        for name in chart["configuration"]
    ]

    bars = ax.barh(
        chart["configuration"],
        chart["mae"],
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    ax.set_xlabel(
        "Inner validation MAE (ton/ha)"
    )

    ax.set_title(
        "TFT Hyperparameter Study: 2018-2019"
    )

    ax.set_xlim(
        0,
        chart["mae"].max() * 1.25
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures / "01_inner_configuration_comparison.png",
        dpi=180
    )

    plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.bar(
        table["configuration"],
        table["parameters"],
        color="#7290B4"
    )

    ax.set_ylabel(
        "Trainable parameters per model"
    )

    ax.set_title(
        "TFT Model Complexity"
    )

    fig.tight_layout()

    fig.savefig(
        figures / "02_model_complexity.png",
        dpi=180
    )

    plt.close(fig)

    plot_data = comparison.sort_values(
        "mae",
        ascending=False
    )

    final_label = (
        "TFT_ensemble"
        if selected == "TFT_Base"
        else "TFT_Selected"
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.barh(
        plot_data["model"],
        plot_data["mae"],
        color=[
            "#25845E"
            if name == final_label
            else "#7290B4"
            for name in plot_data["model"]
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    ax.set_xlabel(
        "Validation MAE (ton/ha)"
    )

    ax.set_title(
        "Final Validation Model Comparison"
    )

    ax.set_xlim(
        0,
        plot_data["mae"].max() * 1.2
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures / "03_final_validation_comparison.png",
        dpi=180
    )

    plt.close(fig)

    original_mae = float(
        original_summary["tft_ensemble"]["mae"]
    )

    final_mae = float(
        final_metrics["mae"]
    )

    summary = {
        "phase": "08B_TFT_TUNING",
        "tested_configurations": len(CANDIDATES),
        "inner_training_runs": 9,
        "final_retraining_runs": final_retraining_runs,
        "inner_training_targets": 110,
        "inner_validation_targets": 44,
        "main_training_targets": 154,
        "main_validation_targets": 44,
        "test_samples_loaded": 0,
        "test_evaluated": False,
        "configuration_decision": decision,
        "selected_configuration": selected,
        "original_tft_mae": original_mae,
        "selected_tft_mae": final_mae,
        "selected_tft_rmse": final_metrics["rmse"],
        "selected_tft_r2": final_metrics["r2"],
        "selected_tft_mape_pct": final_metrics["mape_pct"],
        "selected_tft_coverage_pct": (
            final_metrics["coverage_p10_p90_pct"]
        ),
        "selected_tft_quantile_crossings": (
            final_metrics["quantile_crossings"]
        ),
        "main_validation_improvement_pct": (
            (original_mae - final_mae)
            / original_mae * 100.0
        ),
        "best_main_validation_model": str(
            comparison.iloc[0]["model"]
        ),
        "selected_model_not_replaced_based_on_main_validation": True,
        "phase08a_artifacts_preserved": True,
        "dataset_modified": False,
        "final_model_registry": str(
            report_dir / "final_model_registry.json"
        ),
        "models_path": str(models_dir),
        "report_path": str(report_dir),
        "complete": True
    }

    base.write_json(
        report_dir / "summary.json",
        summary
    )

    manifest = []

    for folder in [
        report_dir,
        models_dir
    ]:

        for path in sorted(
            folder.rglob("*")
        ):

            if path.is_file():

                manifest.append({
                    "path": str(path),
                    "sha256": base.sha256(path),
                    "bytes": path.stat().st_size
                })

    base.write_json(
        report_dir / "output_manifest.json",
        manifest
    )

    print("\n" + "=" * 70)
    print("FINAL TFT TUNING SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nSTATUS: PHASE 08B COMPLETE")
    print("TEST DATA REMAINS UNTOUCHED")
    print("=" * 70)


if __name__ == "__main__":

    main()

