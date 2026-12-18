import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime

import phase08a_train_tft as base

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import TorchNormalizer

import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = base.ROOT

PHASE08A = (
    ROOT / "reports" / "phase08a"
    / "20261218_082237_729154"
)

PHASE09A = (
    ROOT / "reports" / "phase09a"
    / "20261218_083954_098136"
)

TARGET = base.TARGET

EXPERIMENTS = [
    "TFT_No_Weather",
    "TFT_No_Soil",
    "TFT_No_Cultivation"
]

# ============================================================
# DATASET CONSTRUCTION
# ============================================================

def build_ablation_dataset(
    train_panel,
    val_panel,
    train_manifest,
    val_manifest,
    categories,
    static_reals,
    known_reals
):

    eligible = train_panel.loc[
        train_panel["sample_id"].isin(
            train_manifest["sample_id"]
        )
    ].copy()

    assert len(eligible) == 154

    target_std = float(
        eligible[TARGET].std(ddof=0)
    )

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
        static_categoricals=categories,
        static_reals=static_reals,
        time_varying_known_reals=known_reals,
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
        min_prediction_idx=10,
        predict=False,
        stop_randomization=True
    )

    base.verify_windows(
        training,
        train_manifest,
        "Training"
    )

    base.verify_windows(
        validation,
        val_manifest,
        "Validation"
    )

    assert TARGET not in training.reals

    expected = set(
        static_reals + known_reals
    )

    assert set(training.reals) == expected

    return (
        training,
        validation,
        target_std
    )


# ============================================================
# TRAIN ONE ABLATION
# ============================================================

def run_experiment(
    name,
    removed,
    train_panel,
    val_panel,
    train_manifest,
    val_manifest,
    categories,
    original_static,
    original_known,
    models_dir,
    reports_dir
):

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {name}")
    print("=" * 65)

    static = [
        feature
        for feature in original_static
        if feature not in removed
    ]

    known = [
        feature
        for feature in original_known
        if feature not in removed
    ]

    print(
        "Removed variables:",
        removed
    )

    print(
        f"Remaining static variables: {len(static)}"
    )

    print(
        f"Remaining dynamic variables: {len(known)}"
    )

    print(
        f"Total input variables: "
        f"{len(categories) + len(static) + len(known)}"
    )

    training, validation, target_std = (
        build_ablation_dataset(
            train_panel,
            val_panel,
            train_manifest,
            val_manifest,
            categories,
            static,
            known
        )
    )

    assert set(removed).isdisjoint(
        training.reals
    )

    model_dir = (
        models_dir / name
    )

    report_dir = (
        reports_dir / name
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    parameters_file = (
        model_dir /
        "tft_dataset_parameters.joblib"
    )

    joblib.dump(
        training.get_parameters(),
        parameters_file
    )

    seed_predictions = []
    seed_metrics = []
    histories = []

    for seed in base.SEEDS:

        prediction, metrics, history = (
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

        prediction["model"] = name
        prediction["seed"] = seed

        seed_predictions.append(
            prediction
        )

        seed_metrics.append({
            "model": name,
            **metrics
        })

        histories.extend([
            {
                "model": name,
                **row
            }
            for row in history
        ])

        prediction.to_csv(
            report_dir /
            f"prediction_seed_{seed}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        pd.DataFrame(seed_metrics).to_csv(
            report_dir / "seed_metrics.csv",
            index=False,
            encoding="utf-8-sig"
        )

        pd.DataFrame(histories).to_csv(
            report_dir / "training_history.csv",
            index=False,
            encoding="utf-8-sig"
        )

    # Equal-weight ensemble across the same three seeds.

    ensemble = seed_predictions[0][
        [
            "sample_id",
            "province",
            "season",
            "year",
            TARGET
        ]
    ].copy()

    arrays = []

    for prediction in seed_predictions:

        assert np.array_equal(
            ensemble["sample_id"],
            prediction["sample_id"]
        )

        assert np.allclose(
            ensemble[TARGET],
            prediction[TARGET]
        )

        arrays.append(
            prediction[
                ["p10", "p50", "p90"]
            ].to_numpy(dtype=np.float64)
        )

    averaged = np.mean(
        np.stack(arrays),
        axis=0
    )

    ensemble[
        ["p10", "p50", "p90"]
    ] = averaged

    ensemble["model"] = name

    ensemble["error"] = (
        ensemble["p50"] - ensemble[TARGET]
    )

    ensemble["absolute_error"] = (
        ensemble["error"].abs()
    )

    metrics = base.calculate_metrics(
        ensemble[TARGET],
        averaged
    )

    seed_table = pd.DataFrame(
        seed_metrics
    )

    metrics.update({
        "model": name,
        "input_features": (
            len(categories)
            + len(static)
            + len(known)
        ),
        "removed_features": len(removed),
        "parameters": int(
            seed_table["parameters"].iloc[0]
        ),
        "training_targets": len(training),
        "validation_targets": len(validation),
        "seed_mae_mean": float(
            seed_table["mae"].mean()
        ),
        "seed_mae_std": float(
            seed_table["mae"].std(ddof=1)
        )
    })

    ensemble.to_csv(
        report_dir / "ensemble_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    registry = {
        "model": name,
        "model_config": dict(
            base.TFT_CONFIG
        ),
        "weight_decay": base.WEIGHT_DECAY,
        "removed_variables": removed,
        "static_categoricals": categories,
        "static_reals": static,
        "time_varying_known_reals": known,
        "time_varying_unknown_reals": [],
        "models": seed_metrics,
        "dataset_parameters": str(
            parameters_file
        ),
        "dataset_parameters_sha256": (
            base.sha256(parameters_file)
        ),
        "test_evaluated": False
    }

    base.write_json(
        report_dir / "model_registry.json",
        registry
    )

    base.write_json(
        report_dir / "ensemble_metrics.json",
        metrics
    )

    print(
        f"\n{name} | "
        f"MAE={metrics['mae']:.4f} | "
        f"RMSE={metrics['rmse']:.4f} | "
        f"R2={metrics['r2']:.4f}"
    )

    return (
        ensemble,
        metrics,
        seed_metrics,
        histories
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 09B - TFT FEATURE ABLATION STUDY")
    print("RETRAINING WITH REMOVED FEATURE GROUPS")
    print("TRAIN AND VALIDATION ONLY")
    print("=" * 70)

    print("\n[1/6] Verifying previous phases...")

    summary_a = base.read_json(
        PHASE08A / "summary.json"
    )

    summary_xai = base.read_json(
        PHASE09A / "summary.json"
    )

    assert summary_a["complete"]
    assert summary_xai["complete"]

    assert summary_a["test_samples_loaded"] == 0
    assert summary_xai["test_samples_loaded"] == 0

    assert summary_xai[
        "prediction_reproduction_pass"
    ]

    manifest_a = base.read_json(
        PHASE08A / "output_manifest.json"
    )

    manifest_xai = base.read_json(
        PHASE09A / "output_manifest.json"
    )

    for filename in [
        "summary.json",
        "experiment_protocol.json",
        "model_registry.json",
        "validation_predictions.csv"
    ]:

        base.verify_source(
            manifest_a,
            PHASE08A / filename
        )

    base.verify_source(
        manifest_xai,
        PHASE09A / "summary.json"
    )

    source_manifest = base.read_json(
        base.REPORT07A / "output_manifest.json"
    )

    for filename in [
        "seasonal_panel_train.csv",
        "seasonal_panel_validation_context.csv",
        "train_window_manifest.csv",
        "validation_window_manifest.csv",
        "tft_data_config.json"
    ]:

        base.verify_source(
            source_manifest,
            base.SOURCE / filename
        )

    original_protocol = base.read_json(
        PHASE08A / "experiment_protocol.json"
    )

    original_registry = base.read_json(
        PHASE08A / "model_registry.json"
    )

    base.TFT_CONFIG.clear()

    base.TFT_CONFIG.update(
        original_protocol["model_config"]
    )

    base.WEIGHT_DECAY = float(
        original_protocol["weight_decay"]
    )

    for entry in original_registry["models"]:

        path = Path(
            entry["checkpoint"]
        )

        assert base.sha256(path) == entry[
            "checkpoint_sha256"
        ]

        print(
            f"Original {path.name}: SHA256 PASS"
        )

    print("\n[2/6] Loading cohorts and feature groups...")

    config = base.read_json(
        base.SOURCE / "tft_data_config.json"
    )

    train_panel = pd.read_csv(
        base.SOURCE /
        "seasonal_panel_train.csv",
        encoding="utf-8-sig"
    )

    val_panel = pd.read_csv(
        base.SOURCE /
        "seasonal_panel_validation_context.csv",
        encoding="utf-8-sig"
    )

    train_manifest = pd.read_csv(
        base.SOURCE /
        "train_window_manifest.csv",
        encoding="utf-8-sig"
    )

    val_manifest = pd.read_csv(
        base.SOURCE /
        "validation_window_manifest.csv",
        encoding="utf-8-sig"
    )

    assert len(train_manifest) == 154
    assert len(val_manifest) == 44

    assert train_panel["year"].max() == 2019
    assert val_panel["year"].max() == 2021

    categories = list(
        config["static_categoricals"]
    )

    original_static = list(
        config["static_reals"]
    )

    original_known = list(
        config["time_varying_known_reals"]
    )

    calendar = [
        "year",
        "weather_days"
    ]

    cultivation = [
        "area_lag2_ha"
    ]

    weather = [
        feature
        for feature in original_known
        if feature not in (
            calendar + cultivation
        )
    ]

    soil = list(
        original_static
    )

    assert len(weather) == 15
    assert len(soil) == 6
    assert len(cultivation) == 1
    assert len(calendar) == 2

    assert set(
        calendar + cultivation + weather
    ) == set(original_known)

    assert set(categories) == {
        "province",
        "season"
    }

    removal = {
        "TFT_No_Weather": weather,
        "TFT_No_Soil": soil,
        "TFT_No_Cultivation": cultivation
    }

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    reports_dir = (
        ROOT / "reports" / "phase09b" / run_id
    )

    models_dir = (
        ROOT / "models" / "phase09b" / run_id
    )

    figures = (
        reports_dir / "figures"
    )

    figures.mkdir(
        parents=True,
        exist_ok=False
    )

    models_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    experiment_protocol = {
        "reference_model": "TFT_Full",
        "reference_phase": "08A",
        "feature_groups": {
            "weather_observations": weather,
            "soil": soil,
            "cultivation": cultivation,
            "calendar": calendar,
            "categorical_context": categories
        },
        "experiments": removal,
        "model_config": dict(
            base.TFT_CONFIG
        ),
        "weight_decay": base.WEIGHT_DECAY,
        "seeds": base.SEEDS,
        "training_targets": 154,
        "validation_targets": 44,
        "test_evaluated": False,
        "model_selection_from_ablation": False
    }

    base.write_json(
        reports_dir / "ablation_protocol.json",
        experiment_protocol
    )

    print("\nFEATURE GROUPS:")

    for group, features in (
        experiment_protocol[
            "feature_groups"
        ].items()
    ):

        print(
            f"{group}: {len(features)} | {features}"
        )

    print("\n[3/6] Loading reference TFT Full...")

    reference = pd.read_csv(
        PHASE08A /
        "validation_predictions.csv",
        encoding="utf-8-sig"
    )

    reference["model"] = "TFT_Full"

    assert len(reference) == 44

    assert set(reference["sample_id"]) == set(
        val_manifest["sample_id"]
    )

    reference["absolute_error"] = (
        reference["p50"] - reference[TARGET]
    ).abs()

    reference_metrics = (
        base.calculate_metrics(
            reference[TARGET],
            reference[
                ["p10", "p50", "p90"]
            ]
        )
    )

    assert abs(
        reference_metrics["mae"]
        -
        summary_a["tft_ensemble"]["mae"]
    ) < 1e-8

    reference_metrics.update({
        "model": "TFT_Full",
        "input_features": 26,
        "removed_features": 0,
        "parameters": summary_a[
            "training_parameters_per_model"
        ],
        "training_targets": 154,
        "validation_targets": 44,
        "seed_mae_mean": summary_a[
            "tft_seed_mae_mean"
        ],
        "seed_mae_std": summary_a[
            "tft_seed_mae_std"
        ]
    })

    results = [
        reference_metrics
    ]

    predictions = [
        reference
    ]

    all_seed_metrics = [
        {
            "model": "TFT_Full",
            **entry
        }
        for entry in original_registry["models"]
    ]

    all_histories = []

    print(
        f"TFT Full reference MAE: "
        f"{reference_metrics['mae']:.6f}"
    )

    print("\n[4/6] Running feature ablation experiments...")

    for name in EXPERIMENTS:

        pred, metrics, seeds, histories = (
            run_experiment(
                name,
                removal[name],
                train_panel,
                val_panel,
                train_manifest,
                val_manifest,
                categories,
                original_static,
                original_known,
                models_dir,
                reports_dir
            )
        )

        predictions.append(pred)
        results.append(metrics)

        all_seed_metrics.extend(seeds)
        all_histories.extend(histories)

        pd.DataFrame(results).to_csv(
            reports_dir /
            "ablation_comparison_progress.csv",
            index=False,
            encoding="utf-8-sig"
        )

        pd.DataFrame(all_seed_metrics).to_csv(
            reports_dir / "seed_metrics.csv",
            index=False,
            encoding="utf-8-sig"
        )

        pd.DataFrame(all_histories).to_csv(
            reports_dir / "training_history.csv",
            index=False,
            encoding="utf-8-sig"
        )

    print("\n[5/6] Measuring feature-group contributions...")

    comparison = pd.DataFrame(results)

    full_mae = float(
        reference_metrics["mae"]
    )

    comparison["delta_mae"] = (
        comparison["mae"] - full_mae
    )

    comparison["relative_mae_change_pct"] = (
        comparison["delta_mae"]
        / full_mae * 100.0
    )

    comparison["interpretation"] = np.where(
        comparison["model"] == "TFT_Full",
        "Reference",
        np.where(
            comparison["delta_mae"] > 0,
            "Error increased after removal",
            np.where(
                comparison["delta_mae"] < 0,
                "Error decreased after removal",
                "No change"
            )
        )
    )

    comparison.to_csv(
        reports_dir / "ablation_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    columns = [
        "model",
        "input_features",
        "parameters",
        "mae",
        "rmse",
        "r2",
        "delta_mae",
        "relative_mae_change_pct"
    ]

    print("\nABLATION COMPARISON:")

    print(
        comparison[columns]
        .round(4)
        .to_string(index=False)
    )

    combined = pd.concat(
        predictions,
        ignore_index=True
    )

    combined.to_csv(
        reports_dir / "ablation_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Paired absolute errors for exactly the same samples.

    ref_errors = reference[
        ["sample_id", "absolute_error"]
    ].rename(
        columns={
            "absolute_error": "full_absolute_error"
        }
    )

    paired = combined.merge(
        ref_errors,
        on="sample_id",
        how="left",
        validate="many_to_one"
    )

    assert not paired[
        "full_absolute_error"
    ].isna().any()

    paired["delta_absolute_error"] = (
        paired["absolute_error"]
        -
        paired["full_absolute_error"]
    )

    paired.to_csv(
        reports_dir / "paired_sample_errors.csv",
        index=False,
        encoding="utf-8-sig"
    )

    grouped = (
        paired.groupby(
            [
                "model",
                "year",
                "season"
            ],
            as_index=False
        )
        .agg(
            samples=("sample_id", "nunique"),
            mae=("absolute_error", "mean"),
            delta_mae=(
                "delta_absolute_error",
                "mean"
            )
        )
    )

    grouped.to_csv(
        reports_dir /
        "ablation_errors_by_year_season.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Check that paired differences reproduce aggregate MAE changes.

    for row in comparison.itertuples():

        average_difference = paired.loc[
            paired["model"] == row.model,
            "delta_absolute_error"
        ].mean()

        assert abs(
            average_difference
            - row.delta_mae
        ) < 1e-8

    print("\n[6/6] Creating ablation research figures...")

    # Figure 1: MAE comparison.

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    bars = ax.barh(
        comparison["model"],
        comparison["mae"],
        color=[
            "#25845E" if name == "TFT_Full"
            else "#7290B4"
            for name in comparison["model"]
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Validation MAE (ton/ha)"
    )

    ax.set_title(
        "TFT Feature Group Ablation"
    )

    ax.set_xlim(
        0,
        comparison["mae"].max() * 1.2
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures / "01_ablation_mae_comparison.png",
        dpi=180
    )

    plt.close(fig)

    # Figure 2: Relative changes in MAE.

    removed_only = comparison.loc[
        comparison["model"] != "TFT_Full"
    ]

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bars = ax.barh(
        removed_only["model"],
        removed_only[
            "relative_mae_change_pct"
        ],
        color=[
            "#C66845" if value > 0
            else "#25845E"
            for value in removed_only[
                "relative_mae_change_pct"
            ]
        ]
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1
    )

    ax.bar_label(
        bars,
        fmt="%+.2f%%",
        padding=4
    )

    ax.margins(x=0.25)

    ax.set_xlabel(
        "Relative MAE change (%)"
    )

    ax.set_title(
        "Prediction Error After Removing Feature Groups"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures / "02_relative_mae_changes.png",
        dpi=180
    )

    plt.close(fig)

    # Figure 3: Validation errors by season and year.

    grouped["period"] = (
        grouped["year"].astype(str)
        + " "
        + grouped["season"].astype(str)
    )

    pivot = grouped.pivot(
        index="period",
        columns="model",
        values="mae"
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    pivot.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel(
        "MAE (ton/ha)"
    )

    ax.set_title(
        "Ablation Errors by Year and Season"
    )

    ax.tick_params(
        axis="x",
        rotation=0
    )

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures /
        "03_ablation_errors_by_year_season.png",
        dpi=180
    )

    plt.close(fig)

    # Final summary.

    feature_group_results = []

    for row in removed_only.itertuples():

        feature_group_results.append({
            "model": row.model,
            "mae": float(row.mae),
            "delta_mae": float(row.delta_mae),
            "relative_mae_change_pct": float(
                row.relative_mae_change_pct
            ),
            "removed_variables": removal[
                row.model
            ]
        })

    summary = {
        "phase": "09B_TFT_ABLATION",
        "full_reference_model": "TFT_Base_Phase08A",
        "ablation_configurations": 3,
        "new_training_runs": 9,
        "seeds_per_configuration": 3,
        "training_targets": 154,
        "validation_targets": 44,
        "test_samples_loaded": 0,
        "test_evaluated": False,
        "full_model_mae": full_mae,
        "ablation_results": feature_group_results,
        "same_supervised_cohort_verified": True,
        "actual_feature_removal": True,
        "models_retrained": True,
        "paired_error_audit_pass": True,
        "original_checkpoints_preserved": True,
        "dataset_modified": False,
        "ablation_used_to_reselect_final_model": False,
        "figures_created": 3,
        "limitations": [
            "Removing inputs also changes parameter count.",
            "Feature groups may contain correlated information.",
            "Province can proxy some soil and cultivation information.",
            "Cultivation is represented only by lagged planting area.",
            "Ablation results are predictive associations, not causal effects.",
            "Validation error changes are descriptive."
        ],
        "complete": True,
        "report_path": str(reports_dir),
        "models_path": str(models_dir),
        "figures_path": str(figures)
    }

    base.write_json(
        reports_dir / "summary.json",
        summary
    )

    manifest = []

    for folder in [
        reports_dir,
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
        reports_dir / "output_manifest.json",
        manifest
    )

    print("\n" + "=" * 70)
    print("FINAL ABLATION STUDY SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nSTATUS: ABLATION STUDY COMPLETE")
    print("TEST DATA REMAINS UNTOUCHED")
    print("=" * 70)


if __name__ == "__main__":

    main()

