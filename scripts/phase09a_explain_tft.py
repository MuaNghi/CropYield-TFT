import json
import joblib
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from datetime import datetime

import phase08a_train_tft as base

from pytorch_forecasting import TimeSeriesDataSet

import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = base.ROOT

PHASE08A = (
    ROOT / "reports" / "phase08a"
    / "20261218_082237_729154"
)

PHASE08B = (
    ROOT / "reports" / "phase08b"
    / "20261218_082750_842860"
)

TARGET = base.TARGET

MODEL_NAMES = [
    "TFT_Base",
    "TFT_Regularized"
]

COMPONENTS = [
    "static",
    "encoder",
    "decoder",
    "attention"
]


def verify_checkpoint(entry):

    path = Path(
        entry["checkpoint"]
    )

    actual = base.sha256(path)

    expected = entry[
        "checkpoint_sha256"
    ]

    if actual != expected:

        raise RuntimeError(
            f"Checkpoint checksum mismatch: {path}"
        )

    print(
        f"{path.name}: SHA256 PASS"
    )

    return path


def check_weights(values, name):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if values.ndim != 2:

        raise RuntimeError(
            f"Invalid weight dimensions: {name}"
        )

    if not np.isfinite(values).all():

        raise RuntimeError(
            f"Non-finite weights: {name}"
        )

    if (values < -1e-6).any():

        raise RuntimeError(
            f"Negative weights: {name}"
        )

    if not np.allclose(
        values.sum(axis=1),
        1.0,
        atol=1e-5,
        rtol=0
    ):

        raise RuntimeError(
            f"Weight normalization failed: {name}"
        )

    return values


# ============================================================
# MODEL INTERPRETATION
# ============================================================

def explain_model(
    name,
    registry,
    model_config,
    train_panel,
    val_panel,
    train_manifest,
    val_manifest,
    reference_path
):

    print("\n" + "=" * 65)
    print(f"EXPLAINING: {name}")
    print("=" * 65)

    parameters_path = Path(
        registry["dataset_parameters"]
    )

    if base.sha256(
        parameters_path
    ) != registry[
        "dataset_parameters_sha256"
    ]:

        raise RuntimeError(
            "Dataset parameter checksum mismatch."
        )

    parameters = joblib.load(
        parameters_path
    )

    training = TimeSeriesDataSet.from_parameters(
        parameters,
        train_panel,
        predict=False,
        stop_randomization=True
    )

    validation = TimeSeriesDataSet.from_parameters(
        parameters,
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

    loader = validation.to_dataloader(
        train=False,
        batch_size=16,
        num_workers=0,
        drop_last=False
    )

    base.TFT_CONFIG.clear()

    base.TFT_CONFIG.update(
        model_config
    )

    lookup = {
        (
            str(row.province),
            str(row.season),
            int(row.year)
        ): str(row.sample_id)
        for row in val_panel.itertuples()
    }

    expected_ids = set(
        val_manifest["sample_id"].astype(str)
    )

    reference = pd.read_csv(
        reference_path,
        encoding="utf-8-sig"
    )

    reference["sample_id"] = (
        reference["sample_id"].astype(str)
    )

    prediction_list = []
    all_weights = []
    audit = []

    entries = sorted(
        registry["models"],
        key=lambda item: int(item["seed"])
    )

    assert [
        int(item["seed"])
        for item in entries
    ] == [42, 43, 44]

    for entry in entries:

        seed = int(entry["seed"])

        print(
            f"\nProcessing seed {seed}..."
        )

        checkpoint = verify_checkpoint(
            entry
        )

        model = base.make_model(
            training
        )

        model.load_state_dict(
            torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=True
            )
        )

        model.eval()

        assert TARGET not in (
            model.hparams.x_reals
        )

        seed_predictions = base.predict_dataset(
            model,
            validation,
            loader,
            val_panel,
            val_manifest
        )

        seed_predictions["sample_id"] = (
            seed_predictions[
                "sample_id"
            ].astype(str)
        )

        seed_predictions["seed"] = seed

        prediction_list.append(
            seed_predictions
        )

        reproduced_metrics = (
            base.calculate_metrics(
                seed_predictions[TARGET],
                seed_predictions[
                    ["p10", "p50", "p90"]
                ]
            )
        )

        if abs(
            reproduced_metrics["mae"]
            - float(entry["mae"])
        ) > 1e-6:

            raise RuntimeError(
                "Seed MAE reproduction failed."
            )

        seen_ids = []

        with torch.no_grad():

            for x, y in loader:

                out = model(x)

                interpretation = (
                    model.interpret_output(
                        out,
                        reduction="none",
                        attention_prediction_horizon=0
                    )
                )

                names = {
                    "static": list(
                        model.static_variables
                    ),
                    "encoder": list(
                        model.encoder_variables
                    ),
                    "decoder": list(
                        model.decoder_variables
                    ),
                    "attention": [
                        "year_t_minus_3",
                        "year_t_minus_2",
                        "year_t_minus_1"
                    ]
                }

                matrices = {
                    "static": (
                        interpretation[
                            "static_variables"
                        ].cpu().numpy()
                    ),
                    "encoder": (
                        interpretation[
                            "encoder_variables"
                        ].cpu().numpy()
                    ),
                    "decoder": (
                        interpretation[
                            "decoder_variables"
                        ].cpu().numpy()
                    ),
                    "attention": (
                        interpretation[
                            "attention"
                        ].cpu().numpy()
                    )
                }

                keys = validation.x_to_index(x)

                for component in COMPONENTS:

                    matrices[component] = (
                        check_weights(
                            matrices[component],
                            component
                        )
                    )

                    assert (
                        matrices[component].shape[0]
                        == len(keys)
                    )

                    assert (
                        matrices[component].shape[1]
                        == len(names[component])
                    )

                for row_idx, row in enumerate(
                    keys.itertuples(index=False)
                ):

                    province = str(
                        row.province
                    )

                    season = str(
                        row.season
                    )

                    year = int(
                        row.time_idx
                    ) + 2010

                    sample_id = lookup[
                        (
                            province,
                            season,
                            year
                        )
                    ]

                    if sample_id not in expected_ids:

                        raise RuntimeError(
                            "Unexpected sample in XAI."
                        )

                    seen_ids.append(
                        sample_id
                    )

                    for component in COMPONENTS:

                        for feature, weight in zip(
                            names[component],
                            matrices[component][row_idx]
                        ):

                            all_weights.append({
                                "model": name,
                                "seed": seed,
                                "sample_id": sample_id,
                                "province": province,
                                "season": season,
                                "year": year,
                                "component": component,
                                "feature": feature,
                                "weight": float(weight)
                            })

        assert len(seen_ids) == 44

        assert set(seen_ids) == expected_ids

        audit.append({
            "model": name,
            "seed": seed,
            "samples_explained": len(seen_ids),
            "checkpoint_sha256_pass": True,
            "prediction_reproduction_pass": True,
            "weight_normalization_pass": True,
            "mae": reproduced_metrics["mae"]
        })

        print(
            "Interpretation: PASS | "
            f"Samples={len(seen_ids)}"
        )

    # Reproduce the ensemble from its original checkpoints.

    combined = pd.concat(
        prediction_list,
        ignore_index=True
    )

    ensemble = combined.groupby(
        "sample_id",
        as_index=False
    )[
        ["p10", "p50", "p90"]
    ].mean()

    comparison = ensemble.merge(
        reference[
            ["sample_id", "p10", "p50", "p90"]
        ],
        on="sample_id",
        suffixes=(
            "_reproduced",
            "_original"
        ),
        validate="one_to_one"
    )

    if len(comparison) != 44:

        raise RuntimeError(
            "Ensemble alignment failed."
        )

    max_difference = max(
        float(
            np.abs(
                comparison[
                    f"{q}_reproduced"
                ]
                -
                comparison[
                    f"{q}_original"
                ]
            ).max()
        )
        for q in ["p10", "p50", "p90"]
    )

    if max_difference > 1e-5:

        raise RuntimeError(
            "Ensemble reproduction failed."
        )

    print(
        f"Ensemble max difference: {max_difference:.9f}"
    )

    return (
        pd.DataFrame(all_weights),
        audit,
        max_difference
    )


# ============================================================
# VISUALIZATION
# ============================================================

def plot_variable_weights(
    global_weights,
    component,
    filename
):

    current = global_weights.loc[
        global_weights["component"]
        == component
    ]

    pivot = current.pivot(
        index="feature",
        columns="model",
        values="mean_weight_pct"
    )

    pivot = pivot[
        MODEL_NAMES
    ].copy()

    pivot["average"] = (
        pivot.mean(axis=1)
    )

    pivot = pivot.sort_values(
        "average"
    ).drop(
        columns="average"
    )

    fig, ax = plt.subplots(
        figsize=(
            11,
            max(5, len(pivot) * 0.46)
        )
    )

    pivot.plot(
        kind="barh",
        ax=ax,
        color=[
            "#7290B4",
            "#25845E"
        ],
        width=0.8
    )

    ax.set_xlabel(
        "Mean selection weight (%)"
    )

    ax.set_ylabel("Feature")

    ax.set_title(
        f"TFT {component.title()} Variable Selection"
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.legend(
        title="Model"
    )

    fig.tight_layout()

    fig.savefig(
        filename,
        dpi=180
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 09A - TFT EXPLAINABLE AI")
    print("FROZEN MODELS - VALIDATION ONLY")
    print("NO RETRAINING - NO TEST DATA")
    print("=" * 70)

    print("\n[1/6] Verifying previous reports...")

    summary_a = base.read_json(
        PHASE08A / "summary.json"
    )

    summary_b = base.read_json(
        PHASE08B / "summary.json"
    )

    assert summary_a["complete"]
    assert summary_b["complete"]

    assert summary_a["test_samples_loaded"] == 0
    assert summary_b["test_samples_loaded"] == 0

    assert (
        summary_b["selected_configuration"]
        == "TFT_Regularized"
    )

    manifest_a = base.read_json(
        PHASE08A / "output_manifest.json"
    )

    manifest_b = base.read_json(
        PHASE08B / "output_manifest.json"
    )

    for filename in [
        "model_registry.json",
        "experiment_protocol.json",
        "validation_predictions.csv"
    ]:

        base.verify_source(
            manifest_a,
            PHASE08A / filename
        )

    for filename in [
        "final_model_registry.json",
        "final_validation_predictions.csv"
    ]:

        base.verify_source(
            manifest_b,
            PHASE08B / filename
        )

    registry_a = base.read_json(
        PHASE08A / "model_registry.json"
    )

    registry_b = base.read_json(
        PHASE08B / "final_model_registry.json"
    )

    protocol_a = base.read_json(
        PHASE08A / "experiment_protocol.json"
    )

    source_manifest = base.read_json(
        base.REPORT07A / "output_manifest.json"
    )

    for filename in [
        "seasonal_panel_train.csv",
        "seasonal_panel_validation_context.csv",
        "train_window_manifest.csv",
        "validation_window_manifest.csv"
    ]:

        base.verify_source(
            source_manifest,
            base.SOURCE / filename
        )

    print("\n[2/6] Loading approved cohorts...")

    train_panel = pd.read_csv(
        base.SOURCE / "seasonal_panel_train.csv",
        encoding="utf-8-sig"
    )

    val_panel = pd.read_csv(
        base.SOURCE /
        "seasonal_panel_validation_context.csv",
        encoding="utf-8-sig"
    )

    train_manifest = pd.read_csv(
        base.SOURCE / "train_window_manifest.csv",
        encoding="utf-8-sig"
    )

    val_manifest = pd.read_csv(
        base.SOURCE / "validation_window_manifest.csv",
        encoding="utf-8-sig"
    )

    assert len(train_manifest) == 154
    assert len(val_manifest) == 44

    assert train_panel["year"].max() == 2019
    assert val_panel["year"].max() == 2021

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_dir = (
        ROOT / "reports" / "phase09a" / run_id
    )

    figures = report_dir / "figures"

    figures.mkdir(
        parents=True,
        exist_ok=False
    )

    print("\n[3/6] Extracting model explanations...")

    explanations_a, audit_a, difference_a = (
        explain_model(
            "TFT_Base",
            registry_a,
            protocol_a["model_config"],
            train_panel,
            val_panel,
            train_manifest,
            val_manifest,
            PHASE08A / "validation_predictions.csv"
        )
    )

    explanations_b, audit_b, difference_b = (
        explain_model(
            "TFT_Regularized",
            registry_b,
            registry_b["model_config"],
            train_panel,
            val_panel,
            train_manifest,
            val_manifest,
            PHASE08B /
            "final_validation_predictions.csv"
        )
    )

    weights = pd.concat(
        [
            explanations_a,
            explanations_b
        ],
        ignore_index=True
    )

    weights.to_csv(
        report_dir / "local_weights_all_seeds.csv",
        index=False,
        encoding="utf-8-sig"
    )

    audit_frame = pd.DataFrame(
        audit_a + audit_b
    )

    audit_frame.to_csv(
        report_dir / "checkpoint_audit.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n[4/6] Aggregating explanatory weights...")

    local = (
        weights.groupby(
            [
                "model",
                "sample_id",
                "province",
                "season",
                "year",
                "component",
                "feature"
            ],
            as_index=False
        )
        .agg(
            mean_weight=("weight", "mean"),
            seed_weight_std=("weight", "std"),
            seed_count=("seed", "nunique")
        )
    )

    assert local["seed_count"].eq(3).all()

    local.to_csv(
        report_dir / "local_weights_ensemble.csv",
        index=False,
        encoding="utf-8-sig"
    )

    global_weights = (
        local.groupby(
            [
                "model",
                "component",
                "feature"
            ],
            as_index=False
        )
        .agg(
            mean_weight=("mean_weight", "mean"),
            sample_weight_std=("mean_weight", "std"),
            samples=("sample_id", "nunique")
        )
    )

    assert global_weights["samples"].eq(44).all()

    global_weights["mean_weight_pct"] = (
        global_weights["mean_weight"] * 100.0
    )

    sums = global_weights.groupby(
        ["model", "component"]
    )["mean_weight"].sum()

    assert np.allclose(
        sums,
        1.0,
        atol=1e-5
    )

    global_weights = (
        global_weights.sort_values(
            [
                "model",
                "component",
                "mean_weight"
            ],
            ascending=[
                True,
                True,
                False
            ]
        )
    )

    global_weights.to_csv(
        report_dir / "global_variable_weights.csv",
        index=False,
        encoding="utf-8-sig"
    )

    by_season = (
        local.groupby(
            [
                "model",
                "season",
                "component",
                "feature"
            ],
            as_index=False
        )
        .agg(
            mean_weight=("mean_weight", "mean"),
            samples=("sample_id", "nunique")
        )
    )

    by_season["mean_weight_pct"] = (
        by_season["mean_weight"] * 100.0
    )

    by_season.to_csv(
        report_dir / "weights_by_season.csv",
        index=False,
        encoding="utf-8-sig"
    )

    seed_global = (
        weights.groupby(
            [
                "model",
                "seed",
                "component",
                "feature"
            ],
            as_index=False
        )["weight"].mean()
    )

    seed_stability = (
        seed_global.groupby(
            [
                "model",
                "component",
                "feature"
            ],
            as_index=False
        )
        .agg(
            mean_weight=("weight", "mean"),
            seed_std=("weight", "std")
        )
    )

    seed_stability.to_csv(
        report_dir / "explanation_seed_stability.csv",
        index=False,
        encoding="utf-8-sig"
    )

    top = (
        global_weights.groupby(
            ["model", "component"],
            sort=False
        ).head(5)
    )

    top.to_csv(
        report_dir / "top_variable_weights.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nTOP EXPLANATORY WEIGHTS:")

    print(
        top[
            [
                "model",
                "component",
                "feature",
                "mean_weight_pct"
            ]
        ].round(3).to_string(index=False)
    )

    print("\n[5/6] Creating research figures...")

    for number, component in enumerate(
        [
            "static",
            "encoder",
            "decoder"
        ],
        start=1
    ):

        plot_variable_weights(
            global_weights,
            component,
            figures /
            f"0{number}_{component}_variable_selection.png"
        )

    attention = global_weights.loc[
        global_weights["component"]
        == "attention"
    ].copy()

    attention.to_csv(
        report_dir / "temporal_attention.csv",
        index=False,
        encoding="utf-8-sig"
    )

    attention_pivot = attention.pivot(
        index="feature",
        columns="model",
        values="mean_weight_pct"
    ).loc[
        [
            "year_t_minus_3",
            "year_t_minus_2",
            "year_t_minus_1"
        ],
        MODEL_NAMES
    ]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    attention_pivot.plot(
        kind="bar",
        ax=ax,
        color=[
            "#7290B4",
            "#25845E"
        ]
    )

    ax.set_xticklabels(
        [
            "Year t-3",
            "Year t-2",
            "Year t-1"
        ],
        rotation=0
    )

    ax.set_ylabel(
        "Mean attention weight (%)"
    )

    ax.set_title(
        "TFT Attention Across Historical Seasons"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(
        figures / "04_temporal_attention.png",
        dpi=180
    )

    plt.close(fig)

    # Decoder variable weights by season.

    decoder_season = by_season.loc[
        by_season["component"]
        == "decoder"
    ]

    heat = decoder_season.pivot(
        index="feature",
        columns=["model", "season"],
        values="mean_weight_pct"
    )

    heat = heat.loc[
        heat.mean(axis=1)
        .sort_values(ascending=False)
        .index
    ]

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    image = ax.imshow(
        heat.to_numpy(),
        aspect="auto",
        cmap="YlGn"
    )

    ax.set_yticks(
        np.arange(len(heat))
    )

    ax.set_yticklabels(
        heat.index
    )

    ax.set_xticks(
        np.arange(len(heat.columns))
    )

    ax.set_xticklabels(
        [
            f"{model}\n{season}"
            for model, season in heat.columns
        ],
        rotation=20,
        ha="right"
    )

    ax.set_title(
        "Decoder Selection Weights by Season"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Weight (%)"
    )

    fig.tight_layout()

    fig.savefig(
        figures /
        "05_decoder_weights_by_season.png",
        dpi=180
    )

    plt.close(fig)

    print("\nTEMPORAL ATTENTION:")

    print(
        attention_pivot.round(3)
        .to_string()
    )

    print("\n[6/6] Exporting XAI report...")

    summary = {
        "phase": "09A_TFT_XAI",
        "models_explained": MODEL_NAMES,
        "checkpoints_verified": 6,
        "validation_samples_per_model": 44,
        "test_samples_loaded": 0,
        "scope": "validation_2020_2021",
        "model_retraining": False,
        "dataset_modified": False,
        "weights_normalization_pass": True,
        "prediction_reproduction_pass": True,
        "base_ensemble_max_difference": difference_a,
        "regularized_ensemble_max_difference": difference_b,
        "raw_weight_records": len(weights),
        "ensemble_weight_records": len(local),
        "explanation_components": COMPONENTS,
        "figures_created": 5,
        "limitations": [
            "Selection weights are model-specific.",
            "Weights are not causal effect estimates.",
            "Attention describes three historical annual seasons.",
            "Attention is not definitive feature importance.",
            "Correlated variables can share or exchange weights.",
            "Aggregation can hide differences between samples.",
            "Ablation experiments are required for complementary evidence."
        ],
        "complete": True,
        "report_path": str(report_dir),
        "figures_path": str(figures)
    }

    base.write_json(
        report_dir / "summary.json",
        summary
    )

    manifest = []

    for path in sorted(
        report_dir.rglob("*")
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
    print("FINAL XAI SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nSTATUS: TFT EXPLANATION COMPLETE")
    print("TEST DATA REMAINS UNTOUCHED")
    print("=" * 70)


if __name__ == "__main__":

    main()

