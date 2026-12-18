import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import json
import hashlib
import time
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lightning.pytorch as pl
import pytorch_forecasting

from pytorch_forecasting import (
    TimeSeriesDataSet,
    TemporalFusionTransformer
)

from pytorch_forecasting.data import TorchNormalizer
from pytorch_forecasting.metrics import QuantileLoss

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PHASE07A_ID = "20261218_081452_149796"
PHASE07B_ID = "20261218_081937_380145"

SOURCE = ROOT / "data" / "deep_learning" / PHASE07A_ID

REPORT07A = (
    ROOT / "reports" / "phase07a" / PHASE07A_ID
)

REPORT07B = (
    ROOT / "reports" / "phase07b" / PHASE07B_ID
)

TARGET = "yield_ton_ha"

SEEDS = [42, 43, 44]

QUANTILES = [0.1, 0.5, 0.9]

ENCODER_LENGTH = 3
PREDICTION_LENGTH = 1

BATCH_SIZE = 16
MAX_EPOCHS = 100
PATIENCE = 15
MIN_DELTA = 0.0001

LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.001

TFT_CONFIG = {
    "hidden_size": 8,
    "hidden_continuous_size": 4,
    "attention_head_size": 1,
    "lstm_layers": 1,
    "dropout": 0.2,
    "learning_rate": LEARNING_RATE,
    "output_size": 3,
    "optimizer": "adamw",
    "log_interval": -1
}

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)

# ============================================================
# UTILITIES
# ============================================================

def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def write_json(path, data):

    Path(path).write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=str
        ),
        encoding="utf-8"
    )


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def basename(value):

    return str(value).replace("\\", "/").split("/")[-1]


def valid_hash(value):

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(
            c in "0123456789abcdefABCDEF"
            for c in value
        )
    )


def find_hash(obj, filename):

    results = set()

    def visit(node):

        if isinstance(node, dict):

            for key, value in node.items():

                if basename(key) == filename:

                    if valid_hash(value):
                        results.add(value.lower())

                    elif isinstance(value, dict):

                        for k, v in value.items():

                            if (
                                "sha256" in k.lower()
                                and valid_hash(v)
                            ):
                                results.add(v.lower())

            has_filename = any(
                isinstance(value, str)
                and basename(value) == filename
                for value in node.values()
            )

            if has_filename:

                for key, value in node.items():

                    if (
                        "sha256" in key.lower()
                        and valid_hash(value)
                    ):
                        results.add(value.lower())

            for value in node.values():
                visit(value)

        elif isinstance(node, list):

            for item in node:
                visit(item)

    visit(obj)

    if len(results) != 1:

        raise RuntimeError(
            f"Cannot uniquely identify checksum: {filename}"
        )

    return next(iter(results))


def verify_source(manifest, path):

    expected = find_hash(manifest, path.name)
    actual = sha256(path)

    if expected != actual:

        raise RuntimeError(
            f"SHA256 mismatch: {path}"
        )

    print(f"{path.name}: SHA256 PASS")

    return actual


def calculate_metrics(y, pred):

    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)

    p10 = pred[:, 0]
    p50 = pred[:, 1]
    p90 = pred[:, 2]

    crossing = (p10 > p50) | (p50 > p90)
    inverted = p10 > p90

    errors = y[:, None] - pred

    q = np.asarray(QUANTILES)[None, :]

    pinball = np.maximum(
        q * errors,
        (q - 1.0) * errors
    )

    return {
        "mae": float(
            mean_absolute_error(y, p50)
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(y, p50))
        ),
        "r2": float(
            r2_score(y, p50)
        ),
        "mape_pct": float(
            np.mean(
                np.abs((y - p50) / y)
            ) * 100.0
        ),
        "bias": float(
            np.mean(p50 - y)
        ),
        "pinball_loss": float(
            pinball.mean()
        ),
        "coverage_p10_p90_pct": float(
            np.mean(
                (y >= p10) & (y <= p90)
            ) * 100.0
        ),
        "mean_interval_width": (
            float(np.mean(p90 - p10))
            if not inverted.any()
            else None
        ),
        "quantile_crossings": int(crossing.sum()),
        "inverted_intervals": int(inverted.sum())
    }


def make_model(training):

    return TemporalFusionTransformer.from_dataset(
        training,
        loss=QuantileLoss(
            quantiles=QUANTILES
        ),
        **TFT_CONFIG
    )


# ============================================================
# DATASET AUDIT
# ============================================================

def verify_windows(dataset, manifest, name):

    actual = dataset.decoded_index.copy()

    actual_keys = set(
        zip(
            actual["province"].astype(str),
            actual["season"].astype(str),
            actual[
                "time_idx_first_prediction"
            ].astype(int) + 2010
        )
    )

    expected_keys = set(
        zip(
            manifest["province"].astype(str),
            manifest["season"].astype(str),
            manifest["target_year"].astype(int)
        )
    )

    if (
        actual_keys != expected_keys
        or len(actual) != len(manifest)
        or len(actual_keys) != len(actual)
    ):

        raise RuntimeError(
            f"Window mismatch: {name}"
        )

    history_lengths = (
        actual["time_idx_first_prediction"]
        - actual["time_idx_first"]
    )

    prediction_lengths = (
        actual["time_idx_last"]
        - actual["time_idx_first_prediction"]
        + 1
    )

    if not history_lengths.eq(
        ENCODER_LENGTH
    ).all():

        raise RuntimeError(
            f"Wrong encoder length: {name}"
        )

    if not prediction_lengths.eq(
        PREDICTION_LENGTH
    ).all():

        raise RuntimeError(
            f"Wrong decoder length: {name}"
        )

    print(
        f"{name}: {len(actual)} windows | PASS"
    )


# ============================================================
# PREDICTION FUNCTIONS
# ============================================================

def forward_quantiles(model, x):

    result = model(x).prediction

    if (
        result.ndim != 3
        or result.shape[1] != 1
        or result.shape[2] != 3
    ):
        raise RuntimeError(
            f"Unexpected prediction shape: {result.shape}"
        )

    pred = result[:, 0, :]

    if not torch.isfinite(pred).all():
        raise RuntimeError(
            "Non-finite TFT prediction."
        )

    return pred


def predict_dataset(model, dataset, loader, panel, manifest):

    model.eval()

    collected = []

    with torch.no_grad():

        for x, y in loader:

            pred = forward_quantiles(
                model, x
            ).cpu().numpy()

            actual = (
                y[0].reshape(-1)
                .cpu().numpy()
            )

            keys = dataset.x_to_index(x)

            frame = keys[
                ["province", "season", "time_idx"]
            ].copy()

            frame["province"] = (
                frame["province"].astype(str)
            )

            frame["season"] = (
                frame["season"].astype(str)
            )

            frame["year"] = (
                frame["time_idx"].astype(int) + 2010
            )

            frame["observed_target"] = actual

            frame["p10"] = pred[:, 0]
            frame["p50"] = pred[:, 1]
            frame["p90"] = pred[:, 2]

            collected.append(frame)

    result = pd.concat(
        collected,
        ignore_index=True
    )

    keys = [
        "province",
        "season",
        "year"
    ]

    lookup = panel[
        keys + ["sample_id", TARGET]
    ].copy()

    result = result.merge(
        lookup,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    if result[["sample_id", TARGET]].isna().any().any():

        raise RuntimeError(
            "Prediction key alignment failed."
        )

    if not np.allclose(
        result["observed_target"],
        result[TARGET],
        atol=1e-5,
        rtol=0
    ):

        raise RuntimeError(
            "Target alignment failed."
        )

    if set(result["sample_id"]) != set(
        manifest["sample_id"]
    ):

        raise RuntimeError(
            "Prediction cohort mismatch."
        )

    return (
        result.set_index("sample_id")
        .loc[manifest["sample_id"]]
        .reset_index()
    )


# ============================================================
# TRAINING
# ============================================================

def train_seed(
    seed,
    training,
    validation,
    val_panel,
    val_manifest,
    target_std,
    model_dir
):

    print(
        f"\n===== TFT | SEED {seed} =====",
        flush=True
    )

    pl.seed_everything(seed, workers=True)

    train_loader = training.to_dataloader(
        train=True,
        batch_size=BATCH_SIZE,
        num_workers=0,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed)
    )

    val_loader = validation.to_dataloader(
        train=False,
        batch_size=BATCH_SIZE,
        num_workers=0,
        drop_last=False
    )

    model = make_model(training)

    if TARGET in model.hparams.x_reals:

        raise RuntimeError(
            "Target present in TFT input variables."
        )

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"Trainable parameters: {parameters:,}"
    )

    # Check that target tensors do not affect predictions.
    model.eval()

    x, _ = next(iter(val_loader))

    with torch.no_grad():

        original = forward_quantiles(
            model, x
        )

        modified = dict(x)

        for key in [
            "encoder_target",
            "decoder_target"
        ]:

            if key in modified:

                modified[key] = (
                    modified[key].clone() + 100.0
                )

        changed = forward_quantiles(
            model, modified
        )

    target_dependency = float(
        (original - changed).abs().max().item()
    )

    if target_dependency > 1e-7:

        raise RuntimeError(
            "Target dependency audit failed."
        )

    print(
        "Target leakage perturbation: PASS"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    q_tensor = torch.tensor(
        QUANTILES,
        dtype=torch.float32
    ).reshape(1, 3)

    checkpoint = (
        model_dir / f"tft_seed_{seed}.pt"
    )

    best_mae = float("inf")
    best_epoch = 0

    stale_epochs = 0
    early_stop_reference = float("inf")

    history = []

    start_time = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        total_loss = 0.0
        sample_count = 0

        for x, y in train_loader:

            optimizer.zero_grad(
                set_to_none=True
            )

            pred = forward_quantiles(model, x)

            actual = y[0].reshape(-1, 1)

            error = actual - pred

            # Compute Pinball Loss in physical target units
            # and normalize by training target standard deviation.
            loss = torch.maximum(
                q_tensor * error,
                (q_tensor - 1.0) * error
            ).mean() / target_std

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite training loss."
                )

            loss.backward()

            grad_norm = (
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True
                )
            )

            optimizer.step()

            n = pred.shape[0]

            sample_count += n

            total_loss += (
                float(loss.item()) * n
            )

        if sample_count != len(training):

            raise RuntimeError(
                "Training samples were dropped."
            )

        train_loss = (
            total_loss / sample_count
        )

        val_result = predict_dataset(
            model,
            validation,
            val_loader,
            val_panel,
            val_manifest
        )

        metrics = calculate_metrics(
            val_result[TARGET],
            val_result[
                ["p10", "p50", "p90"]
            ]
        )

        val_mae = metrics["mae"]

        history.append({
            "seed": seed,
            "epoch": epoch,
            "train_pinball_normalized": train_loss,
            "validation_mae": val_mae,
            "validation_rmse": metrics["rmse"],
            "validation_r2": metrics["r2"],
            "validation_pinball": metrics["pinball_loss"],
            "quantile_crossings": metrics["quantile_crossings"]
        })

        if val_mae < best_mae:

            best_mae = val_mae
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                checkpoint
            )

        if val_mae < (
            early_stop_reference - MIN_DELTA
        ):

            early_stop_reference = val_mae
            stale_epochs = 0

        else:

            stale_epochs += 1

        if epoch == 1 or epoch % 5 == 0:

            print(
                f"Epoch {epoch:03d} | "
                f"loss={train_loss:.4f} | "
                f"val_mae={val_mae:.4f} | "
                f"R2={metrics['r2']:.4f} | "
                f"best={best_mae:.4f}",
                flush=True
            )

        if stale_epochs >= PATIENCE:

            print(
                f"Early stopping: epoch {epoch}",
                flush=True
            )

            break

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )
    )

    restored = predict_dataset(
        model,
        validation,
        val_loader,
        val_panel,
        val_manifest
    )

    final_metrics = calculate_metrics(
        restored[TARGET],
        restored[
            ["p10", "p50", "p90"]
        ]
    )

    if abs(
        final_metrics["mae"] - best_mae
    ) > 1e-6:

        raise RuntimeError(
            "Checkpoint reproduction failed."
        )

    # Reconstruct a separate model and verify predictions.

    rebuilt = make_model(training)

    rebuilt.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )
    )

    reproduced = predict_dataset(
        rebuilt,
        validation,
        val_loader,
        val_panel,
        val_manifest
    )

    difference = float(
        np.max(
            np.abs(
                restored[
                    ["p10", "p50", "p90"]
                ].to_numpy()
                -
                reproduced[
                    ["p10", "p50", "p90"]
                ].to_numpy()
            )
        )
    )

    if difference > 1e-6:

        raise RuntimeError(
            "Rebuilt model predictions differ."
        )

    final_metrics.update({
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "parameters": parameters,
        "elapsed_seconds": float(
            time.perf_counter() - start_time
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_max_difference": difference,
        "checkpoint_reproduction_pass": True,
        "target_dependency_max_difference": target_dependency
    })

    print(
        f"Best epoch: {best_epoch} | "
        f"MAE={final_metrics['mae']:.4f} | "
        f"RMSE={final_metrics['rmse']:.4f} | "
        f"R2={final_metrics['r2']:.4f}"
    )

    return restored, final_metrics, history


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 08A - TEMPORAL FUSION TRANSFORMER")
    print("OFFICIAL PYTORCH FORECASTING IMPLEMENTATION")
    print("TRAIN AND VALIDATION ONLY")
    print("=" * 70)

    print("\n[1/7] Verifying previous phase reports...")

    approved_a = read_json(
        REPORT07A / "summary.json"
    )

    approved_b = read_json(
        REPORT07B / "summary.json"
    )

    if not approved_a.get("complete"):

        raise RuntimeError(
            "Phase 07A incomplete."
        )

    if not approved_b.get("complete"):

        raise RuntimeError(
            "Phase 07B incomplete."
        )

    if approved_b.get(
        "test_samples_loaded"
    ) != 0:

        raise RuntimeError(
            "Unexpected test data usage."
        )

    source_names = [
        "seasonal_panel_train.csv",
        "seasonal_panel_validation_context.csv",
        "train_window_manifest.csv",
        "validation_window_manifest.csv",
        "tft_data_config.json"
    ]

    source_manifest = read_json(
        REPORT07A / "output_manifest.json"
    )

    source_hashes = {}

    for name in source_names:

        source_hashes[name] = verify_source(
            source_manifest,
            SOURCE / name
        )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_dir = (
        ROOT / "reports" / "phase08a" / run_id
    )

    model_dir = (
        ROOT / "models" / "phase08a" / run_id
    )

    figures = report_dir / "figures"

    figures.mkdir(
        parents=True,
        exist_ok=False
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print("\n[2/7] Loading approved datasets...")

    config = read_json(
        SOURCE / "tft_data_config.json"
    )

    train_panel = pd.read_csv(
        SOURCE / "seasonal_panel_train.csv",
        encoding="utf-8-sig"
    )

    val_panel = pd.read_csv(
        SOURCE / "seasonal_panel_validation_context.csv",
        encoding="utf-8-sig"
    )

    train_manifest = pd.read_csv(
        SOURCE / "train_window_manifest.csv",
        encoding="utf-8-sig"
    )

    val_manifest = pd.read_csv(
        SOURCE / "validation_window_manifest.csv",
        encoding="utf-8-sig"
    )

    static_categories = list(
        config["static_categoricals"]
    )

    static_reals = list(
        config["static_reals"]
    )

    known_reals = list(
        config["time_varying_known_reals"]
    )

    unknown_reals = list(
        config["time_varying_unknown_reals"]
    )

    if unknown_reals:

        raise RuntimeError(
            "Unexpected unknown real variables."
        )

    assert len(static_categories) == 2
    assert len(static_reals) == 6
    assert len(known_reals) == 18

    assert TARGET not in known_reals
    assert TARGET not in static_reals

    assert len(train_panel) == 220
    assert len(val_panel) == 264

    assert len(train_manifest) == 154
    assert len(val_manifest) == 44

    assert train_panel["year"].max() == 2019
    assert val_panel["year"].max() == 2021

    keys = [
        "province",
        "season",
        "year"
    ]

    required = list(dict.fromkeys(
        keys
        + ["sample_id", "time_idx", TARGET]
        + static_categories
        + static_reals
        + known_reals
    ))

    for panel in [
        train_panel,
        val_panel
    ]:

        assert not panel[required].isna().any().any()

        assert not panel.duplicated(
            keys
        ).any()

        panel["time_idx"] = (
            panel["time_idx"].astype(int)
        )

        assert (
            panel["time_idx"]
            == panel["year"] - 2010
        ).all()

        for column in static_categories:

            panel[column] = (
                panel[column].astype(str)
            )

    eligible = train_panel.loc[
        train_panel["sample_id"].isin(
            train_manifest["sample_id"]
        )
    ].copy()

    assert len(eligible) == 154

    assert (
        eligible["year"] >= 2013
    ).all()

    target_std = float(
        eligible[TARGET].std(ddof=0)
    )

    assert target_std > 0

    print(
        f"Training panel rows: {len(train_panel)}"
    )

    print(
        f"Eligible supervised targets: {len(eligible)}"
    )

    print(
        f"Validation targets: {len(val_manifest)}"
    )

    print(
        f"Target standard deviation: {target_std:.6f}"
    )

    print("\n[3/7] Rebuilding TFT datasets...")

    normalizer = TorchNormalizer(
        method="standard"
    ).fit(
        eligible[TARGET]
    )

    training = TimeSeriesDataSet(
        train_panel,
        time_idx="time_idx",
        target=TARGET,
        group_ids=["province", "season"],
        min_encoder_length=ENCODER_LENGTH,
        max_encoder_length=ENCODER_LENGTH,
        min_prediction_length=PREDICTION_LENGTH,
        max_prediction_length=PREDICTION_LENGTH,
        static_categoricals=static_categories,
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

    verify_windows(
        training,
        train_manifest,
        "Training"
    )

    verify_windows(
        validation,
        val_manifest,
        "Validation"
    )

    assert TARGET not in training.reals
    assert len(training.reals) == 24

    parameters_file = (
        model_dir / "tft_dataset_parameters.joblib"
    )

    joblib.dump(
        training.get_parameters(),
        parameters_file
    )

    protocol = {
        "model": "TemporalFusionTransformer",
        "implementation": "pytorch_forecasting",
        "pytorch_forecasting_version": (
            pytorch_forecasting.__version__
        ),
        "torch_version": torch.__version__,
        "training_loop": "manual_pytorch",
        "model_config": TFT_CONFIG,
        "optimizer": "AdamW",
        "weight_decay": WEIGHT_DECAY,
        "device": "cpu",
        "seeds": SEEDS,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "encoder_length": ENCODER_LENGTH,
        "prediction_length": PREDICTION_LENGTH,
        "quantiles": QUANTILES,
        "loss": "mean_pinball_divided_by_training_target_std",
        "target_std": target_std,
        "target": TARGET,
        "checkpoint_selection": "validation_p50_mae",
        "drop_last": False,
        "test_data_allowed": False,
        "static_categoricals": static_categories,
        "static_reals": static_reals,
        "time_varying_known_reals": known_reals,
        "time_varying_unknown_reals": [],
        "source_hashes": source_hashes,
        "dataset_parameters_file": str(parameters_file),
        "dataset_parameters_sha256": sha256(parameters_file)
    }

    write_json(
        report_dir / "experiment_protocol.json",
        protocol
    )

    print("\n[4/7] Training TFT across three seeds...")

    seed_predictions = []
    seed_metrics = []
    histories = []

    for seed in SEEDS:

        prediction, metrics, history = train_seed(
            seed,
            training,
            validation,
            val_panel,
            val_manifest,
            target_std,
            model_dir
        )

        prediction["seed"] = seed

        seed_predictions.append(prediction)
        seed_metrics.append(metrics)

        histories.extend(history)

        # Save immediately after each completed seed.
        prediction.to_csv(
            report_dir / f"validation_seed_{seed}.csv",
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

    print("\n[5/7] Building three-seed TFT ensemble...")

    ensemble = seed_predictions[0][
        [
            "sample_id",
            "province",
            "season",
            "year",
            TARGET
        ]
    ].copy()

    stacked = []

    for prediction in seed_predictions:

        assert np.array_equal(
            prediction["sample_id"].to_numpy(),
            ensemble["sample_id"].to_numpy()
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

    ensemble["covered_p10_p90"] = (
        (ensemble[TARGET] >= ensemble["p10"])
        &
        (ensemble[TARGET] <= ensemble["p90"])
    )

    ensemble["quantile_crossing"] = (
        (ensemble["p10"] > ensemble["p50"])
        |
        (ensemble["p50"] > ensemble["p90"])
    )

    ensemble_metrics = calculate_metrics(
        ensemble[TARGET],
        averaged
    )

    ensemble.to_csv(
        report_dir / "validation_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nTFT ENSEMBLE METRICS:")

    print(
        json.dumps(
            ensemble_metrics,
            indent=2
        )
    )

    print("\n[6/7] Comparing validation models...")

    comparison_file = (
        REPORT07B / "validation_comparison.csv"
    )

    comparison = pd.read_csv(
        comparison_file,
        encoding="utf-8-sig"
    )

    gru = comparison.loc[
        comparison["model"] == "GRU_ensemble"
    ]

    assert len(gru) == 1

    assert abs(
        float(gru["mae"].iloc[0])
        - approved_b["gru_ensemble_mae"]
    ) < 1e-8

    tft_row = {
        "model": "TFT_ensemble",
        "training_targets": len(training),
        "history_used": True,
        **ensemble_metrics
    }

    comparison = pd.concat(
        [
            comparison,
            pd.DataFrame([tft_row])
        ],
        ignore_index=True
    )

    comparison = comparison.sort_values(
        "mae"
    ).reset_index(drop=True)

    comparison.to_csv(
        report_dir / "validation_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    display_columns = [
        "model",
        "training_targets",
        "mae",
        "rmse",
        "r2",
        "mape_pct"
    ]

    print("\nFINAL VALIDATION COMPARISON:")

    print(
        comparison[
            display_columns
        ].round(4).to_string(index=False)
    )

    seed_table = pd.DataFrame(seed_metrics)

    print("\nTFT SEED STABILITY:")

    print(
        seed_table[
            [
                "seed",
                "best_epoch",
                "mae",
                "rmse",
                "r2",
                "quantile_crossings"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n[7/7] Creating figures and reports...")

    # Figure 1: Model comparison.

    plot_data = comparison.sort_values(
        "mae",
        ascending=False
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    colors = [
        "#25845E"
        if name == "TFT_ensemble"
        else "#7290B4"
        for name in plot_data["model"]
    ]

    bars = ax.barh(
        plot_data["model"],
        plot_data["mae"],
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    ax.set_xlabel("MAE (ton/ha)")
    ax.set_title("Validation Model Comparison")

    ax.set_xlim(
        0,
        plot_data["mae"].max() * 1.2
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures / "01_validation_model_comparison.png",
        dpi=180
    )

    plt.close(fig)

    # Figure 2: Actual vs predicted yield.

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    ax.scatter(
        ensemble[TARGET],
        ensemble["p50"],
        color="#25845E",
        alpha=0.8
    )

    lower = float(
        min(
            ensemble[TARGET].min(),
            ensemble["p50"].min()
        ) - 0.1
    )

    upper = float(
        max(
            ensemble[TARGET].max(),
            ensemble["p50"].max()
        ) + 0.1
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        "--",
        color="#B45B3B",
        label="Perfect prediction"
    )

    ax.set_xlabel("Actual yield (ton/ha)")
    ax.set_ylabel("Predicted yield P50 (ton/ha)")
    ax.set_title("TFT Ensemble - Validation")

    ax.legend()
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures / "02_tft_actual_vs_predicted.png",
        dpi=180
    )

    plt.close(fig)

    # Figure 3: Validation learning curves.

    history_frame = pd.DataFrame(histories)

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    for seed in SEEDS:

        subset = history_frame.loc[
            history_frame["seed"] == seed
        ]

        ax.plot(
            subset["epoch"],
            subset["validation_mae"],
            label=f"Seed {seed}"
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MAE (ton/ha)")
    ax.set_title("TFT Validation Learning Curves")

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures / "03_tft_training_curves.png",
        dpi=180
    )

    plt.close(fig)

    # Figure 4: Quantile forecasts.

    ordered = ensemble.sort_values(
        TARGET
    ).reset_index(drop=True)

    positions = np.arange(len(ordered))

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.fill_between(
        positions,
        ordered["p10"],
        ordered["p90"],
        color="#81B99A",
        alpha=0.3,
        label="Raw P10-P90"
    )

    ax.plot(
        positions,
        ordered["p50"],
        color="#25845E",
        label="Predicted P50"
    )

    ax.scatter(
        positions,
        ordered[TARGET],
        color="#333333",
        s=20,
        label="Actual yield"
    )

    ax.set_xlabel(
        "Validation samples sorted by actual yield"
    )

    ax.set_ylabel("Rice yield (ton/ha)")
    ax.set_title("TFT Quantile Forecasts")

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures / "04_tft_quantile_forecasts.png",
        dpi=180
    )

    plt.close(fig)

    registry = {
        "architecture": "TemporalFusionTransformer",
        "ensemble_method": "equal_weight_mean",
        "models": seed_metrics,
        "dataset_parameters": str(parameters_file),
        "dataset_parameters_sha256": sha256(parameters_file),
        "raw_quantiles_preserved": True
    }

    write_json(
        report_dir / "model_registry.json",
        registry
    )

    gru_mae = float(
        approved_b["gru_ensemble_mae"]
    )

    summary = {
        "phase": "08A_TFT_TRAINING",
        "architecture": "TemporalFusionTransformer",
        "implementation": "pytorch_forecasting",
        "training_targets": len(training),
        "validation_targets": len(validation),
        "test_samples_loaded": 0,
        "test_evaluated": False,
        "encoder_length": ENCODER_LENGTH,
        "prediction_length": PREDICTION_LENGTH,
        "training_runs": len(SEEDS),
        "seeds": SEEDS,
        "training_parameters_per_model": int(
            seed_table["parameters"].iloc[0]
        ),
        "tft_ensemble": ensemble_metrics,
        "tft_seed_mae_mean": float(
            seed_table["mae"].mean()
        ),
        "tft_seed_mae_std": float(
            seed_table["mae"].std(ddof=1)
        ),
        "gru_ensemble_mae": gru_mae,
        "tft_relative_mae_improvement_vs_gru_pct": float(
            (gru_mae - ensemble_metrics["mae"])
            / gru_mae * 100.0
        ),
        "best_validation_model": str(
            comparison.iloc[0]["model"]
        ),
        "best_validation_mae": float(
            comparison.iloc[0]["mae"]
        ),
        "checkpoint_reproduction_pass": True,
        "same_supervised_cohort_verified": True,
        "target_dependency_audit_pass": True,
        "raw_quantiles_preserved": True,
        "dataset_modified": False,
        "figures_created": 4,
        "complete": True,
        "models_path": str(model_dir),
        "report_path": str(report_dir),
        "figures_path": str(figures)
    }

    write_json(
        report_dir / "summary.json",
        summary
    )

    manifest = []

    for folder in (
        report_dir, model_dir
    ):

        for file in sorted(folder.rglob("*")):

            if file.is_file():

                manifest.append({
                    "path": str(file),
                    "sha256": sha256(file),
                    "bytes": file.stat().st_size
                })

    write_json(
        report_dir / "output_manifest.json",
        manifest
    )

    print("\n" + "=" * 70)
    print("FINAL TFT TRAINING SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nSTATUS: TFT TRAINING COMPLETE")
    print("TEST DATA REMAINS UNTOUCHED")
    print("=" * 70)


if __name__ == "__main__":

    main()

