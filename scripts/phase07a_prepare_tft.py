import json
import hashlib
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

import torch
import lightning
import lightning.pytorch as pl
import pytorch_forecasting

from pytorch_forecasting import (
    TimeSeriesDataSet,
    TemporalFusionTransformer
)

from pytorch_forecasting.data.encoders import (
    TorchNormalizer
)

from pytorch_forecasting.metrics import (
    QuantileLoss
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(
    r"D:\CropYield-TFT"
)

PHASE04 = (
    ROOT / "reports" / "phase04a"
    / "20261218_075710_601516"
)

PHASE06B = (
    ROOT / "reports" / "phase06b"
    / "20261218_080748_990565"
)

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUTPUT = (
    ROOT / "data" / "deep_learning"
    / RUN_ID
)

REPORT = (
    ROOT / "reports" / "phase07a"
    / RUN_ID
)

TARGET = "yield_ton_ha"

GROUPS = [
    "province",
    "season"
]

BASE_YEAR = 2010

ENCODER_LENGTH = 3
PREDICTION_LENGTH = 1

BATCH_SIZE = 16

QUANTILES = [
    0.1,
    0.5,
    0.9
]

SEED = 42

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

pl.seed_everything(
    SEED,
    workers=True
)


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def load_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def save_json(data, path):

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def save_csv(data, path):

    data.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


print("=" * 70)
print("PHASE 07A - TFT DATA PREPARATION")
print("TRAIN AND VALIDATION ONLY")
print("=" * 70)


# ============================================================
# 1. VERIFY DEEP LEARNING ENVIRONMENT
# ============================================================

print("\n[1/8] Checking deep learning environment...")

versions = {
    "torch": torch.__version__,
    "lightning": lightning.__version__,
    "pytorch_forecasting":
        pytorch_forecasting.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "device": "cpu",
    "cuda_available":
        torch.cuda.is_available(),
    "torch_threads":
        torch.get_num_threads()
}

print(
    json.dumps(
        versions,
        indent=2
    )
)


# ============================================================
# 2. VERIFY APPROVED SOURCE DATA
# ============================================================

print("\n[2/8] Checking previous phases...")

previous04 = load_json(
    PHASE04 / "summary.json"
)

previous06b = load_json(
    PHASE06B / "summary.json"
)

require(
    previous04["complete"] is True,
    "Phase 04 is incomplete"
)

require(
    previous06b["complete"] is True,
    "Phase 06B is incomplete"
)

require(
    previous06b["models_verified"] == 11,
    "ML model audit incomplete"
)

require(
    previous06b["test_samples_loaded"] == 0,
    "Unexpected previous test access"
)

DATA = Path(
    previous04["processed_path"]
)

manifest = {
    item["name"]: item["sha256"]

    for item in load_json(
        PHASE04 / "output_manifest.json"
    )
}

verified_sources = []

for name in [
    "tabular_train.csv",
    "tabular_validation.csv",
    "feature_schema.json"
]:

    path = DATA / name

    require(
        path.is_file(),
        f"Missing file: {name}"
    )

    digest = sha256_file(path)

    require(
        digest == manifest.get(name),
        f"SHA256 mismatch: {name}"
    )

    verified_sources.append({
        "name": name,
        "path": str(path),
        "sha256": digest
    })

    print(
        f"{name}: SHA256 PASS"
    )

schema = load_json(
    DATA / "feature_schema.json"
)


# ============================================================
# 3. LOAD SEASONAL PANELS
# ============================================================

print("\n[3/8] Loading seasonal data...")

train = pd.read_csv(
    DATA / "tabular_train.csv",
    encoding="utf-8-sig"
)

val = pd.read_csv(
    DATA / "tabular_validation.csv",
    encoding="utf-8-sig"
)

require(
    len(train) == 220,
    "Expected 220 training rows"
)

require(
    len(val) == 44,
    "Expected 44 validation rows"
)

require(
    set(train["split"]) == {"train"}
    and set(val["split"]) == {"validation"},
    "Unexpected data split"
)

require(
    set(train["year"]) ==
    set(range(2010, 2020)),
    "Invalid training years"
)

require(
    set(val["year"]) == {2020, 2021},
    "Invalid validation years"
)

STATIC_REALS = schema[
    "soil_static_features"
]

STATIC_CATEGORICALS = [
    "province",
    "season"
]

KNOWN_REALS = [
    column

    for column in schema[
        "numeric_features"
    ]

    if column not in STATIC_REALS
]

MODEL_INPUTS = (
    STATIC_REALS
    + STATIC_CATEGORICALS
    + KNOWN_REALS
)

require(
    TARGET not in MODEL_INPUTS,
    "Target leakage in model inputs"
)

require(
    len(STATIC_REALS) == 6
    and len(KNOWN_REALS) == 18,
    "Unexpected feature dimensions"
)

panel = pd.concat(
    [train, val],
    ignore_index=True
)

panel["province"] = (
    panel["province"]
    .astype(str)
)

panel["season"] = (
    panel["season"]
    .astype(str)
)

panel["time_idx"] = (
    panel["year"] - BASE_YEAR
).astype(int)

panel[TARGET] = (
    panel[TARGET]
    .astype(float)
)

panel = panel.sort_values(
    [
        "province",
        "season",
        "time_idx"
    ]
).reset_index(
    drop=True
)

require(
    not panel.duplicated(
        [
            "province",
            "season",
            "time_idx"
        ]
    ).any(),
    "Duplicate seasonal time index"
)

require(
    panel["sample_id"].is_unique,
    "Duplicate sample IDs"
)

require(
    not panel[
        MODEL_INPUTS + [TARGET]
    ].isna().any().any(),
    "Missing model inputs"
)

require(
    np.isfinite(
        panel[
            STATIC_REALS
            + KNOWN_REALS
            + [TARGET]
        ].to_numpy(dtype=float)
    ).all(),
    "Invalid numeric inputs"
)

group_count = 0

for group_id, group in panel.groupby(
    GROUPS,
    observed=True
):

    group_count += 1

    require(
        group["time_idx"].tolist()
        == list(range(12)),
        f"Missing seasonal steps: {group_id}"
    )

    for column in STATIC_REALS:

        require(
            group[column].nunique() == 1,
            f"Changing static feature: {column}"
        )

require(
    group_count == 22,
    "Expected 22 seasonal series"
)

train_panel = panel[
    panel["split"] == "train"
].copy()

print("Seasonal series:", group_count)
print("Training panel rows:", len(train_panel))
print("Validation rows:", len(val))
print("Test rows loaded: 0")

print("\nSTATIC REAL FEATURES:")
print(STATIC_REALS)

print("\nKNOWN REAL FEATURES:")
print(KNOWN_REALS)


# ============================================================
# 4. CREATE TFT DATASETS
# ============================================================

print("\n[4/8] Creating TimeSeriesDataSet...")

eligible_train_targets = train_panel.loc[
    train_panel["time_idx"] >= ENCODER_LENGTH,
    TARGET
]

require(
    len(eligible_train_targets) == 154,
    "Unexpected supervised target count"
)

# Fit target normalization on eligible training
# targets only, not validation targets.

target_normalizer = TorchNormalizer(
    method="standard"
).fit(
    eligible_train_targets
)

training = TimeSeriesDataSet(
    train_panel,

    time_idx="time_idx",

    target=TARGET,

    group_ids=GROUPS,

    min_encoder_length=ENCODER_LENGTH,
    max_encoder_length=ENCODER_LENGTH,

    min_prediction_length=PREDICTION_LENGTH,
    max_prediction_length=PREDICTION_LENGTH,

    static_categoricals=STATIC_CATEGORICALS,

    static_reals=STATIC_REALS,

    time_varying_known_reals=KNOWN_REALS,

    time_varying_unknown_reals=[],

    target_normalizer=target_normalizer,

    add_relative_time_idx=False,

    add_target_scales=False,

    add_encoder_length=False,

    allow_missing_timesteps=False,

    randomize_length=None
)

validation = TimeSeriesDataSet.from_dataset(
    training,

    panel,

    min_prediction_idx=10,

    predict=False,

    stop_randomization=True
)

require(
    len(training) == 154,
    f"Unexpected train windows: {len(training)}"
)

require(
    len(validation) == 44,
    f"Unexpected validation windows: {len(validation)}"
)

require(
    TARGET not in training.reals
    and TARGET not in training.categoricals,
    "Target included in model covariates"
)

require(
    np.allclose(
        training.target_normalizer
        .get_parameters(),

        validation.target_normalizer
        .get_parameters()
    ),
    "Target normalization mismatch"
)

print("Training windows:", len(training))
print("Validation windows:", len(validation))

print(
    "Target excluded from input features: PASS"
)


# ============================================================
# 5. VERIFY EXACT WINDOW COHORTS
# ============================================================

print("\n[5/8] Auditing encoder-decoder windows...")


def make_window_manifest(dataset, expected_split):

    index = dataset.decoded_index.copy()

    index["encoder_start_year"] = (
        index["time_idx_first"] + BASE_YEAR
    )

    index["target_year"] = (
        index["time_idx_first_prediction"]
        + BASE_YEAR
    )

    index["encoder_end_year"] = (
        index["target_year"] - 1
    )

    require(
        (
            index["time_idx_first_prediction"]
            - index["time_idx_first"]
            == ENCODER_LENGTH
        ).all(),
        "Invalid encoder length"
    )

    require(
        (
            index["time_idx_last"]
            == index["time_idx_first_prediction"]
        ).all(),
        "Invalid decoder length"
    )

    reference = panel[
        [
            "sample_id",
            "province",
            "season",
            "year",
            "split"
        ]
    ].rename(
        columns={
            "year": "target_year"
        }
    )

    index = index.merge(
        reference,

        on=[
            "province",
            "season",
            "target_year"
        ],

        how="left",

        validate="one_to_one"
    )

    require(
        not index["sample_id"].isna().any(),
        "Unmatched prediction sample IDs"
    )

    require(
        set(index["split"])
        == {expected_split},
        "Window target split mismatch"
    )

    return index[
        [
            "sample_id",
            "province",
            "season",
            "encoder_start_year",
            "encoder_end_year",
            "target_year",
            "split"
        ]
    ]


train_windows = make_window_manifest(
    training,
    "train"
)

val_windows = make_window_manifest(
    validation,
    "validation"
)

expected_train_ids = set(
    train_panel.loc[
        train_panel["year"] >= 2013,
        "sample_id"
    ]
)

require(
    set(train_windows["sample_id"])
    == expected_train_ids,
    "Training cohort mismatch"
)

require(
    set(val_windows["sample_id"])
    == set(val["sample_id"]),
    "Validation cohort mismatch"
)

require(
    not (
        set(train_windows["sample_id"])
        & set(val_windows["sample_id"])
    ),
    "Train-validation window overlap"
)

print("Encoder length: 3")
print("Prediction length: 1")
print("Target years in training: 2013-2019")
print("Target years in validation: 2020-2021")
print("Window target cohort verification: PASS")


# ============================================================
# 6. BUILD OFFICIAL TFT MODEL
# ============================================================

print("\n[6/8] Creating Temporal Fusion Transformer...")

train_loader = training.to_dataloader(
    train=True,
    batch_size=BATCH_SIZE,
    num_workers=0
)

val_loader = validation.to_dataloader(
    train=False,
    batch_size=BATCH_SIZE,
    num_workers=0
)

TFT_CONFIG = {
    "hidden_size": 8,
    "hidden_continuous_size": 4,
    "attention_head_size": 1,
    "lstm_layers": 1,
    "dropout": 0.2,
    "learning_rate": 0.003,
    "output_size": 3,
    "optimizer": "adam",
    "log_interval": -1
}

model = TemporalFusionTransformer.from_dataset(
    training,

    loss=QuantileLoss(
        quantiles=QUANTILES
    ),

    **TFT_CONFIG
)

require(
    TARGET not in model.hparams.x_reals,
    "Target included in TFT real inputs"
)

trainable_parameters = sum(
    parameter.numel()

    for parameter in model.parameters()

    if parameter.requires_grad
)

x, y = next(
    iter(val_loader)
)

require(
    torch.all(
        x["encoder_lengths"] == ENCODER_LENGTH
    ).item(),
    "Encoder tensor length mismatch"
)

require(
    torch.all(
        x["decoder_lengths"] == PREDICTION_LENGTH
    ).item(),
    "Decoder tensor length mismatch"
)

model.eval()

with torch.no_grad():

    prediction = model(x).prediction

require(
    prediction.ndim == 3,
    "Invalid prediction tensor dimensions"
)

require(
    tuple(prediction.shape[1:]) == (1, 3),
    "Expected one target and three quantiles"
)

require(
    torch.isfinite(prediction).all().item(),
    "Non-finite TFT outputs"
)

print("Model class:", type(model).__name__)

print(
    "Trainable parameters:",
    trainable_parameters
)

print(
    "Encoder continuous:",
    tuple(x["encoder_cont"].shape)
)

print(
    "Decoder continuous:",
    tuple(x["decoder_cont"].shape)
)

print(
    "Encoder categorical:",
    tuple(x["encoder_cat"].shape)
)

print(
    "Decoder categorical:",
    tuple(x["decoder_cat"].shape)
)

print(
    "Prediction tensor:",
    tuple(prediction.shape)
)

print(
    "Quantile levels:",
    QUANTILES
)


# ============================================================
# 7. VERIFY LABEL ISOLATION AND TRAINING
# ============================================================

print("\n[7/8] Running leakage checks and TFT smoke test...")

modified = dict(x)

for key in [
    "encoder_target",
    "decoder_target"
]:

    if key in modified:

        require(
            isinstance(
                modified[key],
                torch.Tensor
            ),
            f"Unexpected target type: {key}"
        )

        modified[key] = (
            modified[key].clone() + 100.0
        )

with torch.no_grad():

    changed_prediction = (
        model(modified).prediction
    )

difference = float(
    (
        prediction
        - changed_prediction
    ).abs().max().item()
)

require(
    difference <= 1e-6,
    "TFT predictions depend on supplied labels"
)

print(
    "Label perturbation check: PASS"
)

print(
    "Maximum prediction difference:",
    difference
)

trainer = pl.Trainer(
    accelerator="cpu",
    devices=1,
    fast_dev_run=True,
    logger=False,
    enable_checkpointing=False,
    enable_model_summary=False,
    enable_progress_bar=False,
    deterministic=True,
    gradient_clip_val=0.1
)

trainer.fit(
    model,

    train_dataloaders=train_loader,

    val_dataloaders=val_loader
)

model.eval()

with torch.no_grad():

    checked_prediction = (
        model(x).prediction
    )

require(
    torch.isfinite(
        checked_prediction
    ).all().item(),
    "Smoke test produced invalid predictions"
)

print(
    "TFT training smoke test: PASS"
)


# ============================================================
# 8. EXPORT REPRODUCIBLE DATASETS
# ============================================================

print("\n[8/8] Exporting deep learning datasets...")

OUTPUT.mkdir(
    parents=True,
    exist_ok=False
)

REPORT.mkdir(
    parents=True,
    exist_ok=False
)

save_csv(
    train_panel,

    OUTPUT / "seasonal_panel_train.csv"
)

save_csv(
    panel,

    OUTPUT / "seasonal_panel_validation_context.csv"
)

save_csv(
    train_windows,

    OUTPUT / "train_window_manifest.csv"
)

save_csv(
    val_windows,

    OUTPUT / "validation_window_manifest.csv"
)

config = {
    "target": TARGET,

    "target_unit": "ton/ha",

    "time_index":
        "year minus 2010",

    "group_ids": GROUPS,

    "encoder_length":
        ENCODER_LENGTH,

    "prediction_length":
        PREDICTION_LENGTH,

    "static_categoricals":
        STATIC_CATEGORICALS,

    "static_reals":
        STATIC_REALS,

    "time_varying_known_reals":
        KNOWN_REALS,

    "time_varying_unknown_reals": [],

    "historical_target_used_as_input":
        False,

    "target_normalizer":
        "standard fitted on 154 training targets",

    "quantiles":
        QUANTILES,

    "seed": SEED,

    "batch_size": BATCH_SIZE,

    "tft_config": TFT_CONFIG,

    "forecast_horizon_reference_days":
        30,

    "test_accessed":
        False,

    "forecast_information_policy":
        "Current seasonal weather aggregates are known at forecast cutoff.",

    "limitations": [
        "Single-season prediction rather than multi-horizon prediction.",
        "Three historical seasonal time steps.",
        "Weather is represented by seasonal summary features.",
        "Only 154 supervised training windows.",
        "Historical publication vintages remain unverified."
    ]
}

save_json(
    config,
    OUTPUT / "tft_data_config.json"
)

save_json(
    versions,
    REPORT / "environment_versions.json"
)

save_json(
    verified_sources,
    REPORT / "source_manifest.json"
)

output_manifest = []

for path in sorted(
    OUTPUT.iterdir()
):

    if path.is_file():

        output_manifest.append({
            "name": path.name,
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size
        })

save_json(
    output_manifest,
    REPORT / "output_manifest.json"
)

summary = {
    "phase": "07A_TFT_PREPARATION",

    "model_class":
        type(model).__name__,

    "seasonal_series":
        group_count,

    "training_panel_rows":
        len(train_panel),

    "training_windows":
        len(training),

    "validation_windows":
        len(validation),

    "test_rows_loaded":
        0,

    "expected_future_test_windows":
        66,

    "encoder_length":
        ENCODER_LENGTH,

    "prediction_length":
        PREDICTION_LENGTH,

    "static_real_features":
        len(STATIC_REALS),

    "static_categorical_features":
        len(STATIC_CATEGORICALS),

    "known_real_features":
        len(KNOWN_REALS),

    "model_input_features":
        len(MODEL_INPUTS),

    "target_normalizer_fit_samples":
        len(eligible_train_targets),

    "trainable_parameters":
        trainable_parameters,

    "prediction_shape":
        list(prediction.shape),

    "quantiles":
        QUANTILES,

    "target_in_covariates":
        False,

    "label_perturbation_pass":
        True,

    "label_perturbation_max_difference":
        difference,

    "tft_smoke_test_pass":
        True,

    "production_training_complete":
        False,

    "test_evaluated":
        False,

    "complete":
        True,

    "output_path":
        str(OUTPUT),

    "report_path":
        str(REPORT)
}

save_json(
    summary,

    REPORT / "summary.json"
)

print("\n" + "=" * 70)

print("FINAL TFT DATA PREPARATION SUMMARY")

print("=" * 70)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\nSTATUS: TFT DATA PREPARATION PASS")

print("TFT ARCHITECTURE SMOKE TEST PASS")

print("FULL TRAINING NOT STARTED")

print("TEST DATA REMAINS UNTOUCHED")

print("=" * 70)
