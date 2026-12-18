import json
import hashlib
import time
import copy
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\CropYield-TFT")

PHASE07A = (
    ROOT / "reports" / "phase07a"
    / "20261218_081452_149796"
)

PHASE06 = (
    ROOT / "reports" / "phase06"
    / "20261218_080327_765220"
)

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

REPORT = (
    ROOT / "reports" / "phase07b" / RUN_ID
)

MODELS = (
    ROOT / "models" / "phase07b" / RUN_ID
)

TARGET = "yield_ton_ha"

SEEDS = [42, 43, 44]

QUANTILES = [
    0.1, 0.5, 0.9
]

HIDDEN = 16

DROPOUT = 0.2

BATCH = 16

MAX_EPOCHS = 100

PATIENCE = 15

MIN_DELTA = 0.0001

LEARNING_RATE = 0.003

WEIGHT_DECAY = 0.001

CV_YEARS = [
    2016, 2017, 2018, 2019
]

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

torch.use_deterministic_algorithms(
    True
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


def set_seed(seed):

    np.random.seed(seed)

    torch.manual_seed(seed)


def calculate_metrics(actual, prediction):

    actual = np.asarray(
        actual,
        dtype=float
    )

    prediction = np.asarray(
        prediction,
        dtype=float
    )

    require(
        np.isfinite(prediction).all(),
        "Invalid model predictions"
    )

    return {
        "mae": float(
            mean_absolute_error(
                actual, prediction
            )
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    actual, prediction
                )
            )
        ),

        "r2": float(
            r2_score(
                actual, prediction
            )
        ),

        "mape_pct": float(
            np.mean(
                np.abs(
                    (actual - prediction)
                    / actual
                )
            ) * 100
        )
    }


def quantile_metrics(actual, prediction):

    actual = np.asarray(
        actual,
        dtype=float
    )

    prediction = np.asarray(
        prediction,
        dtype=float
    )

    result = calculate_metrics(
        actual,
        prediction[:, 1]
    )

    residual = (
        actual[:, None] - prediction
    )

    q = np.asarray(QUANTILES)

    pinball = np.maximum(
        q * residual,
        (q - 1) * residual
    )

    result["pinball_loss"] = float(
        pinball.mean()
    )

    result["coverage_p10_p90_pct"] = float(
        np.mean(
            (actual >= prediction[:, 0])
            &
            (actual <= prediction[:, 2])
        ) * 100
    )

    result["mean_interval_width"] = float(
        np.mean(
            prediction[:, 2]
            - prediction[:, 0]
        )
    )

    result["quantile_crossings"] = int(
        np.sum(
            (prediction[:, 0] > prediction[:, 1])
            |
            (prediction[:, 1] > prediction[:, 2])
        )
    )

    return result


# ============================================================
# RECURRENT MODEL ARCHITECTURE
# ============================================================

class RecurrentQuantileModel(nn.Module):

    def __init__(
        self,
        kind,
        dynamic_dim,
        static_dim,
        hidden_size=16,
        dropout=0.2
    ):

        super().__init__()

        rnn_class = (
            nn.LSTM
            if kind == "LSTM"
            else nn.GRU
        )

        self.recurrent = rnn_class(
            input_size=(
                dynamic_dim + static_dim
            ),

            hidden_size=hidden_size,

            num_layers=1,

            batch_first=True
        )

        self.head = nn.Sequential(

            nn.Linear(
                hidden_size
                + dynamic_dim
                + static_dim,

                hidden_size
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                hidden_size,
                3
            )
        )

    def forward(
        self,
        history,
        current,
        static
    ):

        repeated_static = (
            static.unsqueeze(1)
            .expand(
                -1,
                history.shape[1],
                -1
            )
        )

        recurrent_input = torch.cat(
            [
                history,
                repeated_static
            ],
            dim=-1
        )

        hidden_sequence, _ = (
            self.recurrent(
                recurrent_input
            )
        )

        final_hidden = (
            hidden_sequence[:, -1, :]
        )

        combined = torch.cat(
            [
                final_hidden,
                current,
                static
            ],

            dim=-1
        )

        raw = self.head(combined)

        median = raw[:, 0]

        lower = (
            median
            - F.softplus(raw[:, 1])
        )

        upper = (
            median
            + F.softplus(raw[:, 2])
        )

        return torch.stack(
            [lower, median, upper],
            dim=-1
        )


def pinball_loss(
    predicted,
    actual
):

    q = torch.tensor(
        QUANTILES,
        dtype=predicted.dtype,
        device=predicted.device
    )

    residual = (
        actual.unsqueeze(1)
        - predicted
    )

    return torch.maximum(
        q * residual,

        (q - 1) * residual
    ).mean()


# ============================================================
# WINDOW BUILDING
# ============================================================

def make_arrays(
    panel,
    manifest,
    dynamic_cols,
    static_cols,
    category_cols
):

    indexed = panel.set_index(
        ["province", "season", "year"], drop=False)

    require(
        indexed.index.is_unique,
        "Duplicate panel keys"
    )

    history = []
    current = []
    static = []
    targets = []

    manifest = manifest.reset_index(
        drop=True
    )

    for _, row in manifest.iterrows():

        province = row["province"]
        season = row["season"]

        target_year = int(
            row["target_year"]
        )

        history_years = list(
            range(
                target_year - 3,
                target_year
            )
        )

        require(
            history_years[0]
            == row["encoder_start_year"]
            and history_years[-1]
            == row["encoder_end_year"],
            "History window mismatch"
        )

        previous_rows = []

        for year in history_years:

            source_row = indexed.loc[
                (province, season, year)
            ]

            previous_rows.append(
                source_row[
                    dynamic_cols
                ].to_numpy(dtype=float)
            )

        target_row = indexed.loc[
            (
                province,
                season,
                target_year
            )
        ]

        require(
            target_row["sample_id"]
            == row["sample_id"],
            "Target sample ID mismatch"
        )

        history.append(
            previous_rows
        )

        current.append(
            target_row[
                dynamic_cols
            ].to_numpy(dtype=float)
        )

        static.append(
            target_row[
                static_cols
            ].to_numpy(dtype=float)
        )

        targets.append(
            float(target_row[TARGET])
        )

    data = {
        "history":
            np.asarray(history, dtype=float),

        "current":
            np.asarray(current, dtype=float),

        "static":
            np.asarray(static, dtype=float),

        "categories":
            manifest[category_cols].copy(),

        "target":
            np.asarray(targets, dtype=float),

        "meta":
            manifest.copy()
    }

    require(
        np.isfinite(
            data["history"]
        ).all(),
        "Invalid history inputs"
    )

    require(
        np.isfinite(
            data["current"]
        ).all(),
        "Invalid current inputs"
    )

    require(
        np.isfinite(
            data["static"]
        ).all(),
        "Invalid static inputs"
    )

    require(
        np.isfinite(
            data["target"]
        ).all()
        and (data["target"] > 0).all(),
        "Invalid target values"
    )

    return data


def make_ridge_frame(
    data,
    dynamic_cols,
    static_cols,
    use_history
):

    matrix = np.concatenate(
        [
            data["current"],
            data["static"]
        ],

        axis=1
    )

    columns = (
        dynamic_cols
        + static_cols
    )

    if use_history:

        history_columns = [

            f"lag{lag}_{column}"

            for lag in [3, 2, 1]

            for column in dynamic_cols
        ]

        matrix = np.concatenate(
            [
                matrix,

                data["history"].reshape(
                    len(matrix), -1
                )
            ],

            axis=1
        )

        columns = (
            columns + history_columns
        )

    frame = pd.DataFrame(
        matrix,
        columns=columns
    )

    for column in [
        "province",
        "season"
    ]:

        frame[column] = (
            data["categories"][column]
            .to_numpy()
        )

    return frame, columns


def main():

    print("=" * 70)
    print("PHASE 07B - LSTM AND GRU TRAINING")
    print("MATCHED TRAINING COHORT: 154 SAMPLES")
    print("TEST DATA REMAINS UNTOUCHED")
    print("=" * 70)


    # ========================================================
    # 1. VERIFY PHASE 07A
    # ========================================================

    print("\n[1/7] Verifying approved TFT datasets...")

    previous = load_json(
        PHASE07A / "summary.json"
    )

    require(
        previous["complete"] is True
        and previous["tft_smoke_test_pass"] is True,
        "Phase 07A incomplete"
    )

    require(
        previous["test_rows_loaded"] == 0,
        "Unexpected test access"
    )

    DATA = Path(
        previous["output_path"]
    )

    manifest = {

        item["name"]: item["sha256"]

        for item in load_json(
            PHASE07A / "output_manifest.json"
        )
    }

    for name in [
        "seasonal_panel_train.csv",
        "seasonal_panel_validation_context.csv",
        "train_window_manifest.csv",
        "validation_window_manifest.csv",
        "tft_data_config.json"
    ]:

        require(
            sha256_file(DATA / name)
            == manifest.get(name),
            f"SHA256 mismatch: {name}"
        )

        print(f"{name}: SHA256 PASS")

    config = load_json(
        DATA / "tft_data_config.json"
    )

    dynamic_cols = config[
        "time_varying_known_reals"
    ]

    static_cols = config[
        "static_reals"
    ]

    category_cols = config[
        "static_categoricals"
    ]

    require(
        TARGET not in (
            dynamic_cols
            + static_cols
            + category_cols
        ),
        "Target leakage in features"
    )

    train_panel = pd.read_csv(
        DATA / "seasonal_panel_train.csv",
        encoding="utf-8-sig"
    )

    context = pd.read_csv(
        DATA / "seasonal_panel_validation_context.csv",
        encoding="utf-8-sig"
    )

    train_manifest = pd.read_csv(
        DATA / "train_window_manifest.csv",
        encoding="utf-8-sig"
    )

    val_manifest = pd.read_csv(
        DATA / "validation_window_manifest.csv",
        encoding="utf-8-sig"
    )

    require(
        len(train_panel) == 220,
        "Training panel row mismatch"
    )

    require(
        len(context) == 264,
        "Context row mismatch"
    )

    require(
        set(train_panel["split"]) == {"train"},
        "Unexpected training panel split"
    )

    require(
        set(context["split"])
        == {"train", "validation"},
        "Unexpected context split"
    )

    require(
        set(train_manifest["split"])
        == {"train"}
        and set(val_manifest["split"])
        == {"validation"},
        "Invalid window splits"
    )

    require(
        train_manifest["sample_id"].is_unique
        and val_manifest["sample_id"].is_unique,
        "Duplicate target sample IDs"
    )

    require(
        len(train_manifest) == 154
        and len(val_manifest) == 44,
        "Invalid window counts"
    )


    # ========================================================
    # 2. BUILD MATCHED INPUT ARRAYS
    # ========================================================

    print("\n[2/7] Building shared model inputs...")

    train = make_arrays(
        train_panel,
        train_manifest,
        dynamic_cols,
        static_cols,
        category_cols
    )

    val = make_arrays(
        context,
        val_manifest,
        dynamic_cols,
        static_cols,
        category_cols
    )

    require(
        train["history"].shape
        == (154, 3, 18),
        "Training tensor shape mismatch"
    )

    require(
        val["history"].shape
        == (44, 3, 18),
        "Validation tensor shape mismatch"
    )

    require(
        set(train["meta"]["target_year"])
        == set(range(2013, 2020)),
        "Training target years mismatch"
    )

    require(
        set(val["meta"]["target_year"])
        == {2020, 2021},
        "Validation target years mismatch"
    )

    require(
        not (
            set(train["meta"]["sample_id"])
            & set(val["meta"]["sample_id"])
        ),
        "Training-validation overlap"
    )

    REPORT.mkdir(
        parents=True,
        exist_ok=False
    )

    MODELS.mkdir(
        parents=True,
        exist_ok=False
    )

    print(
        "Training history:",
        train["history"].shape
    )

    print(
        "Validation history:",
        val["history"].shape
    )

    print(
        "Current seasonal features:",
        train["current"].shape
    )

    print(
        "Static soil features:",
        train["static"].shape
    )

    results = []
    prediction_frames = []
    registry = []
    seed_results = []
    histories = []


    def record(
        name,
        prediction,
        history_used,
        quantile=False,
        training_targets=154
    ):

        if quantile:

            scores = quantile_metrics(
                val["target"],
                prediction
            )

            point = prediction[:, 1]

        else:

            scores = calculate_metrics(
                val["target"],
                prediction
            )

            point = prediction

        result = {
            "model": name,
            "training_targets":
                training_targets,
            "history_used":
                history_used,
            **scores
        }

        results.append(result)

        predicted = val[
            "meta"
        ].copy()

        predicted["actual_yield"] = (
            val["target"]
        )

        predicted["predicted_yield"] = (
            point
        )

        predicted["model"] = name

        if quantile:

            predicted["p10"] = (
                prediction[:, 0]
            )

            predicted["p50"] = (
                prediction[:, 1]
            )

            predicted["p90"] = (
                prediction[:, 2]
            )

        prediction_frames.append(
            predicted
        )

        print(
            f"{name}: "
            f"MAE={scores['mae']:.4f} | "
            f"RMSE={scores['rmse']:.4f} | "
            f"R2={scores['r2']:.4f}"
        )


    # ========================================================
    # 3. MATCHED HISTORICAL AND RIDGE BASELINES
    # ========================================================

    print("\n[3/7] Training matched-cohort baselines...")

    lookup = train["categories"].copy()

    lookup[TARGET] = train["target"]

    lookup = (
        lookup.groupby(
            category_cols,
            as_index=False
        )[TARGET]
        .mean()
    )

    grouped_prediction = (
        val["categories"].merge(
            lookup,
            on=category_cols,
            how="left",
            sort=False,
            validate="many_to_one"
        )[TARGET]
        .to_numpy(dtype=float)
    )

    require(
        np.isfinite(
            grouped_prediction
        ).all(),
        "Matched mean prediction failed"
    )

    save_csv(
        lookup,

        MODELS
        / "province_season_mean_matched.csv"
    )

    record(
        "ProvinceSeasonMean_matched",
        grouped_prediction,
        False
    )

    years = train[
        "meta"
    ]["target_year"].to_numpy()

    folds = [

        (
            np.flatnonzero(years < year),
            np.flatnonzero(years == year)
        )

        for year in CV_YEARS
    ]

    for use_history in [
        False,
        True
    ]:

        name = (
            "Ridge_history_matched"

            if use_history

            else "Ridge_current_matched"
        )

        X_train, numeric_columns = (
            make_ridge_frame(
                train,
                dynamic_cols,
                static_cols,
                use_history
            )
        )

        X_val, _ = make_ridge_frame(
            val,
            dynamic_cols,
            static_cols,
            use_history
        )

        preprocessor = ColumnTransformer(
            [

                (
                    "numeric",
                    StandardScaler(),
                    numeric_columns
                ),

                (
                    "categorical",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    ),
                    category_cols
                )
            ],

            remainder="drop"
        )

        pipeline = Pipeline([
            ("preprocess", preprocessor),
            ("regressor", Ridge())
        ])

        search = GridSearchCV(
            estimator=pipeline,

            param_grid={
                "regressor__alpha": [
                    0.1, 1.0, 10.0, 100.0
                ]
            },

            scoring="neg_mean_absolute_error",

            cv=folds,

            refit=True,

            n_jobs=1,

            error_score="raise"
        )

        search.fit(
            X_train,
            train["target"]
        )

        prediction = (
            search.best_estimator_
            .predict(X_val)
        )

        path = MODELS / f"{name}.joblib"

        joblib.dump(
            search.best_estimator_,
            path
        )

        registry.append({
            "model": name,
            "path": str(path),
            "sha256": sha256_file(path),
            "best_params":
                search.best_params_
        })

        save_csv(
            pd.DataFrame(
                search.cv_results_
            ),

            REPORT / f"{name}_cv.csv"
        )

        print(
            "Best parameters:",
            search.best_params_
        )

        record(
            name,
            prediction,
            use_history
        )


    # ========================================================
    # 4. FIT RECURRENT PREPROCESSORS ON TRAIN ONLY
    # ========================================================

    print("\n[4/7] Fitting training-only transformations...")

    dynamic_scaler = StandardScaler().fit(
        train_panel[
            dynamic_cols
        ].to_numpy(dtype=float)
    )

    static_scaler = StandardScaler().fit(
        train_panel[
            static_cols
        ].to_numpy(dtype=float)
    )

    category_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ).fit(
        train_panel[category_cols]
    )

    target_mean = float(
        train["target"].mean()
    )

    target_std = float(
        train["target"].std()
    )

    require(
        target_std > 0,
        "Constant training target"
    )


    def transform(data):

        n, steps, features = (
            data["history"].shape
        )

        history = (
            dynamic_scaler.transform(
                data["history"].reshape(
                    -1, features
                )
            ).reshape(
                n, steps, features
            )
        )

        current = dynamic_scaler.transform(
            data["current"]
        )

        static_numeric = (
            static_scaler.transform(
                data["static"]
            )
        )

        static_categories = (
            category_encoder.transform(
                data["categories"]
            )
        )

        static = np.concatenate(
            [
                static_numeric,
                static_categories
            ],

            axis=1
        )

        normalized_target = (
            data["target"] - target_mean
        ) / target_std

        return (

            torch.tensor(
                history,
                dtype=torch.float32
            ),

            torch.tensor(
                current,
                dtype=torch.float32
            ),

            torch.tensor(
                static,
                dtype=torch.float32
            ),

            torch.tensor(
                normalized_target,
                dtype=torch.float32
            )
        )


    train_tensors = transform(train)
    val_tensors = transform(val)

    dynamic_dim = (
        train_tensors[0].shape[-1]
    )

    static_dim = (
        train_tensors[2].shape[-1]
    )

    preprocessing_path = (
        MODELS
        / "recurrent_preprocessors.joblib"
    )

    joblib.dump({
        "dynamic_scaler":
            dynamic_scaler,

        "static_scaler":
            static_scaler,

        "category_encoder":
            category_encoder,

        "target_mean":
            target_mean,

        "target_std":
            target_std,

        "dynamic_columns":
            dynamic_cols,

        "static_columns":
            static_cols,

        "categorical_columns":
            category_cols

    }, preprocessing_path)

    print(
        "Dynamic tensor shape:",
        tuple(train_tensors[0].shape)
    )

    print(
        "Static encoded shape:",
        tuple(train_tensors[2].shape)
    )

    print(
        "Target scaler samples:",
        len(train["target"])
    )


    # ========================================================
    # 5. TRAIN LSTM AND GRU
    # ========================================================

    print("\n[5/7] Training recurrent models...")

    for kind in [
        "LSTM",
        "GRU"
    ]:

        seed_predictions = []

        for seed in SEEDS:

            print(
                f"\n===== {kind} | SEED {seed} ====="
            )

            set_seed(seed)

            start = time.perf_counter()

            model = RecurrentQuantileModel(
                kind=kind,
                dynamic_dim=dynamic_dim,
                static_dim=static_dim,
                hidden_size=HIDDEN,
                dropout=DROPOUT
            )

            optimizer = (
                torch.optim.AdamW(

                    model.parameters(),

                    lr=LEARNING_RATE,

                    weight_decay=WEIGHT_DECAY
                )
            )

            loader = DataLoader(
                TensorDataset(
                    *train_tensors
                ),

                batch_size=BATCH,

                shuffle=True,

                num_workers=0,

                generator=(
                    torch.Generator()
                    .manual_seed(seed)
                )
            )

            best_mae = float("inf")

            best_epoch = 0

            best_state = None

            waiting = 0

            parameter_count = sum(

                parameter.numel()

                for parameter
                in model.parameters()

                if parameter.requires_grad
            )

            for epoch in range(
                1,
                MAX_EPOCHS + 1
            ):

                model.train()

                total_loss = 0.0

                total_samples = 0

                for history, current, static, actual in loader:

                    optimizer.zero_grad(
                        set_to_none=True
                    )

                    prediction = model(
                        history,
                        current,
                        static
                    )

                    loss = pinball_loss(
                        prediction,
                        actual
                    )

                    require(
                        torch.isfinite(
                            loss
                        ).item(),
                        "Non-finite training loss"
                    )

                    loss.backward()

                    nn.utils.clip_grad_norm_(
                        model.parameters(),
                        1.0
                    )

                    optimizer.step()

                    total_loss += (
                        loss.item()
                        * len(actual)
                    )

                    total_samples += len(
                        actual
                    )

                model.eval()

                with torch.no_grad():

                    normalized_prediction = (
                        model(*val_tensors[:3])
                    )

                    quantile_prediction = (
                        normalized_prediction
                        .cpu()
                        .numpy()

                        * target_std

                        + target_mean
                    )

                score = quantile_metrics(
                    val["target"],
                    quantile_prediction
                )

                mae = score["mae"]

                histories.append({
                    "model": kind,
                    "seed": seed,
                    "epoch": epoch,

                    "train_pinball_normalized":
                        total_loss
                        / total_samples,

                    "validation_mae":
                        mae,

                    "validation_pinball":
                        score["pinball_loss"]
                })

                if (
                    mae
                    < best_mae - MIN_DELTA
                ):

                    best_mae = mae

                    best_epoch = epoch

                    best_state = copy.deepcopy(
                        model.state_dict()
                    )

                    waiting = 0

                else:

                    waiting += 1

                if (
                    epoch == 1
                    or epoch % 10 == 0
                ):

                    print(
                        f"Epoch {epoch:03d} | "
                        f"loss={total_loss / total_samples:.4f} | "
                        f"val_mae={mae:.4f}"
                    )

                if waiting >= PATIENCE:

                    print(
                        f"Early stopping: "
                        f"epoch {epoch}"
                    )

                    break

            require(
                best_state is not None,
                "No valid recurrent checkpoint"
            )

            model.load_state_dict(
                best_state
            )

            model.eval()

            with torch.no_grad():

                prediction = (
                    model(
                        *val_tensors[:3]
                    ).cpu().numpy()

                    * target_std

                    + target_mean
                )

            path = (
                MODELS
                / f"{kind}_seed{seed}.pt"
            )

            torch.save(
                best_state,
                path
            )

            reloaded = RecurrentQuantileModel(
                kind=kind,
                dynamic_dim=dynamic_dim,
                static_dim=static_dim,
                hidden_size=HIDDEN,
                dropout=DROPOUT
            )

            reloaded.load_state_dict(
                torch.load(
                    path,
                    map_location="cpu",
                    weights_only=True
                )
            )

            reloaded.eval()

            with torch.no_grad():

                reproduced = (
                    reloaded(
                        *val_tensors[:3]
                    ).cpu().numpy()

                    * target_std

                    + target_mean
                )

            require(
                np.allclose(
                    reproduced,
                    prediction,
                    atol=1e-6,
                    rtol=0
                ),
                "Checkpoint reproduction failed"
            )

            score = quantile_metrics(
                val["target"],
                prediction
            )

            seed_predictions.append(
                prediction
            )

            seed_results.append({
                "model": kind,
                "seed": seed,
                "parameters":
                    parameter_count,
                "best_epoch":
                    best_epoch,
                "epochs_completed":
                    epoch,
                "training_seconds":
                    time.perf_counter() - start,
                **score
            })

            registry.append({
                "model": kind,
                "seed": seed,
                "path": str(path),
                "sha256": sha256_file(path),
                "reload_verified": True
            })

            seed_frame = val["meta"].copy()

            seed_frame["actual_yield"] = (
                val["target"]
            )

            seed_frame["p10"] = (
                prediction[:, 0]
            )

            seed_frame["p50"] = (
                prediction[:, 1]
            )

            seed_frame["p90"] = (
                prediction[:, 2]
            )

            save_csv(
                seed_frame,

                REPORT
                / f"{kind}_seed{seed}_predictions.csv"
            )

            print(
                f"Best epoch: {best_epoch} | "
                f"MAE={score['mae']:.4f} | "
                f"R2={score['r2']:.4f}"
            )

        ensemble_prediction = np.mean(
            seed_predictions,
            axis=0
        )

        record(
            f"{kind}_ensemble",

            ensemble_prediction,

            True,

            quantile=True
        )


    # ========================================================
    # 6. COMPARE VALIDATION RESULTS
    # ========================================================

    print("\n[6/7] Comparing validation results...")

    old = load_json(
        PHASE06 / "summary.json"
    )

    results.append({
        "model": "Ridge_full_original",

        "training_targets": 220,

        "history_used": False,

        "mae":
            old["best_validation_mae"],

        "rmse":
            old["best_validation_rmse"],

        "r2":
            old["best_validation_r2"],

        "mape_pct":
            old["best_validation_mape_pct"]
    })

    ranking = (
        pd.DataFrame(results)
        .sort_values("mae")
        .reset_index(drop=True)
    )

    seed_table = pd.DataFrame(
        seed_results
    )

    history_table = pd.DataFrame(
        histories
    )

    seed_summary = (
        seed_table.groupby("model")
        ["mae"]
        .agg([
            "count",
            "mean",
            "std",
            "min",
            "max"
        ])
        .reset_index()
    )

    save_csv(
        ranking,
        REPORT / "validation_comparison.csv"
    )

    save_csv(
        seed_table,
        REPORT / "seed_metrics.csv"
    )

    save_csv(
        seed_summary,
        REPORT / "seed_stability.csv"
    )

    save_csv(
        history_table,
        REPORT / "training_history.csv"
    )

    save_csv(
        pd.concat(
            prediction_frames,
            ignore_index=True
        ),

        REPORT / "validation_predictions.csv"
    )

    print("\nVALIDATION COMPARISON:")

    print(
        ranking[
            [
                "model",
                "training_targets",
                "mae",
                "rmse",
                "r2",
                "mape_pct",
                "coverage_p10_p90_pct"
            ]
        ].round(4)
        .to_string(index=False)
    )

    print("\nSEED STABILITY:")

    print(
        seed_summary.round(4)
        .to_string(index=False)
    )


    # ========================================================
    # 7. SAVE FINAL REPORT
    # ========================================================

    print("\n[7/7] Exporting reports...")

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    plot_data = ranking.sort_values(
        "mae",
        ascending=False
    )

    ax.barh(
        plot_data["model"],
        plot_data["mae"],
        color="#278554"
    )

    ax.set_xlabel(
        "Validation MAE (ton/ha)"
    )

    ax.set_title(
        "Matched Cohort Model Comparison"
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(
        REPORT / "01_validation_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    for kind in [
        "LSTM",
        "GRU"
    ]:

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        for seed in SEEDS:

            subset = history_table[
                (history_table["model"] == kind)
                &
                (history_table["seed"] == seed)
            ]

            ax.plot(
                subset["epoch"],
                subset["validation_mae"],
                label=f"Seed {seed}"
            )

        ax.set_title(
            f"{kind} Validation Learning Curves"
        )

        ax.set_xlabel("Epoch")

        ax.set_ylabel(
            "Validation MAE (ton/ha)"
        )

        ax.legend()

        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            REPORT
            / f"{kind}_learning_curves.png",

            dpi=200,

            bbox_inches="tight"
        )

        plt.close(fig)

    save_json(
        registry,

        REPORT / "model_registry.json"
    )

    save_json({

        "dynamic_dim": dynamic_dim,

        "static_encoded_dim": static_dim,

        "hidden_size": HIDDEN,

        "dropout": DROPOUT,

        "layers": 1,

        "seeds": SEEDS,

        "quantiles": QUANTILES,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "batch_size": BATCH,

        "max_epochs": MAX_EPOCHS,

        "patience": PATIENCE,

        "min_delta": MIN_DELTA,

        "checkpoint_selection":
            "Validation P50 MAE",

        "ensemble_rule":
            "Arithmetic mean of all three seeds",

        "preprocessor_path":
            str(preprocessing_path),

        "source_phase07a":
            str(PHASE07A)

    }, MODELS / "recurrent_config.json")

    best_matched = ranking[
        ranking["training_targets"] == 154
    ].iloc[0]

    lstm_result = ranking.loc[
        ranking["model"] == "LSTM_ensemble"
    ].iloc[0]

    gru_result = ranking.loc[
        ranking["model"] == "GRU_ensemble"
    ].iloc[0]

    summary = {
        "phase": "07B_RECURRENT_TRAINING",

        "training_windows": 154,

        "validation_windows": 44,

        "test_samples_loaded": 0,

        "matched_baselines": 3,

        "recurrent_architectures": 2,

        "recurrent_training_runs": 6,

        "seeds": SEEDS,

        "target_normalizer_samples": 154,

        "encoder_length": 3,

        "prediction_length": 1,

        "lstm_ensemble_mae":
            float(lstm_result["mae"]),

        "lstm_ensemble_rmse":
            float(lstm_result["rmse"]),

        "lstm_ensemble_r2":
            float(lstm_result["r2"]),

        "lstm_interval_coverage_pct":
            float(
                lstm_result[
                    "coverage_p10_p90_pct"
                ]
            ),

        "gru_ensemble_mae":
            float(gru_result["mae"]),

        "gru_ensemble_rmse":
            float(gru_result["rmse"]),

        "gru_ensemble_r2":
            float(gru_result["r2"]),

        "gru_interval_coverage_pct":
            float(
                gru_result[
                    "coverage_p10_p90_pct"
                ]
            ),

        "best_matched_model":
            str(best_matched["model"]),

        "best_matched_mae":
            float(best_matched["mae"]),

        "original_ridge_mae":
            float(
                old["best_validation_mae"]
            ),

        "checkpoint_reproduction_pass":
            True,

        "same_supervised_cohort_verified":
            True,

        "test_evaluated":
            False,

        "complete":
            True,

        "models_path":
            str(MODELS),

        "report_path":
            str(REPORT)
    }

    save_json(
        summary,

        REPORT / "summary.json"
    )

    print("\n" + "=" * 70)

    print("FINAL RECURRENT MODEL SUMMARY")

    print("=" * 70)

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        )
    )

    print("\nSTATUS: LSTM AND GRU TRAINING PASS")

    print("TEST DATA REMAINS UNTOUCHED")

    print("=" * 70)


if __name__ == "__main__":

    main()
