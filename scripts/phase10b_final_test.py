import ast
import sys
import json
import inspect
import hashlib
import argparse

from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FREEZE = (
    ROOT / "reports" / "phase10a"
    / "20261218_085221_623659"
)

DATA = (
    ROOT / "data" / "processed"
    / "20261218_075710_601516"
)

DL_DATA = (
    ROOT / "data" / "deep_learning"
    / "20261218_081452_149796"
)

R06 = (
    ROOT / "reports" / "phase06"
    / "20261218_080327_765220"
)

R07B = (
    ROOT / "reports" / "phase07b"
    / "20261218_081937_380145"
)

M07B = (
    ROOT / "models" / "phase07b"
    / "20261218_081937_380145"
)

R08A = (
    ROOT / "reports" / "phase08a"
    / "20261218_082237_729154"
)

R08B = (
    ROOT / "reports" / "phase08b"
    / "20261218_082750_842860"
)

R09B = (
    ROOT / "reports" / "phase09b"
    / "20261218_084246_485153"
)

TARGET = "yield_ton_ha"

META = [
    "sample_id",
    "province",
    "season",
    "year"
]

QUANTILES = [0.1, 0.5, 0.9]


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def write_json(path, value):

    Path(path).write_text(
        json.dumps(
            value,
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
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def verify_frozen():

    manifest = read_json(
        FREEZE / "frozen_artifacts.json"
    )

    for entry in manifest:

        file = Path(entry["path"])

        require(
            file.is_file(),
            f"Frozen file missing: {file}"
        )

        require(
            sha256(file) == entry["sha256"],
            f"Frozen artifact changed: {file}"
        )

    print(
        f"Frozen artifacts verified: {len(manifest)}"
    )


# ============================================================
# METRICS
# ============================================================

def metrics(frame):

    y = frame[TARGET].to_numpy(
        dtype=np.float64
    )

    p = frame["p50"].to_numpy(
        dtype=np.float64
    )

    require(
        np.isfinite(p).all(),
        "Non-finite prediction."
    )

    result = {
        "mae": float(
            mean_absolute_error(y, p)
        ),
        "rmse": float(
            np.sqrt(
                mean_squared_error(y, p)
            )
        ),
        "r2": float(
            r2_score(y, p)
        ),
        "mape_pct": float(
            np.abs(
                (y - p) / y
            ).mean() * 100.0
        ),
        "bias": float(
            (p - y).mean()
        ),
        "pinball_loss": None,
        "coverage_p10_p90_pct": None,
        "mean_interval_width": None,
        "quantile_crossings": None,
        "inverted_intervals": None
    }

    if (
        frame["p10"].notna().all()
        and frame["p90"].notna().all()
    ):

        quantiles = frame[
            ["p10", "p50", "p90"]
        ].to_numpy(dtype=np.float64)

        q = np.asarray(
            QUANTILES
        )[None, :]

        error = (
            y[:, None] - quantiles
        )

        crossing = (
            (quantiles[:, 0] > quantiles[:, 1])
            |
            (quantiles[:, 1] > quantiles[:, 2])
        )

        inverted = (
            quantiles[:, 0] > quantiles[:, 2]
        )

        result.update({
            "pinball_loss": float(
                np.maximum(
                    q * error,
                    (q - 1.0) * error
                ).mean()
            ),
            "coverage_p10_p90_pct": float(
                np.mean(
                    (y >= quantiles[:, 0])
                    &
                    (y <= quantiles[:, 2])
                ) * 100.0
            ),
            "mean_interval_width": (
                float(
                    np.mean(
                        quantiles[:, 2]
                        - quantiles[:, 0]
                    )
                )
                if not inverted.any()
                else None
            ),
            "quantile_crossings": int(
                crossing.sum()
            ),
            "inverted_intervals": int(
                inverted.sum()
            )
        })

    return result


def make_prediction(
    target_frame,
    prediction,
    name,
    training_targets
):

    result = target_frame[
        META + [TARGET]
    ].reset_index(drop=True).copy()

    pred = np.asarray(
        prediction,
        dtype=np.float64
    )

    if pred.ndim == 1:

        require(
            len(pred) == len(result),
            "Prediction length mismatch."
        )

        result["p10"] = np.nan
        result["p50"] = pred
        result["p90"] = np.nan

    elif (
        pred.ndim == 2
        and pred.shape == (len(result), 3)
    ):

        result[
            ["p10", "p50", "p90"]
        ] = pred

    else:

        raise RuntimeError(
            f"Invalid prediction shape: {pred.shape}"
        )

    require(
        result["p50"].notna().all(),
        "Missing point predictions."
    )

    result["model"] = name

    result["training_targets"] = (
        training_targets
    )

    result["error"] = (
        result["p50"] - result[TARGET]
    )

    result["absolute_error"] = (
        result["error"].abs()
    )

    return result


# ============================================================
# REUSE ORIGINAL INFERENCE FUNCTIONS WITHOUT RUNNING TRAINING
# ============================================================

def extract_definition(
    path,
    name,
    namespace
):

    source = Path(path).read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    definitions = [
        node for node in ast.walk(tree)
        if isinstance(
            node,
            (ast.FunctionDef, ast.ClassDef)
        )
        and node.name == name
    ]

    require(
        len(definitions) == 1,
        f"Cannot uniquely locate {name}"
    )

    node = definitions[0]

    module = ast.Module(
        body=[node],
        type_ignores=[]
    )

    ast.fix_missing_locations(module)

    exec(
        compile(
            module,
            str(path),
            "exec"
        ),
        namespace
    )

    return namespace[name]


def call_with_names(
    function,
    resolver
):

    arguments = {}

    for parameter in (
        inspect.signature(function)
        .parameters.values()
    ):

        if parameter.kind in [
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD
        ]:

            continue

        value = resolver(parameter.name)

        if value is not None:

            arguments[
                parameter.name
            ] = value

        elif (
            parameter.default
            is inspect.Parameter.empty
        ):

            raise RuntimeError(
                f"Unknown parameter "
                f"{parameter.name} "
                f"in {function.__name__}"
            )

    return function(**arguments)


# ============================================================
# MACHINE LEARNING
# ============================================================

def evaluate_ml(target_frame):

    import sklearn
    import xgboost

    protocol = read_json(
        R06 / "experiment_protocol.json"
    )

    expected_versions = protocol[
        "python_model_frameworks"
    ]

    versions = {
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__
    }

    require(
        versions == expected_versions,
        f"ML environment mismatch: {versions}"
    )

    print("ML library versions: PASS")

    registry = read_json(
        R06 / "model_registry.json"
    )

    require(
        len(registry) == 11,
        "Unexpected ML registry size"
    )

    source = (
        ROOT / "scripts"
        / "phase06_train_ml_baselines.py"
    )

    namespace = {
        "np": np,
        "pd": pd,
        "TARGET": TARGET,
        "require": require
    }

    mean_function = extract_definition(
        source,
        "predict_mean_baseline",
        namespace
    )

    results = []

    inputs = target_frame.drop(
        columns=[TARGET]
    )

    for entry in registry:

        name = entry["model"]
        feature_set = entry["feature_set"]

        path = Path(entry["path"])

        require(
            sha256(path) == entry["sha256"],
            f"ML checkpoint changed: {path}"
        )

        if name in [
            "GlobalMean",
            "SeasonMean",
            "ProvinceSeasonMean"
        ]:

            artifact = read_json(path)

            # PHASE10B_BASELINE_FIX

            expected_groups = {
                "GlobalMean": [],
                "SeasonMean": ["season"],
                "ProvinceSeasonMean": ["province", "season"]
            }

            group_columns = artifact["group_columns"]

            require(
                artifact["model"] == name,
                "Baseline model name mismatch"
            )

            require(
                group_columns == expected_groups[name],
                "Baseline group columns mismatch"
            )

            require(
                artifact["fit_years"] == [2010, 2019],
                "Unexpected baseline training period"
            )

            global_mean = float(artifact["global_mean"])

            table = None

            if group_columns:

                table = pd.DataFrame(
                    artifact["group_means"],
                    columns=group_columns + ["group_mean"]
                )

                require(
                    not table.empty,
                    "Missing baseline group means"
                )

                require(
                    not table.duplicated(group_columns).any(),
                    "Duplicate baseline group keys"
                )

                require(
                    not table.isna().any().any(),
                    "Missing baseline group values"
                )

            prediction = mean_function(
                frame=inputs.copy(),
                group_columns=group_columns,
                global_mean=global_mean,
                table=table
            )

            label = name

        else:

            model = joblib.load(path)

            features = entry[
                "input_features"
            ]

            require(
                TARGET not in features,
                "Target in ML feature list"
            )

            prediction = model.predict(
                inputs[features]
            )

            label = (
                f"{name}_{feature_set}"
            )

        results.append(
            make_prediction(
                target_frame,
                prediction,
                label,
                220
            )
        )

        print(f"{label}: prediction PASS")

    return results


# ============================================================
# BUILD DEEP LEARNING EVALUATION PANEL
# ============================================================

def prepare_dl_context(target_frame):

    train_panel = read_csv(
        DL_DATA /
        "seasonal_panel_train.csv"
    )

    context = read_csv(
        DL_DATA /
        "seasonal_panel_validation_context.csv"
    )

    train_manifest = read_csv(
        DL_DATA /
        "train_window_manifest.csv"
    )

    data_config = read_json(
        DL_DATA /
        "tft_data_config.json"
    )

    categories = list(
        data_config["static_categoricals"]
    )

    static = list(
        data_config["static_reals"]
    )

    dynamic = list(
        data_config["time_varying_known_reals"]
    )

    required = list(
        dict.fromkeys(
            META
            + ["time_idx", TARGET]
            + categories
            + static
            + dynamic
        )
    )

    train_panel = train_panel[
        required
    ].copy()

    context = context[
        required
    ].copy()

    evaluation = target_frame.copy()

    evaluation["time_idx"] = (
        evaluation["year"] - 2010
    )

    first_year = int(
        evaluation["year"].min()
    )

    evaluation = evaluation[
        required
    ].copy()

    context = context.loc[
        context["year"] < first_year
    ].copy()

    # Keep actual targets outside model input.
    # Placeholder is positive and estimated from training only.

    placeholder = float(
        train_panel[TARGET].mean()
    )

    evaluation[TARGET] = placeholder

    panel = pd.concat(
        [context, evaluation],
        ignore_index=True
    )

    # Remove real historical validation targets as well.
    # No prior Test yield is available to the model.

    panel.loc[
        panel["year"] >= 2020,
        TARGET
    ] = placeholder

    require(
        not panel.duplicated(
            ["province", "season", "year"]
        ).any(),
        "Duplicate deep learning panel keys."
    )

    manifest = target_frame[
        META
    ].copy()

    manifest["target_year"] = (
        manifest["year"]
    )

    manifest["encoder_start_year"] = (
        manifest["year"] - 3
    )

    manifest["encoder_end_year"] = (
        manifest["year"] - 1
    )

    manifest["split"] = (
        "validation"
        if first_year == 2020
        else "test"
    )

    return (
        train_panel,
        panel,
        train_manifest,
        manifest,
        categories,
        static,
        dynamic
    )


# ============================================================
# MATCHED BASELINES AND RECURRENT MODELS
# ============================================================

def evaluate_recurrent(
    target_frame,
    context
):

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    (
        train_panel,
        panel,
        train_manifest,
        manifest,
        categories,
        static,
        dynamic
    ) = context

    source = (
        ROOT / "scripts"
        / "phase07b_train_recurrent.py"
    )

    namespace = {
        "np": np,
        "pd": pd,
        "torch": torch,
        "nn": nn,
        "F": F,
        "TARGET": TARGET,
        "require": require,
        "DYNAMIC_COLS": dynamic,
        "STATIC_COLS": static,
        "CATEGORY_COLS": categories
    }

    make_arrays = extract_definition(
        source,
        "make_arrays",
        namespace
    )

    make_ridge_frame = extract_definition(
        source,
        "make_ridge_frame",
        namespace
    )

    ModelClass = extract_definition(
        source,
        "RecurrentQuantileModel",
        namespace
    )

    data = make_arrays(
        panel,
        manifest,
        dynamic,
        static,
        categories
    )

    require(
        data["history"].shape
        == (len(manifest), 3, 18),
        "History shape mismatch"
    )

    preprocessors = joblib.load(
        M07B /
        "recurrent_preprocessors.joblib"
    )

    config = read_json(
        M07B / "recurrent_config.json"
    )

    require(
        preprocessors["dynamic_columns"]
        == dynamic,
        "Recurrent dynamic column mismatch"
    )

    require(
        preprocessors["static_columns"]
        == static,
        "Recurrent static column mismatch"
    )

    require(
        preprocessors["categorical_columns"]
        == categories,
        "Recurrent category column mismatch"
    )

    registry = read_json(
        R07B / "model_registry.json"
    )

    results = []

    # Deterministic matched-cohort historical mean.
    # Reconstruct from the same frozen 154 training labels.

    eligible = train_panel.loc[
        train_panel["sample_id"].isin(
            train_manifest["sample_id"]
        )
    ]

    require(
        len(eligible) == 154,
        "Matched historical mean cohort mismatch."
    )

    group_means = eligible.groupby(
        ["province", "season"]
    )[TARGET].mean()

    mean_prediction = []

    for row in target_frame.itertuples():

        mean_prediction.append(
            float(
                group_means.loc[
                    (
                        row.province,
                        row.season
                    )
                ]
            )
        )

    results.append(
        make_prediction(
            target_frame,
            mean_prediction,
            "ProvinceSeasonMean_matched",
            154
        )
    )

    print(
        "ProvinceSeasonMean_matched: prediction PASS"
    )

    for entry in registry:

        name = entry["model"]

        if not name.startswith("Ridge_"):
            continue

        model_path = Path(
            entry["path"]
        )

        require(
            sha256(model_path) == entry["sha256"],
            f"Matched Ridge checksum mismatch: {name}"
        )

        model = joblib.load(model_path)

        include_history = (
            "history" in name
        )

        def resolver(key):

            key = key.lower()

            if key in [
                "data",
                "arrays",
                "dataset"
            ]:

                return data

            if "dynamic" in key:

                return dynamic

            if "static" in key:

                return static

            if (
                "categor" in key
                or "category" in key
            ):

                return categories

            if "history" in key:

                return include_history

            return None

        frame = call_with_names(
            make_ridge_frame,
            resolver
        )[0]  # PHASE10B_RIDGE_FIX

        features = list(
            model.feature_names_in_
        )

        require(
            TARGET not in features,
            "Target in matched Ridge inputs."
        )

        prediction = model.predict(
            frame[features]
        )

        results.append(
            make_prediction(
                target_frame,
                prediction,
                name,
                154
            )
        )

        print(f"{name}: prediction PASS")

    # Use the already fitted transformers.

    dynamic_scaler = preprocessors[
        "dynamic_scaler"
    ]

    static_scaler = preprocessors[
        "static_scaler"
    ]

    category_encoder = preprocessors[
        "category_encoder"
    ]

    history = dynamic_scaler.transform(
        data["history"].reshape(-1, 18)
    ).reshape(
        len(manifest), 3, 18
    )

    current = dynamic_scaler.transform(
        data["current"]
    )

    static_numeric = static_scaler.transform(
        data["static"]
    )

    category_values = category_encoder.transform(
        data["categories"]
    )

    if hasattr(
        category_values,
        "toarray"
    ):

        category_values = (
            category_values.toarray()
        )

    static_encoded = np.concatenate(
        [
            static_numeric,
            category_values
        ],
        axis=1
    )

    require(
        static_encoded.shape
        == (len(manifest), 19),
        "Static inputs mismatch"
    )

    h = torch.tensor(
        history,
        dtype=torch.float32
    )

    c = torch.tensor(
        current,
        dtype=torch.float32
    )

    s = torch.tensor(
        static_encoded,
        dtype=torch.float32
    )

    for architecture in [
        "LSTM",
        "GRU"
    ]:

        entries = sorted(
            [
                entry for entry in registry
                if entry["model"] == architecture
            ],
            key=lambda entry: entry["seed"]
        )

        require(
            [entry["seed"] for entry in entries]
            == [42, 43, 44],
            "Recurrent ensemble seeds mismatch"
        )

        outputs = []

        for entry in entries:

            path = Path(entry["path"])

            require(
                sha256(path) == entry["sha256"],
                "Recurrent checkpoint mismatch"
            )

            model = ModelClass(
                kind=architecture,
                dynamic_dim=config["dynamic_dim"],
                static_dim=config["static_encoded_dim"],
                hidden_size=config["hidden_size"],
                dropout=config["dropout"]
            )

            model.load_state_dict(
                torch.load(
                    path,
                    map_location="cpu",
                    weights_only=True
                )
            )

            model.eval()

            with torch.no_grad():

                predictions = []

                for start in range(
                    0, len(h), 16
                ):

                    pred = model(
                        h[start:start + 16],
                        c[start:start + 16],
                        s[start:start + 16]
                    )

                    predictions.append(
                        pred.cpu().numpy()
                    )

                prediction = np.concatenate(
                    predictions,
                    axis=0
                )

                prediction = (
                    prediction
                    * preprocessors["target_std"]
                    + preprocessors["target_mean"]
                )

            outputs.append(
                prediction
            )

        averaged = np.mean(
            np.stack(outputs).astype(
                np.float64
            ),
            axis=0
        )

        name = architecture + "_ensemble"

        results.append(
            make_prediction(
                target_frame,
                averaged,
                name,
                154
            )
        )

        print(f"{name}: prediction PASS")

    return results


# ============================================================
# TFT INFERENCE
# ============================================================

def evaluate_tft(
    target_frame,
    context,
    base
):

    import torch

    from pytorch_forecasting import (
        TimeSeriesDataSet
    )

    (
        train_panel,
        panel,
        train_manifest,
        manifest,
        categories,
        static,
        dynamic
    ) = context

    full_registry = read_json(
        R08A / "model_registry.json"
    )

    full_protocol = read_json(
        R08A / "experiment_protocol.json"
    )

    regularized_registry = read_json(
        R08B / "final_model_registry.json"
    )

    entries = [
        (
            "TFT_Full",
            full_registry,
            full_protocol["model_config"]
        ),
        (
            "TFT_Regularized",
            regularized_registry,
            regularized_registry["model_config"]
        )
    ]

    for name in [
        "TFT_No_Weather",
        "TFT_No_Soil",
        "TFT_No_Cultivation"
    ]:

        registry = read_json(
            R09B / name / "model_registry.json"
        )

        entries.append((
            name,
            registry,
            registry["model_config"]
        ))

    results = []

    for name, registry, config in entries:

        print(f"\nEvaluating: {name}")

        params_path = Path(
            registry["dataset_parameters"]
        )

        require(
            sha256(params_path)
            == registry["dataset_parameters_sha256"],
            "TFT dataset parameters changed"
        )

        parameters = joblib.load(
            params_path
        )

        training = TimeSeriesDataSet.from_parameters(
            parameters,
            train_panel,
            predict=False,
            stop_randomization=True
        )

        evaluation = TimeSeriesDataSet.from_parameters(
            parameters,
            panel,
            min_prediction_idx=(
                int(manifest["target_year"].min())
                - 2010
            ),
            predict=False,
            stop_randomization=True
        )

        base.verify_windows(
            training,
            train_manifest,
            name + " training"
        )

        base.verify_windows(
            evaluation,
            manifest,
            name + " evaluation"
        )

        require(
            TARGET not in training.reals,
            "Target in TFT input variables."
        )

        loader = evaluation.to_dataloader(
            train=False,
            batch_size=16,
            num_workers=0,
            drop_last=False
        )

        base.TFT_CONFIG.clear()

        base.TFT_CONFIG.update(
            config
        )

        arrays = []

        models = sorted(
            registry["models"],
            key=lambda entry: entry["seed"]
        )

        require(
            [entry["seed"] for entry in models]
            == [42, 43, 44],
            "TFT seed registry mismatch"
        )

        for entry in models:

            path = Path(
                entry["checkpoint"]
            )

            require(
                sha256(path)
                == entry["checkpoint_sha256"],
                "TFT checkpoint changed"
            )

            model = base.make_model(
                training
            )

            model.load_state_dict(
                torch.load(
                    path,
                    map_location="cpu",
                    weights_only=True
                )
            )

            predicted = base.predict_dataset(
                model,
                evaluation,
                loader,
                panel,
                manifest
            )

            require(
                np.array_equal(
                    predicted["sample_id"],
                    target_frame["sample_id"]
                ),
                "TFT prediction ordering mismatch"
            )

            arrays.append(
                predicted[
                    ["p10", "p50", "p90"]
                ].to_numpy(dtype=np.float64)
            )

        averaged = np.mean(
            np.stack(arrays),
            axis=0
        )

        results.append(
            make_prediction(
                target_frame,
                averaged,
                name,
                154
            )
        )

        print(f"{name}: prediction PASS")

    return results


# ============================================================
# VALIDATION REPRODUCTION
# ============================================================

def expected_validation_mae():

    expected = {}

    original = read_csv(
        R06 / "validation_metrics.csv"
    )

    for row in original.itertuples():

        if row.model in [
            "GlobalMean",
            "SeasonMean",
            "ProvinceSeasonMean"
        ]:

            name = row.model

        else:

            name = (
                f"{row.model}_{row.feature_set}"
            )

        expected[name] = float(
            row.validation_mae
        )

    matched = read_csv(
        R07B / "validation_comparison.csv"
    )

    for row in matched.itertuples():

        if row.model != "Ridge_full_original":

            expected[row.model] = float(
                row.mae
            )

    expected["TFT_Full"] = read_json(
        R08A / "summary.json"
    )["tft_ensemble"]["mae"]

    expected["TFT_Regularized"] = read_json(
        R08B / "summary.json"
    )["selected_tft_mae"]

    ablation = read_json(
        R09B / "summary.json"
    )

    for entry in ablation[
        "ablation_results"
    ]:

        expected[entry["model"]] = (
            entry["mae"]
        )

    return expected


def load_cohort(split):

    filename = (
        f"tabular_{split}.csv"
    )

    path = DATA / filename

    references = read_json(
        FREEZE /
        "dataset_references.json"
    )

    matched = [
        item for item in references
        if Path(item["path"]).name == filename
    ]

    require(
        len(matched) == 1,
        "Dataset reference missing."
    )

    require(
        sha256(path)
        == matched[0]["expected_sha256"],
        "Dataset SHA256 mismatch."
    )

    frame = read_csv(path)

    frame = frame.sort_values(
        META[0]
    ).reset_index(drop=True)

    years = (
        [2020, 2021]
        if split == "validation"
        else [2022, 2023, 2024]
    )

    require(
        len(frame)
        == (44 if split == "validation" else 66),
        "Unexpected evaluation sample count"
    )

    require(
        sorted(frame["year"].unique())
        == years,
        "Evaluation years mismatch."
    )

    require(
        frame["sample_id"].is_unique,
        "Duplicate sample IDs."
    )

    require(
        frame["province"].nunique() == 11,
        "Unexpected province count."
    )

    require(
        frame["season"].nunique() == 2,
        "Unexpected season count."
    )

    require(
        frame.groupby(
            ["province", "season", "year"]
        ).size().eq(1).all(),
        "Duplicate evaluation panel keys."
    )

    return frame


def worker(family, split, output):

    verify_frozen()

    if split == "test":

        for name in ["ml", "dl"]:

            audit = read_json(
                output /
                f"validation_{name}_audit.json"
            )

            require(
                audit["complete"],
                "Validation replay not approved."
            )

    print(
        f"\nEVALUATION: {family} | {split}"
    )

    target_frame = load_cohort(split)

    if family == "ml":

        results = evaluate_ml(
            target_frame
        )

    else:

        import phase08a_train_tft as base

        context = prepare_dl_context(
            target_frame
        )

        results = evaluate_recurrent(
            target_frame,
            context
        )

        results.extend(
            evaluate_tft(
                target_frame,
                context,
                base
            )
        )

    expected_count = (
        11 if family == "ml" else 10
    )

    require(
        len(results) == expected_count,
        "Unexpected model count."
    )

    combined = pd.concat(
        results,
        ignore_index=True
    )

    combined.to_csv(
        output /
        f"{split}_{family}_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    calculated = []

    for result in results:

        name = result["model"].iloc[0]

        row = {
            "model": name,
            "training_targets": int(
                result["training_targets"].iloc[0]
            ),
            "evaluation_targets": len(result),
            **metrics(result)
        }

        if split == "validation":

            expected = expected_validation_mae()

            require(
                name in expected,
                f"No validation reference: {name}"
            )

            difference = abs(
                row["mae"] - expected[name]
            )

            row["expected_validation_mae"] = (
                expected[name]
            )

            row["mae_reproduction_difference"] = (
                difference
            )

            require(
                difference <= 1e-5,
                f"Validation replay failed: {name} "
                f"| expected={expected[name]} "
                f"| reproduced={row['mae']}"
            )

        calculated.append(row)

        print(
            f"{name:28s} | "
            f"MAE={row['mae']:.6f}"
        )

    pd.DataFrame(calculated).to_csv(
        output /
        f"{split}_{family}_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    write_json(
        output /
        f"{split}_{family}_audit.json",
        {
            "family": family,
            "split": split,
            "models_evaluated": len(results),
            "samples_per_model": len(target_frame),
            "complete": True
        }
    )


# ============================================================
# FINAL REPORT
# ============================================================

def create_report(output):

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    verify_frozen()

    protocol = read_json(
        FREEZE /
        "evaluation_protocol.json"
    )

    for family in ["ml", "dl"]:

        audit = read_json(
            output /
            f"test_{family}_audit.json"
        )

        require(
            audit["complete"],
            "Incomplete test evaluation."
        )

    combined = pd.concat(
        [
            read_csv(
                output /
                "test_ml_predictions.csv"
            ),
            read_csv(
                output /
                "test_dl_predictions.csv"
            )
        ],
        ignore_index=True
    )

    require(
        set(combined["model"])
        == set(protocol["expected_models"]),
        "Frozen model list mismatch."
    )

    require(
        len(combined) == 21 * 66,
        "Unexpected prediction count."
    )

    require(
        not combined.duplicated(
            ["model", "sample_id"]
        ).any(),
        "Duplicated model predictions."
    )

    # PHASE10B_NUMERICAL_FIX

    target_groups = combined.groupby(
        "sample_id"
    )[TARGET]

    target_spread = (
        target_groups.max()
        - target_groups.min()
    )

    require(
        combined[TARGET].notna().all()
        and np.isfinite(
            combined[TARGET].to_numpy(dtype=float)
        ).all()
        and len(target_spread) == 66
        and target_groups.size().eq(21).all()
        and target_spread.le(1e-12).all(),
        "Actual target mismatch beyond numerical tolerance."
    )

    print(
        "Actual target consistency: PASS | "
        f"maximum spread={target_spread.max():.15e}"
    )

    rows = []

    for name, group in combined.groupby(
        "model"
    ):

        require(
            len(group) == 66,
            "Incomplete per-model predictions"
        )

        row = {
            "model": name,
            "training_targets": int(
                group["training_targets"].iloc[0]
            ),
            "test_targets": len(group),
            "analysis_role": (
                "ablation"
                if name in protocol["ablation_models"]
                else "main"
            ),
            **metrics(group)
        }

        rows.append(row)

    ranking = pd.DataFrame(
        rows
    ).sort_values(
        "mae"
    ).reset_index(drop=True)

    ranking.to_csv(
        output / "final_test_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    combined.to_csv(
        output / "final_test_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    for group_columns, filename in [
        (
            ["model", "province"],
            "errors_by_province.csv"
        ),
        (
            ["model", "season"],
            "errors_by_season.csv"
        ),
        (
            ["model", "year", "season"],
            "errors_by_year_season.csv"
        )
    ]:

        grouped = (
            combined.groupby(
                group_columns,
                as_index=False
            )
            .agg(
                samples=("sample_id", "nunique"),
                mae=("absolute_error", "mean"),
                bias=("error", "mean")
            )
        )

        grouped.to_csv(
            output / filename,
            index=False,
            encoding="utf-8-sig"
        )

    figures = output / "figures"

    figures.mkdir(
        parents=True,
        exist_ok=False
    )

    main = ranking.loc[
        ranking["analysis_role"] == "main"
    ].copy()

    fig, ax = plt.subplots(
        figsize=(11, 9)
    )

    plot = main.sort_values(
        "mae",
        ascending=False
    )

    colors = [
        "#25845E"
        if value == "TFT_Full"
        else "#7898B8"
        for value in plot["model"]
    ]

    bars = ax.barh(
        plot["model"],
        plot["mae"],
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    ax.set_xlim(
        0,
        plot["mae"].max() * 1.2
    )

    ax.set_xlabel(
        "Test MAE (ton/ha)"
    )

    ax.set_title(
        "Final Test Model Comparison: 2022-2024"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures /
        "01_final_test_model_comparison.png",
        dpi=180
    )

    plt.close(fig)

    tft = combined.loc[
        combined["model"] == "TFT_Full"
    ].copy()

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    lower = min(
        tft[TARGET].min(),
        tft["p50"].min()
    ) - 0.1

    upper = max(
        tft[TARGET].max(),
        tft["p50"].max()
    ) + 0.1

    ax.scatter(
        tft[TARGET],
        tft["p50"],
        color="#25845E",
        alpha=0.8
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        "--",
        color="#B45B3B"
    )

    ax.set_xlabel(
        "Actual yield (ton/ha)"
    )

    ax.set_ylabel(
        "Predicted yield (ton/ha)"
    )

    ax.set_title(
        "TFT Full - Held-out Test"
    )

    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures /
        "02_tft_test_actual_vs_predicted.png",
        dpi=180
    )

    plt.close(fig)

    ordered = tft.sort_values(
        TARGET
    ).reset_index(drop=True)

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    x = np.arange(len(ordered))

    ax.fill_between(
        x,
        ordered["p10"],
        ordered["p90"],
        color="#81B99A",
        alpha=0.3,
        label="Raw P10-P90"
    )

    ax.plot(
        x,
        ordered["p50"],
        color="#25845E",
        label="Predicted P50"
    )

    ax.scatter(
        x,
        ordered[TARGET],
        s=16,
        color="#222222",
        label="Actual yield"
    )

    ax.set_xlabel(
        "Test samples sorted by actual yield"
    )

    ax.set_ylabel(
        "Rice yield (ton/ha)"
    )

    ax.set_title(
        "TFT Test Quantile Forecasts"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures /
        "03_tft_test_quantile_forecasts.png",
        dpi=180
    )

    plt.close(fig)

    ablation_names = [
        "TFT_Full",
        *protocol["ablation_models"]
    ]

    ablation = ranking.loc[
        ranking["model"].isin(
            ablation_names
        )
    ].copy()

    ablation = (
        ablation.set_index("model")
        .loc[ablation_names]
        .reset_index()
    )

    baseline_mae = float(
        ablation.loc[
            ablation["model"] == "TFT_Full",
            "mae"
        ].iloc[0]
    )

    ablation["relative_mae_change_pct"] = (
        (ablation["mae"] - baseline_mae)
        / baseline_mae * 100.0
    )

    ablation.to_csv(
        output /
        "test_ablation_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    bars = ax.barh(
        ablation["model"],
        ablation["mae"],
        color=[
            "#25845E",
            "#7898B8",
            "#7898B8",
            "#7898B8"
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    ax.set_xlim(
        0,
        ablation["mae"].max() * 1.2
    )

    ax.set_xlabel(
        "Test MAE (ton/ha)"
    )

    ax.set_title(
        "Held-out Test Ablation Study"
    )

    fig.tight_layout()

    fig.savefig(
        figures /
        "04_test_ablation_comparison.png",
        dpi=180
    )

    plt.close(fig)

    primary = metrics(tft)

    summary = {
        "phase": "10B_FINAL_TEST",
        "models_evaluated": 21,
        "main_model_variants": len(main),
        "ablation_variants": 3,
        "test_samples_per_model": 66,
        "total_predictions": len(combined),
        "test_period": "2022-2024",
        "primary_research_model": "TFT_Full",
        "primary_tft_test_metrics": primary,
        "lowest_observed_main_test_mae_model": str(
            main.iloc[0]["model"]
        ),
        "lowest_observed_main_test_mae": float(
            main.iloc[0]["mae"]
        ),
        "validation_reproduction_pass": True,
        "all_frozen_artifacts_preserved": True,
        "same_test_cohort_verified": True,
        "model_retraining": False,
        "test_based_model_selection": False,
        "target_history_as_input": False,
        "publication_vintage_verified": False,
        "evaluation_type": "retrospective_temporal_holdout",
        "test_evaluated": True,
        "complete": True,
        "figures_created": 4,
        "report_path": str(output),
        "figures_path": str(figures)
    }

    write_json(
        output / "summary.json",
        summary
    )

    manifest = []

    for path in sorted(
        output.rglob("*")
    ):

        if path.is_file():

            manifest.append({
                "path": str(path),
                "sha256": sha256(path),
                "bytes": path.stat().st_size
            })

    write_json(
        output / "output_manifest.json",
        manifest
    )

    print("\n" + "=" * 70)
    print("FINAL TEST MODEL COMPARISON")
    print("=" * 70)

    print(
        ranking[
            [
                "model",
                "analysis_role",
                "mae",
                "rmse",
                "r2",
                "mape_pct"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nFINAL TEST SUMMARY:")

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print("\nSTATUS: FINAL TEST COMPLETE")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--family",
        choices=["ml", "dl", "report"],
        required=True
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation"
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    output = Path(args.output).resolve()

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.family == "report":

        create_report(output)

    else:

        worker(
            args.family,
            args.split,
            output
        )

