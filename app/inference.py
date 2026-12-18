import sys
import json
import hashlib
import importlib.util

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from pytorch_forecasting import TimeSeriesDataSet

ROOT = Path(__file__).resolve().parents[1]

MODEL_REPORT = (
    ROOT / "reports/phase08a/20261218_082237_729154"
)

DL_DATA = (
    ROOT / "data/deep_learning/20261218_081452_149796"
)

PROCESSED = (
    ROOT / "data/processed/20261218_075710_601516"
)

FREEZE_REPORT = (
    ROOT / "reports/phase10a/20261218_085221_623659"
)

FINAL_REPORT = (
    ROOT / "reports/phase10b/20261218_085835_066"
)

TARGET = "yield_ton_ha"

YEARS = list(range(2020, 2025))

QUANTILES = ["p10", "p50", "p90"]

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

def verify_hash(path, expected):

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    require(
        sha256(path).lower() == expected.lower(),
        f"Checksum mismatch: {path}"
    )

def iter_dicts(value):

    if isinstance(value, dict):

        yield value

        for item in value.values():
            yield from iter_dicts(item)

    elif isinstance(value, list):

        for item in value:
            yield from iter_dicts(item)

def verify_processed_dataset(path):

    references = read_json(
        FREEZE_REPORT / "dataset_references.json"
    )

    for entry in iter_dicts(references):

        raw_path = entry.get("path")

        expected = (
            entry.get("expected_sha256")
            or entry.get("sha256")
        )

        if not raw_path or not expected:
            continue

        candidate = Path(raw_path)

        if not candidate.is_absolute():
            candidate = ROOT / candidate

        if candidate.resolve() == path.resolve():

            verify_hash(path, expected)

            return

    raise RuntimeError(
        f"Frozen dataset reference unavailable: {path}"
    )

def load_verified_inference_helpers():

    name = "_cropyield_verified_tft_helpers"

    if name in sys.modules:
        return sys.modules[name]

    script = (
        ROOT / "scripts/phase08a_train_tft.py"
    )

    spec = importlib.util.spec_from_file_location(
        name,
        script
    )

    require(
        spec is not None and spec.loader is not None,
        "Could not load verified TFT implementation"
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module

class CropYieldInference:

    def __init__(self):

        print("Initializing CropYield TFT inference...")

        self.summary = read_json(
            FINAL_REPORT / "summary.json"
        )

        require(
            self.summary["complete"],
            "Final test evaluation is incomplete"
        )

        require(
            self.summary["primary_research_model"]
            == "TFT_Full",
            "Unexpected deployment model"
        )

        self.registry = read_json(
            MODEL_REPORT / "model_registry.json"
        )

        self.protocol = read_json(
            MODEL_REPORT / "experiment_protocol.json"
        )

        self.data_config = read_json(
            DL_DATA / "tft_data_config.json"
        )

        require(
            torch.__version__
            == self.protocol["torch_version"],
            "Torch environment version mismatch"
        )

        import pytorch_forecasting

        require(
            pytorch_forecasting.__version__
            == self.protocol["pytorch_forecasting_version"],
            "PyTorch Forecasting version mismatch"
        )

        self.categories = list(
            self.data_config["static_categoricals"]
        )

        self.soil_features = list(
            self.data_config["static_reals"]
        )

        self.dynamic_features = list(
            self.data_config["time_varying_known_reals"]
        )

        require(
            not self.data_config[
                "time_varying_unknown_reals"
            ],
            "Unexpected unknown input features"
        )

        self.feature_columns = list(
            dict.fromkeys(
                [
                    "sample_id",
                    "province",
                    "season",
                    "year",
                    "split"
                ]
                + self.categories
                + self.soil_features
                + self.dynamic_features
            )
        )

        require(
            TARGET not in self.feature_columns,
            "Target leakage in input schema"
        )

        # Load frozen preprocessing parameters.

        parameters_path = Path(
            self.registry["dataset_parameters"]
        )

        verify_hash(
            parameters_path,
            self.registry[
                "dataset_parameters_sha256"
            ]
        )

        self.parameters = joblib.load(
            parameters_path
        )

        # Reconstruct approved training dataset solely
        # to initialize the original model architecture.

        for filename in [
            "seasonal_panel_train.csv",
            "train_window_manifest.csv",
            "tft_data_config.json"
        ]:

            verify_hash(
                DL_DATA / filename,
                self.protocol[
                    "source_hashes"
                ][filename]
            )

        train_panel = pd.read_csv(
            DL_DATA / "seasonal_panel_train.csv"
        )

        train_manifest = pd.read_csv(
            DL_DATA / "train_window_manifest.csv"
        )

        self.placeholder = float(
            train_panel[TARGET].mean()
        )

        training = TimeSeriesDataSet.from_parameters(
            self.parameters,
            train_panel,
            predict=False,
            stop_randomization=True
        )

        require(
            TARGET not in training.reals,
            "Target unexpectedly present in model inputs"
        )

        self.base = load_verified_inference_helpers()

        self.base.verify_windows(
            training,
            train_manifest,
            "Frozen TFT architecture"
        )

        self.base.TFT_CONFIG.clear()

        self.base.TFT_CONFIG.update(
            self.protocol["model_config"]
        )

        self.models = []

        entries = sorted(
            self.registry["models"],
            key=lambda item: item["seed"]
        )

        require(
            [item["seed"] for item in entries]
            == [42, 43, 44],
            "Unexpected ensemble checkpoint list"
        )

        # Load original trained model weights.

        for entry in entries:

            checkpoint = Path(
                entry["checkpoint"]
            )

            verify_hash(
                checkpoint,
                entry["checkpoint_sha256"]
            )

            model = self.base.make_model(
                training
            )

            model.load_state_dict(
                torch.load(
                    checkpoint,
                    map_location="cpu",
                    weights_only=True
                ),
                strict=True
            )

            model.eval()

            model.requires_grad_(False)

            require(
                TARGET not in model.hparams.x_reals,
                "Target in model real input list"
            )

            parameter_count = sum(
                p.numel()
                for p in model.parameters()
            )

            require(
                parameter_count == entry["parameters"],
                "Model architecture parameter mismatch"
            )

            self.models.append(
                (entry["seed"], model)
            )

            print(
                f"Seed {entry['seed']}: "
                f"loaded | {parameter_count} parameters"
            )

        # Load features only, without yield labels.

        frames = []

        for filename in [
            "tabular_train.csv",
            "tabular_validation.csv",
            "tabular_test.csv"
        ]:

            path = PROCESSED / filename

            verify_processed_dataset(path)

            frame = pd.read_csv(
                path,
                usecols=self.feature_columns
            )

            require(
                TARGET not in frame.columns,
                "Actual target loaded into inference panel"
            )

            frames.append(frame)

            print(
                filename,
                "| verified feature rows:",
                len(frame)
            )

        self.features = (
            pd.concat(
                frames,
                ignore_index=True
            )
            .sort_values(
                ["province", "season", "year"]
            )
            .reset_index(drop=True)
        )

        require(
            len(self.features) == 330,
            "Unexpected feature panel size"
        )

        require(
            not self.features.duplicated(
                ["province", "season", "year"]
            ).any(),
            "Duplicate feature panel keys"
        )

        require(
            not self.features.isna().any().any(),
            "Missing model input features"
        )

        print("Inference engine: READY")

    def options(self):

        return {
            "provinces": sorted(
                self.features["province"].unique().tolist()
            ),
            "seasons": [
                {
                    "value": "spring",
                    "label": "Vu xuan"
                },
                {
                    "value": "mua",
                    "label": "Vu mua"
                }
            ],
            "years": YEARS,
            "mode": "retrospective_replay",
            "forecast_horizon_reference_days": 30
        }

    def _predict_panel(
        self,
        panel,
        manifest,
        placeholder=None
    ):

        panel = panel.copy()

        manifest = manifest.copy()

        if placeholder is None:

            placeholder = self.placeholder

        # All target values are placeholders, never actual yields.

        panel[TARGET] = float(placeholder)

        panel["time_idx"] = (
            panel["year"] - 2010
        )

        manifest["target_year"] = manifest["year"]

        evaluation = TimeSeriesDataSet.from_parameters(
            self.parameters,
            panel,
            min_prediction_idx=(
                int(manifest["year"].min()) - 2010
            ),
            predict=False,
            stop_randomization=True
        )

        self.base.verify_windows(
            evaluation,
            manifest,
            "Live inference"
        )

        require(
            TARGET not in evaluation.reals,
            "Target in inference input variables"
        )

        loader = evaluation.to_dataloader(
            train=False,
            batch_size=16,
            num_workers=0,
            drop_last=False
        )

        arrays = []

        for seed, model in self.models:

            prediction = self.base.predict_dataset(
                model,
                evaluation,
                loader,
                panel,
                manifest
            )

            require(
                np.array_equal(
                    prediction["sample_id"],
                    manifest["sample_id"]
                ),
                "Prediction ordering mismatch"
            )

            values = prediction[
                QUANTILES
            ].to_numpy(
                dtype=np.float64
            )

            require(
                values.shape == (len(manifest), 3)
                and np.isfinite(values).all(),
                "Invalid quantile output"
            )

            arrays.append(values)

        averaged = np.mean(
            np.stack(arrays),
            axis=0
        )

        result = manifest[
            [
                "sample_id",
                "province",
                "season",
                "year",
                "split"
            ]
        ].copy()

        result[QUANTILES] = averaged

        return result, arrays

    def predict(
        self,
        province,
        season,
        year,
        placeholder=None
    ):

        year = int(year)

        require(
            year in YEARS,
            "Demo supports years 2020-2024 only"
        )

        require(
            season in ["spring", "mua"],
            "Invalid crop season"
        )

        panel = self.features.loc[
            self.features["province"].eq(province)
            & self.features["season"].eq(season)
            & self.features["year"].between(
                year - 3,
                year
            )
        ].sort_values("year").copy()

        require(
            panel["year"].tolist()
            == list(range(year - 3, year + 1)),
            "Missing historical input context"
        )

        manifest = panel.loc[
            panel["year"].eq(year)
        ].copy()

        result, arrays = self._predict_panel(
            panel,
            manifest,
            placeholder=placeholder
        )

        row = result.iloc[0]

        p10 = float(row["p10"])
        p50 = float(row["p50"])
        p90 = float(row["p90"])

        current = panel.iloc[-1]

        return {
            "sample_id": str(row["sample_id"]),
            "province": str(province),
            "season": str(season),
            "year": year,
            "split": str(row["split"]),
            "model": "TFT_Full",
            "ensemble_size": 3,
            "prediction_mode": "retrospective_replay",
            "forecast_horizon_reference_days": 30,
            "history_years": list(
                range(year - 3, year)
            ),
            "unit": "ton/ha",
            "p10": p10,
            "p50": p50,
            "p90": p90,
            "quantile_crossing": not (
                p10 <= p50 <= p90
            ),
            "inverted_interval": p10 > p90,
            "raw_quantiles_preserved": True,
            "actual_yield_used_as_input": False,
            "weather_features": {
                key: float(current[key])
                for key in self.dynamic_features
                if key not in [
                    "year",
                    "area_lag2_ha"
                ]
            },
            "soil_features": {
                key: float(current[key])
                for key in self.soil_features
            },
            "area_lag2_ha": float(
                current["area_lag2_ha"]
            ),
            "seed_predictions": [
                {
                    "seed": seed,
                    "p10": float(values[0, 0]),
                    "p50": float(values[0, 1]),
                    "p90": float(values[0, 2])
                }
                for (seed, _), values
                in zip(
                    self.models,
                    arrays
                )
            ]
        }

    def predict_all(self):

        panel = self.features.loc[
            self.features["year"].between(
                2017,
                2024
            )
        ].copy()

        manifest = self.features.loc[
            self.features["year"].isin(YEARS)
        ].sort_values("sample_id").copy()

        require(
            len(manifest) == 110,
            "Unexpected deployment replay cohort"
        )

        result, _ = self._predict_panel(
            panel,
            manifest
        )

        return result
