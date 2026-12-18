import sys
import json
import threading
import mimetypes
import argparse

from pathlib import Path
from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer
)
from urllib.parse import (
    urlsplit,
    parse_qs,
    unquote
)

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from app.inference import (
    CropYieldInference,
    FINAL_REPORT,
    PROCESSED,
    verify_processed_dataset
)

APP_DIR = ROOT / "app"

ENGINE = None
ACTUAL = None
ARCHIVED = None
RESEARCH = None

MODEL_LOCK = threading.Lock()

def require(condition, message):

    if not condition:
        raise ValueError(message)

def load_reference_information():

    actual_frames = []

    for filename in [
        "tabular_train.csv",
        "tabular_validation.csv",
        "tabular_test.csv"
    ]:

        path = PROCESSED / filename

        verify_processed_dataset(path)

        frame = pd.read_csv(
            path,
            usecols=[
                "sample_id",
                "province",
                "season",
                "year",
                "split",
                "yield_ton_ha"
            ]
        )

        actual_frames.append(frame)

    actual = pd.concat(
        actual_frames,
        ignore_index=True
    )

    require(
        len(actual) == 330,
        "Unexpected actual yield reference count"
    )

    require(
        actual["sample_id"].is_unique,
        "Duplicate actual yield sample IDs"
    )

    prediction_frames = []

    for filename in [
        "validation_dl_predictions.csv",
        "test_dl_predictions.csv"
    ]:

        frame = pd.read_csv(
            FINAL_REPORT / filename,
            usecols=[
                "sample_id",
                "model",
                "p10",
                "p50",
                "p90"
            ]
        )

        frame = frame.loc[
            frame["model"].eq("TFT_Full")
        ].drop(columns="model")

        prediction_frames.append(frame)

    archived = pd.concat(
        prediction_frames,
        ignore_index=True
    )

    require(
        len(archived) == 110
        and archived["sample_id"].is_unique,
        "Invalid archived TFT predictions"
    )

    summary = json.loads(
        (
            FINAL_REPORT / "summary.json"
        ).read_text(encoding="utf-8-sig")
    )

    metrics = pd.read_csv(
        FINAL_REPORT / "final_test_metrics.csv"
    )

    require(
        summary["complete"] is True
        and len(metrics) == 21,
        "Invalid final research report"
    )

    research = {
        "summary": {
            key: value
            for key, value in summary.items()
            if key not in [
                "report_path",
                "figures_path"
            ]
        },
        "models": json.loads(
            metrics.to_json(
                orient="records",
                force_ascii=False,
                double_precision=15
            )
        ),
        "test_period": "2022-2024",
        "metric_unit": "ton/ha",
        "source": "frozen_test_research_report"
    }

    return actual, archived, research

def validate_selection(province, season, year=None):

    require(
        isinstance(province, str)
        and province in ENGINE.options()["provinces"],
        "Tinh hoac thanh pho khong hop le."
    )

    require(
        season in ["spring", "mua"],
        "Mua vu khong hop le."
    )

    if year is not None:

        require(
            type(year) is int
            and year in ENGINE.options()["years"],
            "Demo chi ho tro nam 2020-2024."
        )

def create_prediction(payload):

    require(
        isinstance(payload, dict),
        "JSON object required"
    )

    require(
        set(payload) == {
            "province",
            "season",
            "year"
        },
        "Expected province, season and year only"
    )

    province = payload["province"]
    season = payload["season"]
    year = payload["year"]

    validate_selection(
        province,
        season,
        year
    )

    # The prediction engine never receives actual yield.

    with MODEL_LOCK:

        result = ENGINE.predict(
            province,
            season,
            year
        )

    # Actual yield is retrieved only after inference,
    # for retrospective comparison.

    observed = ACTUAL.loc[
        ACTUAL["sample_id"].eq(
            result["sample_id"]
        )
    ]

    require(
        len(observed) == 1,
        "Actual reference lookup mismatch"
    )

    actual_yield = float(
        observed.iloc[0]["yield_ton_ha"]
    )

    p50 = result["p50"]

    result["historical_comparison"] = {
        "actual_yield": actual_yield,
        "signed_error": p50 - actual_yield,
        "absolute_error": abs(
            p50 - actual_yield
        ),
        "inside_p10_p90": (
            result["p10"]
            <= actual_yield
            <= result["p90"]
        ),
        "used_after_inference_only": True
    }

    return result

def create_history(province, season):

    validate_selection(
        province,
        season
    )

    data = ACTUAL.loc[
        ACTUAL["province"].eq(province)
        & ACTUAL["season"].eq(season)
    ].copy()

    data = data.merge(
        ARCHIVED,
        on="sample_id",
        how="left",
        validate="one_to_one"
    ).sort_values("year")

    return {
        "province": province,
        "season": season,
        "actual_history_period": "2010-2024",
        "archived_forecast_period": "2020-2024",
        "prediction_source": (
            "archived_research_predictions"
        ),
        "records": json.loads(
            data.to_json(
                orient="records",
                force_ascii=False,
                double_precision=15
            )
        )
    }

class CropYieldHandler(BaseHTTPRequestHandler):

    server_version = "CropYieldTFT/1.0"

    def send_json(self, payload, status=200):

        body = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False
        ).encode("utf-8")

        self.send_response(status)

        self.send_header(
            "Content-Type",
            "application/json; charset=utf-8"
        )

        self.send_header(
            "Content-Length",
            str(len(body))
        )

        self.send_header(
            "Cache-Control",
            "no-store"
        )

        self.send_header(
            "X-Content-Type-Options",
            "nosniff"
        )

        self.end_headers()

        self.wfile.write(body)

    def send_asset(self, path):

        if not path.is_file():

            self.send_json(
                {"error": "File not found"},
                404
            )

            return

        body = path.read_bytes()

        content_type = (
            mimetypes.guess_type(str(path))[0]
            or "application/octet-stream"
        )

        if content_type.startswith("text/"):

            content_type += "; charset=utf-8"

        self.send_response(200)

        self.send_header(
            "Content-Type",
            content_type
        )

        self.send_header(
            "Content-Length",
            str(len(body))
        )

        self.send_header(
            "X-Content-Type-Options",
            "nosniff"
        )

        self.end_headers()

        self.wfile.write(body)

    def do_GET(self):

        url = urlsplit(self.path)

        try:

            if url.path == "/api/health":

                self.send_json({
                    "status": "healthy",
                    "model": "TFT_Full",
                    "models_loaded": len(
                        ENGINE.models
                    ),
                    "device": "cpu",
                    "mode": "retrospective_replay",
                    "training_enabled": False
                })

            elif url.path == "/api/options":

                options = ENGINE.options()

                options["seasons"] = [
                    {
                        "value": "spring",
                        "label": "Vụ xuân"
                    },
                    {
                        "value": "mua",
                        "label": "Vụ mùa"
                    }
                ]

                self.send_json(options)

            elif url.path == "/api/research":

                self.send_json(RESEARCH)

            elif url.path == "/api/history":

                query = parse_qs(url.query)

                province = query.get(
                    "province", [""]
                )[0]

                season = query.get(
                    "season", [""]
                )[0]

                self.send_json(
                    create_history(
                        province,
                        season
                    )
                )

            elif url.path == "/":

                index = (
                    APP_DIR
                    / "templates/index.html"
                )

                if index.is_file():

                    self.send_asset(index)

                else:

                    self.send_json({
                        "application": "CropYield TFT",
                        "backend": "ready",
                        "frontend": "pending",
                        "health": "/api/health",
                        "options": "/api/options"
                    })

            elif url.path.startswith("/static/"):

                static_root = (
                    APP_DIR / "static"
                ).resolve()

                relative = unquote(
                    url.path[len("/static/"):]
                )

                requested = (
                    static_root / relative
                ).resolve()

                if not requested.is_relative_to(
                    static_root
                ):

                    self.send_json(
                        {"error": "Forbidden"},
                        403
                    )

                    return

                self.send_asset(requested)

            else:

                self.send_json(
                    {"error": "Endpoint not found"},
                    404
                )

        except ValueError as error:

            self.send_json(
                {"error": str(error)},
                400
            )

        except Exception as error:

            print(
                "GET ERROR:",
                repr(error),
                flush=True
            )

            self.send_json(
                {"error": "Internal server error"},
                500
            )

    def do_POST(self):

        if urlsplit(self.path).path != "/api/predict":

            self.send_json(
                {"error": "Endpoint not found"},
                404
            )

            return

        try:

            require(
                self.headers.get(
                    "Content-Type", ""
                ).startswith("application/json"),
                "Content-Type must be application/json"
            )

            size = int(
                self.headers.get(
                    "Content-Length", "0"
                )
            )

            require(
                0 < size <= 4096,
                "Invalid request body size"
            )

            payload = json.loads(
                self.rfile.read(size).decode("utf-8")
            )

            result = create_prediction(payload)

            self.send_json(result)

        except (ValueError, TypeError) as error:

            self.send_json(
                {"error": str(error)},
                400
            )

        except Exception as error:

            print(
                "PREDICTION ERROR:",
                repr(error),
                flush=True
            )

            self.send_json(
                {"error": "Model inference failed"},
                500
            )

def main():

    global ENGINE, ACTUAL, ARCHIVED, RESEARCH

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--port",
        type=int,
        default=8765
    )

    args = parser.parse_args()

    ENGINE = CropYieldInference()

    ACTUAL, ARCHIVED, RESEARCH = (
        load_reference_information()
    )

    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port),
        CropYieldHandler
    )

    print("\n" + "=" * 60)
    print("CROPYIELD TFT BACKEND READY")
    print(f"http://127.0.0.1:{args.port}")
    print("Models loaded:", len(ENGINE.models))
    print("Training disabled")
    print("Local access only")
    print("=" * 60, flush=True)

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        print("Stopping CropYield TFT")

    finally:

        server.server_close()

if __name__ == "__main__":

    main()
