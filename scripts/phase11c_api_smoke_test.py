import sys
import json
import time

from pathlib import Path
from datetime import datetime
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError

PORT = int(sys.argv[1])

BASE = f"http://127.0.0.1:{PORT}"

def require(condition, message):

    if not condition:
        raise RuntimeError(message)

def get(path):

    with urlopen(
        BASE + path,
        timeout=30
    ) as response:

        return json.loads(
            response.read().decode("utf-8")
        )

def post(path, payload):

    body = json.dumps(
        payload,
        ensure_ascii=False
    ).encode("utf-8")

    request = Request(
        BASE + path,
        data=body,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    with urlopen(
        request,
        timeout=60
    ) as response:

        return json.loads(
            response.read().decode("utf-8")
        )

print("=" * 60)
print("PHASE 11C - BACKEND API VERIFICATION")
print("=" * 60)

print("\n[1/6] Waiting for the inference server...")

deadline = time.monotonic() + 120

while True:

    try:

        health = get("/api/health")
        break

    except OSError:

        if time.monotonic() >= deadline:

            raise RuntimeError(
                "Backend startup timeout"
            )

        time.sleep(1)

require(
    health["status"] == "healthy"
    and health["models_loaded"] == 3,
    "Health check failed"
)

print("GET /api/health: PASS")

print("\n[2/6] Checking model options...")

options = get("/api/options")

require(
    len(options["provinces"]) == 11
    and len(options["seasons"]) == 2
    and len(options["years"]) == 5,
    "Invalid application options"
)

print("GET /api/options: PASS")

print("\n[3/6] Testing live prediction API...")

payload = {
    "province": "Bắc Ninh",
    "season": "mua",
    "year": 2024
}

prediction = post(
    "/api/predict",
    payload
)

require(
    prediction["sample_id"] == "S0309",
    "Prediction sample mismatch"
)

expected = {
    "p10": 5.189520835876465,
    "p50": 5.57946793238322,
    "p90": 5.819313844045003
}

for name, value in expected.items():

    require(
        abs(prediction[name] - value) <= 1e-5,
        f"Live API {name} mismatch"
    )

require(
    prediction["actual_yield_used_as_input"] is False
    and prediction[
        "historical_comparison"
    ]["used_after_inference_only"] is True,
    "Target isolation check failed"
)

print("POST /api/predict: PASS")

print("\n[4/6] Testing historical data API...")

history = get(
    "/api/history?"
    + urlencode({
        "province": payload["province"],
        "season": payload["season"]
    })
)

require(
    len(history["records"]) == 15,
    "Unexpected historical record count"
)

print("GET /api/history: PASS")

print("\n[5/6] Testing research report API...")

research = get(
    "/api/research"
)

require(
    len(research["models"]) == 21
    and research["summary"]["complete"] is True,
    "Research API verification failed"
)

print("GET /api/research: PASS")

print("\n[6/6] Testing invalid input rejection...")

invalid_payloads = [
    {
        "province": payload["province"],
        "season": "invalid",
        "year": 2024
    },
    {
        "province": payload["province"],
        "season": "mua",
        "year": 2030
    },
    {
        "province": payload["province"],
        "season": "mua",
        "year": 2024,
        "yield_ton_ha": 100
    }
]

for payload_invalid in invalid_payloads:

    try:

        post(
            "/api/predict",
            payload_invalid
        )

        raise RuntimeError(
            "Invalid request was accepted"
        )

    except HTTPError as error:

        require(
            error.code == 400,
            "Unexpected invalid input response"
        )

print("Invalid request rejection: PASS")

root = Path.cwd()

output = (
    root
    / "reports/phase11c"
    / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
)

output.mkdir(
    parents=True,
    exist_ok=False
)

summary = {
    "phase": "11C_BACKEND_API",
    "server": BASE,
    "models_loaded": 3,
    "health_endpoint_pass": True,
    "options_endpoint_pass": True,
    "live_prediction_endpoint_pass": True,
    "history_endpoint_pass": True,
    "research_endpoint_pass": True,
    "invalid_requests_rejected": 3,
    "actual_target_as_model_input": False,
    "model_retraining": False,
    "local_access_only": True,
    "complete": True
}

for filename, payload_output in [
    ("summary.json", summary),
    ("api_prediction_example.json", prediction)
]:

    (
        output / filename
    ).write_text(
        json.dumps(
            payload_output,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

print("\nFINAL API SUMMARY:")
print(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    )
)

print("\nLIVE API RESPONSE:")
print(
    json.dumps(
        prediction,
        indent=2,
        ensure_ascii=False
    )
)

print("\nOutput:", output)
print("STATUS: BACKEND API VERIFICATION PASS")
