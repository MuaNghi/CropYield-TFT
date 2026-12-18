import sys
import runpy
import inspect
from pathlib import Path

if len(sys.argv) != 3:
    raise RuntimeError(
        "Expected family and output directory"
    )

family = sys.argv[1]

if family not in {"ml", "dl"}:
    raise RuntimeError("Invalid model family")

output = Path(sys.argv[2]).resolve()
output.mkdir(parents=True, exist_ok=True)

script = Path(
    "scripts/phase10b_final_test.py"
).resolve()

namespace = runpy.run_path(
    str(script),
    run_name="phase10b_validation_only"
)

worker = namespace["worker"]

signature = inspect.signature(worker)

print("Worker signature:", signature)
print("Evaluation family:", family)
print("Evaluation split: validation")
print("Output directory:", output)

aliases = {
    "family": family,
    "model_family": family,
    "model_type": family,
    "split": "validation",
    "split_name": "validation",
    "output": output,
    "output_dir": output,
    "output_path": output,
    "output_folder": output,
    "report_dir": output,
    "report_path": output,
    "run_dir": output,
    "out_dir": output,
    "out": output,
    "destination": output
}

arguments = {}

for name, parameter in signature.parameters.items():

    if name in aliases:
        arguments[name] = aliases[name]

    elif parameter.default is inspect.Parameter.empty:

        raise RuntimeError(
            f"Unknown worker parameter: {name}"
        )

worker(**arguments)

print("\nVALIDATION REPLAY FINISHED:", family)
print("TEST DATA REMAINS UNTOUCHED")
