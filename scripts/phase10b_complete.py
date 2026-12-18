import ast
import sys
import json
import runpy
import inspect
from pathlib import Path

ROOT = Path.cwd()

SCRIPT = ROOT / "scripts/phase10b_final_test.py"

def require(condition, message):

    if not condition:
        raise RuntimeError(message)

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

require(
    len(sys.argv) == 3,
    "Expected execution mode and output directory"
)

mode = sys.argv[1]
output = Path(sys.argv[2]).resolve()

require(
    output.is_dir(),
    "Approved output directory missing"
)

require(
    mode in {
        "preflight",
        "ml",
        "dl",
        "report"
    },
    "Invalid execution mode"
)

# ======================================================
# VERIFY APPROVED VALIDATION REPLAY
# ======================================================

def verify_audit(family, split, expected_models, expected_samples):

    path = output / f"{split}_{family}_audit.json"

    require(
        path.exists(),
        f"Missing audit: {path.name}"
    )

    audit = read_json(path)

    require(
        audit.get("complete") is True,
        f"Incomplete audit: {path.name}"
    )

    require(
        audit.get("family") == family,
        "Model family mismatch"
    )

    require(
        audit.get("split") == split,
        "Dataset split mismatch"
    )

    require(
        audit.get("models_evaluated") == expected_models,
        "Unexpected model count"
    )

    require(
        audit.get("samples_per_model") == expected_samples,
        "Unexpected evaluation sample count"
    )

    print(
        f"{split.upper()} | {family.upper()} | "
        f"{expected_models} models | "
        f"{expected_samples} samples | PASS"
    )

    return audit

print("=" * 70)
print("PHASE 10B - FINAL LOCKED EVALUATION")
print("MODE:", mode.upper())
print("=" * 70)

verify_audit("ml", "validation", 11, 44)
verify_audit("dl", "validation", 10, 44)

namespace = runpy.run_path(
    str(SCRIPT),
    run_name="phase10b_locked_execution"
)

worker = namespace["worker"]

# ======================================================
# IDENTIFY ORIGINAL REPORT FUNCTION
# ======================================================

def resolve_report_function():

    source = SCRIPT.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }

    driver_nodes = []

    for node in tree.body:

        if isinstance(node, ast.If):

            condition = ast.unparse(node.test)

            if (
                "__name__" in condition
                and "__main__" in condition
            ):
                driver_nodes.append(node)

    if "main" in functions:
        driver_nodes.append(functions["main"])

    driver_calls = set()

    for node in driver_nodes:

        for child in ast.walk(node):

            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
            ):
                driver_calls.add(child.func.id)

    candidates = []

    for name in functions:

        function = namespace.get(name)

        if not callable(function):
            continue

        if name == "worker":
            continue

        name_lower = name.lower()

        report_related = any(
            word in name_lower
            for word in [
                "report",
                "summar",
                "aggregate",
                "finaliz",
                "consolidat",
                "combine"
            ]
        )

        if not report_related:
            continue

        signature = inspect.signature(function)

        try:
            signature.bind(output)
        except TypeError:
            continue

        candidates.append(name)

    direct_candidates = [
        name
        for name in candidates
        if name in driver_calls
    ]

    if len(direct_candidates) == 1:

        name = direct_candidates[0]

    elif len(candidates) == 1:

        name = candidates[0]

    else:

        print("Report candidates:", candidates)
        print("Driver calls:", sorted(driver_calls))

        print("\nORIGINAL COMMAND-LINE DRIVER:")

        for node in driver_nodes:

            print(
                ast.get_source_segment(source, node)
            )

        raise RuntimeError(
            "Could not uniquely identify report function"
        )

    print(
        "Original report function:",
        name,
        inspect.signature(namespace[name])
    )

    return namespace[name]

# ======================================================
# PREFLIGHT - NO TEST READ
# ======================================================

if mode == "preflight":

    print("\nChecking original worker interface...")

    inspect.signature(worker).bind(
        "ml",
        "test",
        output
    )

    resolve_report_function()

    print("\nPREFLIGHT: PASS")
    print("TEST DATA NOT LOADED BY PREFLIGHT")

# ======================================================
# EVALUATE LOCKED MODEL FAMILIES
# ======================================================

elif mode in {"ml", "dl"}:

    family = mode

    expected_models = (
        11 if family == "ml" else 10
    )

    audit_path = (
        output / f"test_{family}_audit.json"
    )

    if audit_path.exists():

        verify_audit(
            family,
            "test",
            expected_models,
            66
        )

        print(
            "Completed test evaluation already exists."
        )

        print("Skipping repeated evaluation.")

    else:

        existing_partial = list(
            output.glob(f"test_{family}_*")
        )

        require(
            not existing_partial,
            "Partial test outputs exist. Inspect before retry."
        )

        print("\nStarting frozen model test evaluation")
        print("Family:", family)
        print("Training: DISABLED")
        print("Hyperparameter changes: DISABLED")
        print("Test period: 2022-2024")

        worker(
            family,
            "test",
            output
        )

        verify_audit(
            family,
            "test",
            expected_models,
            66
        )

        print("\nTEST EVALUATION COMPLETE:", family)

# ======================================================
# GENERATE FINAL RESEARCH REPORT
# ======================================================

elif mode == "report":

    verify_audit("ml", "test", 11, 66)
    verify_audit("dl", "test", 10, 66)

    summary_path = output / "summary.json"

    if summary_path.exists():

        summary = read_json(summary_path)

        require(
            summary.get("complete") is True,
            "Existing report is incomplete"
        )

        print("Final report already exists.")

    else:

        report_function = resolve_report_function()

        report_function(output)

        require(
            summary_path.exists(),
            "Final summary was not generated"
        )

    print("\nFINAL SUMMARY:")

    print(
        json.dumps(
            read_json(summary_path),
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nFINAL REPORT FILES:")

    for file in sorted(output.rglob("*")):

        if file.is_file():

            print(
                str(file.relative_to(output)),
                f"| {file.stat().st_size:,} bytes"
            )

print("\nSTATUS: COMPLETE")
print("=" * 70)
