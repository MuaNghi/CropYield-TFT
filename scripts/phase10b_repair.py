import ast
import shutil
import textwrap
from pathlib import Path
from datetime import datetime

ROOT = Path.cwd()

SCRIPT = ROOT / "scripts/phase10b_final_test.py"

source = SCRIPT.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

functions = {
    node.name: node
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

require(
    "evaluate_ml" in functions,
    "evaluate_ml not found"
)

require(
    "evaluate_recurrent" in functions,
    "evaluate_recurrent not found"
)

lines = source.splitlines(keepends=True)

def offset(line, column):
    prefix = "".join(lines[:line - 1])
    current = lines[line - 1]
    chars = current.encode("utf-8")[:column].decode("utf-8")
    return len(prefix) + len(chars)

changes = []

print("=" * 70)
print("PHASE 10B - COMPATIBILITY REPAIR")
print("=" * 70)

# ======================================================
# FIX 1: HISTORICAL MEAN BASELINE
# ======================================================

print("\n[1/4] Checking historical mean functions...")

ml_function = functions["evaluate_ml"]

if "PHASE10B_BASELINE_FIX" not in source:

    resolvers = [
        node
        for node in ast.walk(ml_function)
        if isinstance(node, ast.FunctionDef)
        and node.name == "resolver"
    ]

    predictions = [
        node
        for node in ast.walk(ml_function)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "call_with_names"
        and node.value.args
        and isinstance(node.value.args[0], ast.Name)
        and node.value.args[0].id == "mean_function"
    ]

    require(
        len(resolvers) == 1,
        "Unexpected baseline resolver structure"
    )

    require(
        len(predictions) == 1,
        "Unexpected baseline prediction structure"
    )

    start_node = resolvers[0]
    end_node = predictions[0]

    replacement = '''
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
    '''

    indent = " " * start_node.col_offset

    replacement = textwrap.indent(
        textwrap.dedent(replacement).strip(),
        indent
    )

    start = offset(start_node.lineno, 0)

    end = offset(
        end_node.end_lineno,
        end_node.end_col_offset
    )

    changes.append(
        (start, end, replacement)
    )

    print("Historical mean compatibility: FIX READY")

else:

    print("Historical mean compatibility: ALREADY FIXED")

# ======================================================
# FIX 2: MATCHED RIDGE DATAFRAME
# ======================================================

print("\n[2/4] Checking matched Ridge data adapter...")

recurrent_function = functions["evaluate_recurrent"]

if "PHASE10B_RIDGE_FIX" not in source:

    ridge_function_names = set()

    for node in ast.walk(recurrent_function):

        if not isinstance(node, ast.Assign):
            continue

        if not isinstance(node.value, ast.Call):
            continue

        call = node.value

        if not (
            isinstance(call.func, ast.Name)
            and call.func.id == "extract_definition"
        ):
            continue

        constants = [
            item.value
            for item in ast.walk(call)
            if isinstance(item, ast.Constant)
        ]

        if "make_ridge_frame" in constants:

            for target in node.targets:

                if isinstance(target, ast.Name):
                    ridge_function_names.add(target.id)

    require(
        bool(ridge_function_names),
        "Could not locate extracted make_ridge_frame"
    )

    print(
        "Ridge function aliases:",
        sorted(ridge_function_names)
    )

    matched = []

    for node in ast.walk(recurrent_function):

        if not isinstance(node, ast.Assign):
            continue

        if not isinstance(node.value, ast.Call):
            continue

        call = node.value

        direct_call = (
            isinstance(call.func, ast.Name)
            and call.func.id in ridge_function_names
        )

        indirect_call = (
            isinstance(call.func, ast.Name)
            and call.func.id == "call_with_names"
            and bool(call.args)
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id in ridge_function_names
        )

        if direct_call or indirect_call:
            matched.append(node)

    require(
        bool(matched),
        "Could not identify matched Ridge frame call"
    )

    ridge_changes = 0

    for node in matched:

        require(
            len(node.targets) == 1,
            "Unexpected Ridge assignment structure"
        )

        target = node.targets[0]

        if isinstance(target, (ast.Tuple, ast.List)):

            print("Ridge tuple already unpacked")

            continue

        require(
            isinstance(target, ast.Name),
            "Unexpected Ridge target structure"
        )

        call = node.value

        end = offset(
            call.end_lineno,
            call.end_col_offset
        )

        replacement = "[0]  # PHASE10B_RIDGE_FIX"

        changes.append(
            (end, end, replacement)
        )

        ridge_changes += 1

        print(
            f"Ridge output adapter: {target.id} -> DataFrame"
        )

    print("Ridge fixes prepared:", ridge_changes)

else:

    print("Ridge output adapter: ALREADY FIXED")

# ======================================================
# APPLY AND VERIFY PATCH
# ======================================================

print("\n[3/4] Validating repaired source...")

patched = source

for start, end, replacement in sorted(
    changes,
    key=lambda item: item[0],
    reverse=True
):

    patched = (
        patched[:start]
        + replacement
        + patched[end:]
    )

compile(patched, str(SCRIPT), "exec")

if changes:

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup = SCRIPT.with_name(
        SCRIPT.name + "." + timestamp + ".bak"
    )

    shutil.copy2(SCRIPT, backup)

    SCRIPT.write_text(
        patched,
        encoding="utf-8"
    )

    print("Backup:", backup)
    print("Source repair: PASS")

else:

    print("No additional changes required")

compile(
    SCRIPT.read_text(encoding="utf-8-sig"),
    str(SCRIPT),
    "exec"
)

print("\n[4/4] Final safety checks")

print("Script syntax: PASS")
print("Model artifacts modified: 0")
print("Datasets modified: 0")
print("Retraining performed: NO")
print("Test data loaded: NO")

print("\nSTATUS: COMPATIBILITY REPAIR COMPLETE")
print("=" * 70)
