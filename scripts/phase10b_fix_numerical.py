import ast
import csv
import shutil
import textwrap
from pathlib import Path
from datetime import datetime
from decimal import Decimal
from collections import defaultdict

ROOT = Path.cwd()

SCRIPT = ROOT / "scripts/phase10b_final_test.py"

REPORT = (
    ROOT
    / "reports/phase10b/20261218_085835_066"
)

DATA = (
    ROOT
    / "data/processed/20261218_075710_601516"
    / "tabular_test.csv"
)

TOLERANCE = Decimal("0.000000000001")

def require(condition, message):

    if not condition:
        raise RuntimeError(message)

def read_csv(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))

print("=" * 70)
print("PHASE 10B - NUMERICAL CONSISTENCY REPAIR")
print("=" * 70)

# ======================================================
# 1. REVERIFY SAVED TEST TARGETS
# ======================================================

print("\n[1/4] Verifying authoritative test labels...")

original_rows = read_csv(DATA)

require(
    len(original_rows) == 66,
    "Unexpected source test sample count"
)

reference = {
    row["sample_id"]: row
    for row in original_rows
}

require(
    len(reference) == 66,
    "Duplicate original test sample IDs"
)

seen = set()
model_samples = defaultdict(set)
sample_targets = defaultdict(list)

max_difference = Decimal(0)

for family, expected_models in [
    ("ml", 11),
    ("dl", 10)
]:

    rows = read_csv(
        REPORT / f"test_{family}_predictions.csv"
    )

    require(
        len(rows) == expected_models * 66,
        "Unexpected prediction count"
    )

    family_models = set()

    for row in rows:

        sample_id = row["sample_id"]
        model = row["model"]

        family_models.add(model)

        require(
            sample_id in reference,
            "Unknown prediction sample"
        )

        require(
            (model, sample_id) not in seen,
            "Duplicate prediction"
        )

        seen.add((model, sample_id))

        model_samples[model].add(sample_id)

        expected = reference[sample_id]

        for column in [
            "province",
            "season",
            "year"
        ]:

            require(
                row[column] == expected[column],
                f"Metadata mismatch: {sample_id}"
            )

        actual = Decimal(row["yield_ton_ha"])

        target = Decimal(
            expected["yield_ton_ha"]
        )

        require(
            actual.is_finite() and target.is_finite(),
            "Non-finite target"
        )

        difference = abs(actual - target)

        require(
            difference <= TOLERANCE,
            f"Material target mismatch: {sample_id}"
        )

        max_difference = max(
            max_difference,
            difference
        )

        sample_targets[sample_id].append(actual)

    require(
        len(family_models) == expected_models,
        "Unexpected family model count"
    )

require(
    len(model_samples) == 21,
    "Unexpected total model count"
)

require(
    len(seen) == 1386,
    "Unexpected total predictions"
)

for model, samples in model_samples.items():

    require(
        samples == set(reference),
        f"Sample mismatch: {model}"
    )

for sample_id, targets in sample_targets.items():

    require(
        len(targets) == 21,
        f"Missing predictions: {sample_id}"
    )

max_spread = max(
    max(values) - min(values)
    for values in sample_targets.values()
)

require(
    max_spread <= TOLERANCE,
    "Cross-model target mismatch"
)

print("Models verified:", len(model_samples))
print("Samples verified:", len(reference))
print("Predictions verified:", len(seen))
print("Maximum source difference:", max_difference)
print("Maximum cross-model difference:", max_spread)
print("Tolerance:", TOLERANCE)
print("Authoritative target verification: PASS")

# ======================================================
# 2. LOCATE ORIGINAL REPORT ASSERTION
# ======================================================

print("\n[2/4] Locating strict floating point assertion...")

source = SCRIPT.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

if "PHASE10B_NUMERICAL_FIX" in source:

    print("Numerical consistency fix already applied.")

else:

    matches = []

    for node in ast.walk(tree):

        if not isinstance(node, ast.Call):
            continue

        if not (
            isinstance(node.func, ast.Name)
            and node.func.id == "require"
        ):
            continue

        if len(node.args) < 2:
            continue

        message = node.args[1]

        if (
            isinstance(message, ast.Constant)
            and message.value == "Actual target mismatch."
        ):

            matches.append(node)

    require(
        len(matches) == 1,
        "Original assertion was not uniquely identified"
    )

    node = matches[0]

    condition = ast.unparse(node.args[0])

    require(
        "nunique()" in condition
        and "combined.groupby" in condition,
        "Unexpected original assertion structure"
    )

    print("Original assertion: FOUND")

    # ==================================================
    # 3. APPLY A NARROW NUMERICAL REPAIR
    # ==================================================

    print("\n[3/4] Applying strict tolerance-based check...")

    replacement = '''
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
    '''

    lines = source.splitlines(keepends=True)

    indent = " " * node.col_offset

    replacement = textwrap.indent(
        textwrap.dedent(replacement).strip(),
        indent
    )

    start = sum(
        len(line)
        for line in lines[:node.lineno - 1]
    )

    end = sum(
        len(line)
        for line in lines[:node.end_lineno - 1]
    ) + len(
        lines[node.end_lineno - 1]
        .encode("utf-8")[:node.end_col_offset]
        .decode("utf-8")
    )

    patched = (
        source[:start]
        + replacement
        + source[end:]
    )

    compile(
        patched,
        str(SCRIPT),
        "exec"
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup = SCRIPT.with_name(
        SCRIPT.name
        + "."
        + timestamp
        + ".bak"
    )

    shutil.copy2(SCRIPT, backup)

    SCRIPT.write_text(
        patched,
        encoding="utf-8"
    )

    print("Backup:", backup)
    print("Numerical consistency repair: PASS")

# ======================================================
# 4. FINAL SOURCE VALIDATION
# ======================================================

print("\n[4/4] Checking repaired script...")

compile(
    SCRIPT.read_text(encoding="utf-8-sig"),
    str(SCRIPT),
    "exec"
)

print("Script syntax: PASS")
print("Dataset modified: NO")
print("Prediction files modified: NO")
print("Model artifacts modified: NO")
print("Retraining performed: NO")

print("\nSTATUS: NUMERICAL CONSISTENCY REPAIR COMPLETE")
print("=" * 70)
