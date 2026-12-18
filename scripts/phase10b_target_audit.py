import ast
import csv
from pathlib import Path
from decimal import Decimal
from collections import defaultdict

ROOT = Path.cwd()

REPORT = (
    ROOT
    / "reports/phase10b/20261218_085835_066"
)

DATA = (
    ROOT
    / "data/processed/20261218_075710_601516"
    / "tabular_test.csv"
)

SCRIPT = (
    ROOT
    / "scripts/phase10b_final_test.py"
)

TOLERANCE = Decimal("0.000001")

def require(condition, message):

    if not condition:
        raise RuntimeError(message)

def read_csv(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        return list(reader), reader.fieldnames

def as_decimal(value):

    result = Decimal(str(value))

    require(
        result.is_finite(),
        f"Non-finite target: {value}"
    )

    return result

print("=" * 70)
print("PHASE 10B - ACTUAL TARGET CONSISTENCY AUDIT")
print("READ ONLY - NO RETRAINING - NO NEW PREDICTIONS")
print("=" * 70)

# ======================================================
# 1. INSPECT THE EXACT FAILED CONDITION
# ======================================================

print("\n[1/5] Inspecting failed report assertion...")

source = SCRIPT.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

source_lines = source.splitlines()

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
        and "Actual target mismatch" in str(
            message.value
        )
    ):
        matches.append(node)

require(
    len(matches) == 1,
    "Could not uniquely identify failed assertion"
)

node = matches[0]

print("\nEXACT FAILED ASSERTION:")

print(
    ast.get_source_segment(
        source,
        node
    )
)

print("\nSURROUNDING REPORT SOURCE:")

start = max(0, node.lineno - 16)

end = min(
    len(source_lines),
    node.end_lineno + 12
)

for index in range(start, end):

    print(
        f"{index + 1:04d}: "
        f"{source_lines[index]}"
    )

# ======================================================
# 2. LOAD AUTHORITATIVE TEST TARGETS
# ======================================================

print("\n[2/5] Loading source test labels...")

test_rows, test_columns = read_csv(DATA)

require(
    len(test_rows) == 66,
    "Unexpected original test sample count"
)

require(
    "sample_id" in test_columns,
    "Missing source sample ID"
)

require(
    "yield_ton_ha" in test_columns,
    "Missing source target"
)

reference = {}

for row in test_rows:

    key = row["sample_id"]

    require(
        key not in reference,
        f"Duplicate source sample ID: {key}"
    )

    reference[key] = row

print("Source test labels:", len(reference))

print("Source years:", sorted({
    row["year"]
    for row in test_rows
}))

# ======================================================
# 3. AUDIT SAVED PREDICTIONS
# ======================================================

print("\n[3/5] Checking saved model predictions...")

families = {
    "ml": 11,
    "dl": 10
}

model_rows = defaultdict(list)

actual_strings = defaultdict(set)

actual_values = defaultdict(list)

metadata_issues = []

target_issues = []

seen_keys = set()

total_rows = 0

for family, expected_models in families.items():

    path = (
        REPORT
        / f"test_{family}_predictions.csv"
    )

    rows, columns = read_csv(path)

    print("\nFILE:", path.name)
    print("Columns:", columns)
    print("Rows:", len(rows))

    require(
        len(rows) == expected_models * 66,
        "Unexpected prediction row count"
    )

    model_candidates = [
        name
        for name in [
            "model",
            "model_name",
            "model_label",
            "variant"
        ]
        if name in columns
    ]

    require(
        bool(model_candidates),
        "Model identifier column not found"
    )

    model_col = model_candidates[0]

    target_candidates = [
        name
        for name in [
            "actual",
            "actual_yield",
            "actual_ton_ha",
            "actual_yield_ton_ha",
            "y_true",
            "target",
            "yield_ton_ha",
            "target_ton_ha"
        ]
        if name in columns
    ]

    require(
        bool(target_candidates),
        "Actual target column not found"
    )

    target_col = target_candidates[0]

    print("Model column:", model_col)
    print("Actual target column:", target_col)

    family_models = set()

    for row in rows:

        total_rows += 1

        sample_id = row["sample_id"]

        model = row[model_col]

        family_models.add(model)

        require(
            sample_id in reference,
            f"Unknown sample: {sample_id}"
        )

        key = (model, sample_id)

        require(
            key not in seen_keys,
            f"Duplicate model/sample pair: {key}"
        )

        seen_keys.add(key)

        expected_row = reference[sample_id]

        for column in [
            "province",
            "season",
            "year"
        ]:

            if (
                column in row
                and row[column] != expected_row[column]
            ):

                metadata_issues.append({
                    "model": model,
                    "sample_id": sample_id,
                    "column": column,
                    "expected": expected_row[column],
                    "actual": row[column]
                })

        expected = as_decimal(
            expected_row["yield_ton_ha"]
        )

        actual_text = row[target_col]

        actual = as_decimal(actual_text)

        difference = abs(actual - expected)

        actual_strings[sample_id].add(
            actual_text
        )

        actual_values[sample_id].append(
            actual
        )

        model_rows[model].append({
            "sample_id": sample_id,
            "difference": difference
        })

        if difference > TOLERANCE:

            target_issues.append({
                "model": model,
                "sample_id": sample_id,
                "source": str(expected),
                "recorded": str(actual),
                "difference": str(difference)
            })

    require(
        len(family_models) == expected_models,
        "Unexpected family model count"
    )

# ======================================================
# 4. ANALYZE NUMERICAL DIFFERENCES
# ======================================================

print("\n[4/5] Comparing recorded targets...")

max_difference = Decimal(0)

total_nonexact = 0

for model, records in sorted(model_rows.items()):

    require(
        len(records) == 66,
        f"Unexpected sample count: {model}"
    )

    require(
        {
            item["sample_id"]
            for item in records
        } == set(reference),
        f"Sample coverage mismatch: {model}"
    )

    differences = [
        item["difference"]
        for item in records
    ]

    model_max = max(differences)

    nonexact = sum(
        value != 0
        for value in differences
    )

    above_tolerance = sum(
        value > TOLERANCE
        for value in differences
    )

    max_difference = max(
        max_difference,
        model_max
    )

    total_nonexact += nonexact

    print(
        f"{model:30s} | "
        f"max_diff={model_max:.12e} | "
        f"nonexact={nonexact:2d} | "
        f"above_tol={above_tolerance:2d}"
    )

max_between_models = max(
    max(values) - min(values)
    for values in actual_values.values()
)

different_strings = sum(
    len(values) > 1
    for values in actual_strings.values()
)

different_numbers = sum(
    len(set(values)) > 1
    for values in actual_values.values()
)

print("\nEXAMPLES OF DIFFERENT NUMERICAL REPRESENTATIONS:")

shown = 0

for sample_id, values in actual_strings.items():

    if len(values) > 1:

        print(
            sample_id,
            sorted(values)
        )

        shown += 1

        if shown >= 10:
            break

print("\nMETADATA MISMATCHES:", len(metadata_issues))

for issue in metadata_issues[:10]:
    print(issue)

print("\nTARGET MISMATCHES ABOVE TOLERANCE:", len(target_issues))

for issue in target_issues[:10]:
    print(issue)

# ======================================================
# 5. FINAL DIAGNOSIS
# ======================================================

print("\n[5/5] FINAL AUDIT SUMMARY")
print("=" * 70)

print("Expected prediction entries:", 21 * 66)
print("Actual prediction entries:", total_rows)
print("Unique model/sample pairs:", len(seen_keys))
print("Models verified:", len(model_rows))
print("Original test samples:", len(reference))

print(
    "Non-exact numerical targets:",
    total_nonexact
)

print(
    "Samples with different target strings:",
    different_strings
)

print(
    "Samples with unequal Decimal targets:",
    different_numbers
)

print(
    "Maximum source target difference:",
    f"{max_difference:.15e}"
)

print(
    "Maximum difference between models:",
    f"{max_between_models:.15e}"
)

print(
    "Numerical tolerance:",
    TOLERANCE
)

print("Metadata mismatches:", len(metadata_issues))

print("Material target mismatches:", len(target_issues))

require(
    total_rows == 1386,
    "Unexpected total prediction count"
)

require(
    len(model_rows) == 21,
    "Unexpected model count"
)

if metadata_issues or target_issues:

    print(
        "\nDIAGNOSIS: REAL ALIGNMENT OR TARGET ISSUE"
    )

    print(
        "Do not bypass report assertion."
    )

elif max_between_models > TOLERANCE:

    print(
        "\nDIAGNOSIS: CROSS-MODEL TARGET ISSUE"
    )

elif max_between_models > 0:

    print(
        "\nDIAGNOSIS: FLOATING POINT REPRESENTATION"
    )

    print(
        "All model targets agree within tolerance."
    )

else:

    print(
        "\nDIAGNOSIS: SAVED TARGETS EXACTLY CONSISTENT"
    )

    print(
        "Inspect report aggregation logic."
    )

print("\nPrediction files modified: NO")
print("Model artifacts modified: NO")
print("Retraining performed: NO")
print("New predictions generated: NO")

print("\nSTATUS: TARGET AUDIT COMPLETE")
print("=" * 70)
