import ast
import json
from pathlib import Path

root = Path.cwd()

def inspect_functions(file, names):
    print("\n" + "=" * 70)
    print("FILE:", file.name)
    print("=" * 70)

    source = file.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)

    found = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if node.name in names:
                found.add(node.name)
                print("\nNAME:", node.name)
                print(ast.get_source_segment(source, node))

    for name in names - found:
        print("NOT FOUND:", name)

print("PHASE 10B - FUNCTION COMPATIBILITY DIAGNOSTIC")

inspect_functions(
    root / "scripts/phase06_train_ml_baselines.py",
    {
        "fit_mean_baseline",
        "predict_mean_baseline"
    }
)

inspect_functions(
    root / "scripts/phase10b_final_test.py",
    {
        "evaluate_ml",
        "call_with_names"
    }
)

inspect_functions(
    root / "scripts/phase07b_train_recurrent.py",
    {
        "make_ridge_frame"
    }
)

print("\n" + "=" * 70)
print("BASELINE MODEL REGISTRY")
print("=" * 70)

registry_path = (
    root / "reports/phase06/"
    "20261218_080327_765220/model_registry.json"
)

registry = json.loads(
    registry_path.read_text(encoding="utf-8-sig")
)

if isinstance(registry, dict):
    registry = registry["models"]

for entry in registry:
    if entry.get("model") in [
        "GlobalMean",
        "SeasonMean",
        "ProvinceSeasonMean"
    ]:
        print(json.dumps(
            entry,
            indent=2,
            ensure_ascii=False
        ))

        model_path = Path(entry["path"])

        if not model_path.is_absolute():
            model_path = root / model_path

        if model_path.suffix.lower() == ".json":
            print("\nBASELINE ARTIFACT:")
            artifact = json.loads(
                model_path.read_text(
                    encoding="utf-8-sig"
                )
            )
            print(json.dumps(
                artifact,
                indent=2,
                ensure_ascii=False
            ))

print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETE")
print("MODEL WEIGHTS UNCHANGED")
print("NO RETRAINING")
print("TEST DATA REMAINS UNTOUCHED")
print("=" * 70)
