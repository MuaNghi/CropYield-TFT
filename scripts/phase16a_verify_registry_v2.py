from pathlib import Path
from datetime import datetime
import json
import hashlib
import traceback

ROOT = Path.cwd()
FREEZE = ROOT / "reports/phase15e/20261223_115621_296551"
OUT = ROOT / "reports/phase16a" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
OUT.mkdir(parents=True)
REPORT = ROOT / "reports/REPORT_TO_CHATGPT.txt"

RUNS = [
    ("phase14a", "20261223_091310_097299", "model_registry_v2.json", 13),
    ("phase14b", "20261223_091624_225158", "model_registry_v2.json", 2),
    ("phase14c", "20261223_091917_308139", "model_registry.json", 1),
    ("phase15b", "20261223_095954_537172", "model_registry.json", 1),
    ("phase15c", "20261223_100737_717081_No_Weather", "model_registry.json", 1),
    ("phase15c", "20261223_101623_905371_No_Soil", "model_registry.json", 1),
    ("phase15c", "20261223_102706_031157_No_Cultivation", "model_registry.json", 1)
]

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

def main():
    print("PHASE 16A - VERIFY FROZEN REGISTRIES")

    frozen = {}
    dataset = {}

    for name, target in [
        ("model_file_inventory.json", frozen),
        ("dataset_file_inventory.json", dataset)
    ]:
        for item in read(FREEZE / name):
            p = (ROOT / item["file"]).resolve()
            assert p.is_file(), str(p)
            assert p.stat().st_size == item["bytes"], str(p)
            assert sha(p) == item["sha256"], str(p)
            target[p] = item["sha256"]

    assert len(frozen) == 69
    assert len(dataset) == 9

    print("FROZEN FILES VERIFIED:", len(frozen) + len(dataset))

    registries = []
    artifacts = set()
    protected = {}
    configurations = 0

    def verify_artifact(filename, expected=None):
        p = Path(filename)
        if not p.is_absolute():
            p = ROOT / p
        p = p.resolve()

        assert p in frozen, f"Not frozen: {p}"
        assert sha(p) == frozen[p], str(p)

        if expected:
            assert frozen[p] == expected, str(p)

        artifacts.add(p)
        return str(p)

    for phase, run, registry_name, count in RUNS:
        folder = ROOT / "reports" / phase / run
        manifest = read(folder / "output_manifest.json")

        for item in manifest:
            p = Path(item["file"]).resolve()
            assert sha(p) == item["sha256"], str(p)
            protected[p] = item["sha256"]

        registry_path = (folder / registry_name).resolve()
        assert registry_path in protected, str(registry_path)
        registry = read(registry_path)

        if phase in ("phase14a", "phase14b"):
            assert len(registry) == count
            assert len({r["model"] for r in registry}) == count

            for r in registry:
                if "file" in r:
                    verify_artifact(r["file"], r.get("sha256"))
                else:
                    assert r["artifacts"], r["model"]
                    for a in r["artifacts"]:
                        verify_artifact(a["file"], a.get("sha256"))

        else:
            assert len(registry) == 3
            assert {int(r["seed"]) for r in registry} == {42, 43, 44}

            for r in registry:
                verify_artifact(r["checkpoint"])

        configurations += count

        registries.append({
            "phase": phase,
            "run": run,
            "configurations": count,
            "registry_file": str(registry_path),
            "registry_sha256": sha(registry_path),
            "registry": registry
        })

        print("REGISTRY VERIFIED:", phase, run, count)

    assert configurations == 20

    for p, digest in {**frozen, **dataset, **protected}.items():
        assert sha(p) == digest, str(p)

    save("verified_registry_v2.json", registries)

    summary = {
        "phase": "16A_V2_REGISTRY_VERIFICATION",
        "primary_model": "TFT_Full",
        "configurations_verified": configurations,
        "registries_verified": len(registries),
        "referenced_model_artifacts": len(artifacts),
        "frozen_model_files_verified": len(frozen),
        "frozen_dataset_files_verified": len(dataset),
        "protected_files_verified": len(protected),
        "registry_integrity_passed": True,
        "checkpoint_inference_replay_performed": False,
        "training_performed": False,
        "test_metrics_computed": False,
        "complete": True,
        "report_path": str(OUT)
    }

    save("summary.json", summary)

    text = json.dumps(summary, indent=2)
    text += "\n\nSTATUS: V2 REGISTRY VERIFICATION COMPLETE\n"

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(text, encoding="utf-8")
    REPORT.write_text(text, encoding="utf-8")
    print(text)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        error = traceback.format_exc()
        REPORT.write_text(error, encoding="utf-8")
        print(error)
        raise
