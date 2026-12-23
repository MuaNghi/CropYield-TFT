from pathlib import Path
from datetime import datetime
import ast
import hashlib
import importlib.util
import json
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

PREVIOUS = (
    ROOT / "reports" / "phase12d3b" /
    "20261223_084252_459063"
)

PILOT = (
    ROOT / "reports" / "phase12d3a" /
    "20261223_084103_370824"
)

OUT = (
    ROOT / "reports" /
    "phase12d4a" / RUN_ID
)

OUT.mkdir(parents=True, exist_ok=False)

SCRIPTS = [
    "phase03c_collect_soilgrids.py",
    "phase03c2_audit_soil_pixels.py",
    "phase03c3_finalize_soil.py"
]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def export(df, path):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


print("=" * 75)
print("PHASE 12D4A - SOILGRIDS RESOURCE AUDIT")
print("READ ONLY - NO MODEL TRAINING")
print("V1 ARTIFACTS REMAIN UNCHANGED")
print("=" * 75)

# ==========================================================
# 1. VERIFY WEATHER COLLECTION
# ==========================================================

print("\n[1/7] Verifying Phase 12D3B...")

previous = read_json(
    PREVIOUS / "summary.json"
)

require(
    previous["complete"]
    and previous["full_weather_download_complete"],
    "Weather collection incomplete."
)

require(
    previous["province_weather_rows"] == 147199,
    "Unexpected weather row count."
)

require(
    previous["missing_weather_values"] == 0,
    "Missing weather data."
)

require(
    previous["physical_quality_pass"],
    "Weather quality audit failed."
)

protected = {}

for entry in read_json(
    PREVIOUS / "output_manifest.json"
):

    path = Path(entry["file"])

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    require(
        sha256(path) == entry["sha256"],
        f"Checksum mismatch: {path}"
    )

    protected[str(path)] = entry["sha256"]

    print(f"{path.name}: SHA256 PASS")

# Verify the original NASA POWER responses.

metadata = read_json(
    PREVIOUS / "api_response_metadata.json"
)

require(
    len(metadata) == 48,
    "Unexpected API response count."
)

for item in metadata:

    path = Path(item["raw_file"])

    require(
        sha256(path) == item["sha256"],
        f"Weather cache checksum mismatch: {path}"
    )

    protected[str(path)] = item["sha256"]

print("NASA POWER raw responses: 48/48 PASS")

# ==========================================================
# 2. CHECK GEOSPATIAL ENVIRONMENT
# ==========================================================

print("\n[2/7] Checking Python libraries...")

libraries = [
    "pandas",
    "numpy",
    "requests",
    "geopandas",
    "shapely",
    "rasterio",
    "pyproj",
    "fiona",
    "pyogrio",
    "xarray",
    "rioxarray",
    "owslib"
]

library_rows = []

for name in libraries:

    available = (
        importlib.util.find_spec(name)
        is not None
    )

    library_rows.append({
        "library": name,
        "available": available
    })

    print(
        name + ":",
        "AVAILABLE" if available else "MISSING"
    )

export(
    pd.DataFrame(library_rows),
    OUT / "python_library_audit.csv"
)

# ==========================================================
# 3. PREPARE ORIGINAL SOIL REFERENCE POINTS
# ==========================================================

print("\n[3/7] Preparing soil coordinate candidates...")

pilot_manifest = read_json(
    PILOT / "output_manifest.json"
)

coordinate_path = (
    PILOT / "mekong_coordinate_candidates.csv"
)

entry = next(
    item for item in pilot_manifest
    if Path(item["file"]).resolve()
    == coordinate_path.resolve()
)

require(
    sha256(coordinate_path) == entry["sha256"],
    "Coordinate checksum mismatch."
)

protected[str(coordinate_path)] = entry["sha256"]

coordinates = pd.read_csv(
    coordinate_path,
    encoding="utf-8-sig"
)

require(
    len(coordinates) == 13,
    "Expected 13 soil coordinate candidates."
)

require(
    coordinates["province"].is_unique,
    "Duplicate province names."
)

require(
    coordinates["inside_source_geometry"]
    .astype(str).str.lower().eq("true").all(),
    "Invalid reference geometry."
)

require(
    coordinates["latitude"].between(8, 12).all()
    and coordinates["longitude"].between(102, 108).all(),
    "Coordinates outside regional bounds."
)

soil_points = coordinates[
    ["province", "latitude", "longitude"]
].copy()

soil_points["region"] = "mekong_delta"

soil_points["depth"] = "5-15cm"
soil_points["statistic"] = "mean"

soil_points["coordinate_method"] = (
    "riceatlas_representative_point_unrounded"
)

soil_points["coordinate_approved"] = False

export(
    soil_points,
    OUT / "mekong_soil_coordinate_candidates.csv"
)

print(soil_points.to_string(index=False))

# ==========================================================
# 4. INSPECT EXISTING V1 SOIL SCRIPTS
# ==========================================================

print("\n[4/7] Inspecting V1 SoilGrids scripts...")

script_rows = []
config_rows = []
source_context = []

pattern = re.compile(
    r"soilgrids|isric|https?://|"
    r"wcs|wms|geotiff|raster|"
    r"depth|5-15cm|resolution|"
    r"pixel|nodata|buffer|"
    r"phh2o|soc|nitrogen|"
    r"clay|sand|silt|"
    r"scale|conversion|"
    r"median|mean|"
    r"latitude|longitude|"
    r"sample|transform|"
    r"quantile|factor",
    re.IGNORECASE
)

sensitive = re.compile(
    r"password|secret|token|"
    r"api_key|authorization",
    re.IGNORECASE
)

for filename in SCRIPTS:

    path = ROOT / "scripts" / filename

    require(
        path.is_file(),
        f"V1 script missing: {filename}"
    )

    protected[str(path)] = sha256(path)

    source = path.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    lines = source.splitlines()

    functions = [
        node.name
        for node in ast.walk(tree)
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef)
        )
    ]

    script_rows.append({
        "script": filename,
        "lines": len(lines),
        "sha256": protected[str(path)],
        "functions": functions
    })

    print(
        f"\n{filename}: "
        f"{len(lines)} lines"
    )

    print("Functions:", functions)

    selected = set()

    for index, line in enumerate(lines):

        if pattern.search(line):

            selected.update(
                range(
                    max(0, index - 2),
                    min(len(lines), index + 3)
                )
            )

    source_context.append(
        "\n" + "=" * 70
    )

    source_context.append(filename)

    source_context.append("=" * 70)

    for index in sorted(selected):

        line = lines[index]

        if sensitive.search(line):
            continue

        source_context.append(
            f"{index + 1:04d}: {line}"
        )

    for node in tree.body:

        if not isinstance(node, ast.Assign):
            continue

        for target in node.targets:

            if not isinstance(target, ast.Name):
                continue

            if sensitive.search(target.id):
                continue

            try:
                value = ast.literal_eval(node.value)
            except Exception:
                continue

            value_text = repr(value)

            if sensitive.search(value_text):
                continue

            config_rows.append({
                "script": filename,
                "line": node.lineno,
                "name": target.id,
                "value": value_text
            })

save_json(
    OUT / "v1_soil_script_inventory.json",
    script_rows
)

export(
    pd.DataFrame(
        config_rows,
        columns=["script", "line", "name", "value"]
    ),
    OUT / "v1_soil_configuration.csv"
)

(OUT / "v1_soil_source_context.txt").write_text(
    "\n".join(source_context),
    encoding="utf-8"
)

# ==========================================================
# 5. INVENTORY EXISTING SOIL RESOURCES
# ==========================================================

print("\n[5/7] Locating existing soil resources...")

resource_rows = []

for base in [
    ROOT / "data" / "raw",
    ROOT / "data" / "interim"
]:

    if not base.exists():
        continue

    for path in base.rglob("*"):

        if not path.is_file():
            continue

        relative = str(
            path.relative_to(ROOT)
        ).lower()

        if not any(
            word in relative
            for word in [
                "soil",
                "phh2o",
                "nitrogen",
                "clay",
                "sand",
                "silt"
            ]
        ):
            continue

        resource_rows.append({
            "file": str(path),
            "extension": path.suffix.lower(),
            "bytes": path.stat().st_size
        })

resources = pd.DataFrame(
    resource_rows,
    columns=["file", "extension", "bytes"]
)

export(
    resources,
    OUT / "soil_resource_inventory.csv"
)

print("Existing soil files:", len(resources))

if not resources.empty:

    print(
        resources.groupby("extension")
        .size().to_string()
    )

# ==========================================================
# 6. INSPECT PREVIOUS SOIL REPORTS
# ==========================================================

print("\n[6/7] Inspecting V1 soil reports...")

old_reports = []

for phase in [
    "phase03c",
    "phase03c2",
    "phase03c3"
]:

    base = ROOT / "reports" / phase

    if not base.exists():
        continue

    for path in sorted(
        base.rglob("summary.json")
    ):

        content = read_json(path)

        protected[str(path)] = sha256(path)

        old_reports.append({
            "phase": phase,
            "file": str(path),
            "sha256": protected[str(path)],
            "summary": content
        })

        print(
            phase + ":",
            path.parent.name
        )

save_json(
    OUT / "v1_soil_previous_reports.json",
    old_reports
)

# ==========================================================
# 7. VERIFY AND EXPORT FINAL SUMMARY
# ==========================================================

print("\n[7/7] Verifying protected files...")

for filename, expected in protected.items():

    require(
        sha256(Path(filename)) == expected,
        f"Protected file changed: {filename}"
    )

summary = {
    "phase": "12D4A_SOILGRIDS_RESOURCE_AUDIT",
    "weather_collection_verified": True,
    "weather_rows": previous[
        "province_weather_rows"
    ],
    "weather_raw_responses_verified": len(metadata),
    "soil_coordinate_candidates": len(soil_points),
    "requested_soil_depth": "5-15cm",
    "requested_soil_statistic": "mean",
    "v1_soil_scripts_inspected": len(script_rows),
    "v1_soil_configuration_entries": len(config_rows),
    "existing_soil_resources": len(resources),
    "v1_soil_reports_found": len(old_reports),
    "protected_files_verified": len(protected),
    "soil_coordinates_approved": False,
    "soil_sampling_method_approved": False,
    "soil_version_verified": False,
    "soil_unit_conversion_verified": False,
    "new_soil_downloaded": False,
    "soil_imputation": False,
    "v1_model_modified": False,
    "v1_test_data_loaded": False,
    "model_retraining": False,
    "integration_approved": False,
    "training_approved": False,
    "complete": True,
    "report_path": str(OUT)
}

save_json(
    OUT / "summary.json",
    summary
)

manifest = []

for path in sorted(OUT.glob("*")):

    if path.is_file():

        manifest.append({
            "file": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path)
        })

save_json(
    OUT / "output_manifest.json",
    manifest
)

print("\n" + "=" * 75)
print("FINAL SOILGRIDS RESOURCE AUDIT SUMMARY")
print("=" * 75)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\nSTATUS: SOIL RESOURCE AUDIT COMPLETE")
print("SOIL COLLECTION APPROVAL: PENDING")
print("TRAINING APPROVAL: PENDING")
print("V1 ARTIFACTS PRESERVED")
print("=" * 75)
