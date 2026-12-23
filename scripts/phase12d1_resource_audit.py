from pathlib import Path
from datetime import datetime
import json
import hashlib
import unicodedata
import importlib.util
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = ROOT / "reports" / "phase12d1" / RUN_ID
OUT.mkdir(parents=True, exist_ok=False)

PHASE12C = (
    ROOT / "reports" / "phase12c" /
    "20261223_081318_209079"
)

PROVINCES = [
    "An Giang",
    "B\u1ea1c Li\u00eau",
    "B\u1ebfn Tre",
    "C\u00e0 Mau",
    "C\u1ea7n Th\u01a1",
    "H\u1eadu Giang",
    "Ki\u00ean Giang",
    "Long An",
    "S\u00f3c Tr\u0103ng",
    "Ti\u1ec1n Giang",
    "Tr\u00e0 Vinh",
    "V\u0129nh Long",
    "\u0110\u1ed3ng Th\u00e1p"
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
            indent=2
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


def normalize(value):
    value = str(value).lower().strip()
    value = value.replace("\u0111", "d")

    value = unicodedata.normalize(
        "NFKD", value
    )

    return " ".join(
        "".join(
            c for c in value
            if not unicodedata.combining(c)
        ).split()
    )


def export(df, filename):
    df.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig"
    )


print("=" * 70)
print("PHASE 12D1 - ENVIRONMENT RESOURCE AUDIT")
print("READ ONLY - NO TRAINING")
print("V1 MODELS AND DATASETS PRESERVED")
print("=" * 70)

# ==========================================================
# 1. VERIFY PHASE 12C
# ==========================================================

print("\n[1/7] Verifying Phase 12C...")

previous = read_json(
    PHASE12C / "summary.json"
)

require(
    previous["complete"],
    "Phase 12C incomplete."
)

require(
    previous["rows"] == 780,
    "Unexpected staging row count."
)

require(
    previous["strict_candidate_windows"] == 611,
    "Unexpected candidate window count."
)

manifest = read_json(
    PHASE12C / "output_manifest.json"
)

verified = 0

for entry in manifest:

    path = Path(entry["file"])

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    require(
        sha256(path) == entry["sha256"],
        f"Checksum mismatch: {path}"
    )

    verified += 1

    print(f"{path.name}: SHA256 PASS")

staging_path = (
    Path(previous["data_path"]) /
    "mekong_standardized_staging.csv"
)

staging = pd.read_csv(
    staging_path,
    encoding="utf-8-sig"
)

require(
    len(staging) == 780,
    "Staging dataset mismatch."
)

require(
    set(staging["province"]) == set(PROVINCES),
    "Province list mismatch."
)

print("Phase 12C: PASS")

# ==========================================================
# 2. CHECK EXISTING PYTHON LIBRARIES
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
    "torch",
    "pytorch_forecasting"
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
        f"{name}: "
        f"{'AVAILABLE' if available else 'MISSING'}"
    )

export(
    pd.DataFrame(library_rows),
    "python_library_audit.csv"
)

# ==========================================================
# 3. INVENTORY EXISTING V1 SCRIPTS
# ==========================================================

print("\n[3/7] Inspecting reusable V1 scripts...")

patterns = [
    "phase02*.py",
    "phase03a*.py",
    "phase03b*.py",
    "phase03c*.py",
    "phase04a*.py"
]

script_paths = set()

for pattern in patterns:

    script_paths.update(
        (ROOT / "scripts").glob(pattern)
    )

script_rows = []

for path in sorted(script_paths):

    script_rows.append({
        "script": path.name,
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path)
    })

    print(path.name)

export(
    pd.DataFrame(
        script_rows,
        columns=[
            "script",
            "path",
            "bytes",
            "sha256"
        ]
    ),
    "reusable_v1_scripts.csv"
)

# ==========================================================
# 4. LOCATE RICEATLAS RESOURCES
# ==========================================================

print("\n[4/7] Locating RiceAtlas resources...")

riceatlas_root = (
    ROOT / "data" / "raw" / "riceatlas"
)

riceatlas_files = []

if riceatlas_root.exists():

    riceatlas_files = sorted(
        path for path in riceatlas_root.rglob("*")
        if path.is_file()
    )

riceatlas_rows = []

for path in riceatlas_files:

    riceatlas_rows.append({
        "file": path.name,
        "path": str(path),
        "bytes": path.stat().st_size
    })

    print(
        f"{path.name} | "
        f"{path.stat().st_size:,} bytes"
    )

export(
    pd.DataFrame(
        riceatlas_rows,
        columns=["file", "path", "bytes"]
    ),
    "riceatlas_file_inventory.csv"
)

zip_candidates = [
    path for path in riceatlas_files
    if path.suffix.lower() == ".zip"
]

shp_candidates = [
    path for path in riceatlas_files
    if path.suffix.lower() == ".shp"
]

zip_rows = []
geo_sources = []

for path in shp_candidates:

    geo_sources.append({
        "type": "shapefile",
        "path": str(path),
        "uri": str(path)
    })

for path in zip_candidates:

    try:

        with zipfile.ZipFile(path) as archive:

            members = archive.namelist()

            for member in members:

                zip_rows.append({
                    "archive": str(path),
                    "member": member
                })

                if member.lower().endswith(".shp"):

                    geo_sources.append({
                        "type": "zip_shapefile",
                        "path": str(path),
                        "uri": (
                            "zip://" +
                            path.as_posix() +
                            "!" + member
                        )
                    })

    except zipfile.BadZipFile:

        print(
            f"WARNING: Invalid ZIP: {path.name}"
        )

export(
    pd.DataFrame(
        zip_rows,
        columns=["archive", "member"]
    ),
    "riceatlas_archive_contents.csv"
)

# ==========================================================
# 5. AUDIT RICEATLAS MEKONG COVERAGE
# ==========================================================

print("\n[5/7] Inspecting RiceAtlas geography...")

geo_errors = []
geo_schema = []
match_rows = []
candidate_frames = []
geo_read_success = False

if importlib.util.find_spec("geopandas"):

    import geopandas as gpd

    for source in geo_sources:

        try:

            geo = gpd.read_file(
                source["uri"]
            )

            geo_read_success = True

            print(
                f"Loaded: {source['uri']}"
            )

            print(
                f"Records: {len(geo)}"
            )

            print(f"CRS: {geo.crs}")

            attributes = pd.DataFrame(
                geo.drop(
                    columns=[geo.geometry.name]
                )
            )

            geo_schema.append({
                "source": source["uri"],
                "records": len(geo),
                "crs": str(geo.crs),
                "columns": list(
                    attributes.columns
                )
            })

            text_columns = [
                column
                for column in attributes.columns
                if (
                    pd.api.types.is_object_dtype(
                        attributes[column]
                    )
                    or
                    pd.api.types.is_string_dtype(
                        attributes[column]
                    )
                )
            ]

            normalized = {
                column: attributes[column]
                .fillna("")
                .map(normalize)
                for column in text_columns
            }

            vietnam_mask = pd.Series(
                False,
                index=attributes.index
            )

            for column in text_columns:

                vietnam_mask |= (
                    normalized[column].str.contains(
                        r"\bviet\s*nam\b",
                        regex=True
                    )
                    |
                    normalized[column].eq("vnm")
                )

            print(
                "Vietnam candidate records:",
                int(vietnam_mask.sum())
            )

            for province in PROVINCES:

                key = normalize(province)

                province_mask = pd.Series(
                    False,
                    index=attributes.index
                )

                matched_columns = []

                for column in text_columns:

                    values = normalized[column]

                    matches = values.map(
                        lambda value: key in [
                            part.strip()
                            for part in
                            value.replace(
                                ";", "|"
                            ).split("|")
                        ]
                    )

                    if matches.any():

                        matched_columns.append(
                            column
                        )

                    province_mask |= matches

                confirmed_country = (
                    province_mask & vietnam_mask
                )

                count = int(
                    confirmed_country.sum()
                )

                match_rows.append({
                    "province": province,
                    "source": source["uri"],
                    "name_matches": int(
                        province_mask.sum()
                    ),
                    "vietnam_name_matches": count,
                    "matched_columns": "|".join(
                        matched_columns
                    ),
                    "calendar_approved": False
                })

                if count:

                    subset = attributes.loc[
                        confirmed_country
                    ].copy()

                    subset.insert(
                        0,
                        "audit_province",
                        province
                    )

                    subset.insert(
                        1,
                        "source_record_index",
                        subset.index
                    )

                    subset.insert(
                        2,
                        "audit_source",
                        source["uri"]
                    )

                    candidate_frames.append(
                        subset
                    )

                print(
                    f"{province}: "
                    f"{count} Vietnam name matches"
                )

            if vietnam_mask.any():

                export(
                    attributes.loc[
                        vietnam_mask
                    ],
                    "riceatlas_vietnam_attributes.csv"
                )

                break

        except Exception as error:

            geo_errors.append({
                "source": source["uri"],
                "error": str(error)
            })

            print(
                f"Geography review: {error}"
            )

else:

    geo_errors.append({
        "error": "geopandas unavailable"
    })

save_json(
    OUT / "riceatlas_attribute_schema.json",
    geo_schema
)

save_json(
    OUT / "riceatlas_read_errors.json",
    geo_errors
)

matches = pd.DataFrame(
    match_rows,
    columns=[
        "province",
        "source",
        "name_matches",
        "vietnam_name_matches",
        "matched_columns",
        "calendar_approved"
    ]
)

export(
    matches,
    "mekong_riceatlas_name_matches.csv"
)

if candidate_frames:

    export(
        pd.concat(
            candidate_frames,
            ignore_index=True
        ),
        "mekong_calendar_candidates.csv"
    )

# ==========================================================
# 6. LOCATE SOURCE METADATA
# ==========================================================

print("\n[6/7] Inspecting Kaggle source metadata...")

metadata_rows = []

search_roots = [
    ROOT / "data" / "external",
    ROOT / "reports" / "phase12a",
    ROOT / "reports" / "phase12b"
]

keywords = [
    "metadata",
    "license",
    "readme",
    "source",
    "manifest",
    "summary",
    "description"
]

for folder in search_roots:

    if not folder.exists():
        continue

    for path in sorted(folder.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".json", ".md", ".txt", ".pdf"
        }:
            continue

        if not any(
            key in path.name.lower()
            for key in keywords
        ):
            continue

        metadata_rows.append({
            "file": path.name,
            "path": str(path),
            "bytes": path.stat().st_size
        })

        print(path.name)

export(
    pd.DataFrame(
        metadata_rows,
        columns=["file", "path", "bytes"]
    ),
    "source_metadata_inventory.csv"
)

review = staging.loc[
    staging["target_review_required"]
].copy()

export(
    review,
    "unresolved_yield_records.csv"
)

# ==========================================================
# 7. FINAL AUDIT
# ==========================================================

print("\n[7/7] Exporting resource audit...")

if not matches.empty:

    matched_provinces = sorted(
        matches.loc[
            matches[
                "vietnam_name_matches"
            ].gt(0),
            "province"
        ].unique().tolist()
    )

else:

    matched_provinces = []

unmatched = [
    province
    for province in PROVINCES
    if province not in matched_provinces
]

summary = {
    "phase": "12D1_RESOURCE_AUDIT",
    "phase12c_verified": True,
    "verified_staging_files": verified,
    "mekong_rows": len(staging),
    "mekong_provinces": len(PROVINCES),
    "strict_candidate_windows": 611,
    "reusable_v1_scripts": len(script_rows),
    "riceatlas_files": len(riceatlas_files),
    "riceatlas_geo_sources": len(geo_sources),
    "riceatlas_read_success": geo_read_success,
    "riceatlas_name_matched_provinces":
        matched_provinces,
    "riceatlas_name_unmatched_provinces":
        unmatched,
    "metadata_files_found": len(metadata_rows),
    "yield_records_pending_review": len(review),
    "units_verified": False,
    "license_verified": False,
    "weather_cutoff_verified": False,
    "season_calendar_verified": False,
    "new_weather_downloaded": False,
    "new_soil_downloaded": False,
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

print("\n" + "=" * 70)
print("FINAL RESOURCE AUDIT SUMMARY")
print("=" * 70)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\nSTATUS: RESOURCE AUDIT COMPLETE")
print("CALENDAR APPROVAL: PENDING")
print("TRAINING APPROVAL: PENDING")
print("V1 ARTIFACTS PRESERVED")
print("=" * 70)
