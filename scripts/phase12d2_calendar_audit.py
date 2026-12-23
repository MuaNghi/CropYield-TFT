from pathlib import Path
from datetime import datetime
import json
import hashlib
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

PREVIOUS = (
    ROOT / "reports" / "phase12d1" /
    "20261223_083754_976655"
)

PHASE12C = (
    ROOT / "reports" / "phase12c" /
    "20261223_081318_209079"
)

OUT = ROOT / "reports" / "phase12d2" / RUN_ID

DATA_OUT = (
    ROOT / "data" / "external" /
    "mekong_calendar" / RUN_ID
)

OUT.mkdir(parents=True, exist_ok=False)
DATA_OUT.mkdir(parents=True, exist_ok=False)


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
print("PHASE 12D2 - MEKONG RICEATLAS CALENDAR AUDIT")
print("CALENDAR EXTRACTION AND SEMANTIC REVIEW")
print("NO MODEL TRAINING - NO V1 MODIFICATION")
print("=" * 75)

# ==========================================================
# 1. VERIFY PREVIOUS PHASE
# ==========================================================

print("\n[1/9] Verifying previous phases...")

previous = read_json(
    PREVIOUS / "summary.json"
)

require(
    previous["complete"],
    "Previous phase incomplete."
)

require(
    previous["riceatlas_read_success"],
    "RiceAtlas read failed."
)

require(
    len(
        previous[
            "riceatlas_name_matched_provinces"
        ]
    ) == 13,
    "Incomplete province coverage."
)

require(
    not previous[
        "riceatlas_name_unmatched_provinces"
    ],
    "Unmatched provinces detected."
)

stage_summary = read_json(
    PHASE12C / "summary.json"
)

staging_path = (
    Path(stage_summary["data_path"]) /
    "mekong_standardized_staging.csv"
)

calendar_path = (
    PREVIOUS /
    "mekong_calendar_candidates.csv"
)

source_zip = (
    ROOT / "data" / "raw" / "riceatlas" /
    "RiceCalendar_v1.zip"
)

require(
    source_zip.is_file(),
    "RiceAtlas source ZIP missing."
)

protected_paths = [
    staging_path,
    calendar_path,
    source_zip
]

protected_hashes = {
    str(path): sha256(path)
    for path in protected_paths
}

staging = pd.read_csv(
    staging_path,
    encoding="utf-8-sig"
)

calendar = pd.read_csv(
    calendar_path,
    encoding="utf-8-sig"
)

require(
    len(staging) == 780,
    "Unexpected staging dataset size."
)

require(
    len(calendar) == 13,
    "Unexpected RiceAtlas province count."
)

require(
    not calendar[
        "audit_province"
    ].duplicated().any(),
    "Duplicate province calendar."
)

require(
    set(calendar["audit_province"]) ==
    set(staging["province"]),
    "Province coverage mismatch."
)

print("Previous phase verification: PASS")

# ==========================================================
# 2. VERIFY ACTUAL CALENDAR SCHEMA
# ==========================================================

print("\n[2/9] Checking RiceAtlas calendar schema...")

date_fields = [
    "PLANT_ST",
    "PLANT_PK",
    "PLANT_END",
    "HARV_ST",
    "HARV_PK",
    "HARV_END"
]

required_columns = [
    "audit_province",
    "NAME1",
    "NAME2",
    "NAME3"
]

for slot in [1, 2, 3]:

    required_columns.extend(
        f"{field}{slot}"
        for field in date_fields
    )

missing_columns = [
    column
    for column in required_columns
    if column not in calendar.columns
]

require(
    not missing_columns,
    f"Missing calendar columns: {missing_columns}"
)

print("Calendar schema: PASS")

print("\nActual seasonal fields:")

print(
    calendar[
        [
            "audit_province",
            "NAME1",
            "NAME2",
            "NAME3",
            "NUM_CROP"
        ]
    ].to_string(index=False)
)

# ==========================================================
# 3. CONVERT WIDE CALENDAR TO LONG FORMAT
# ==========================================================

print("\n[3/9] Extracting individual seasonal records...")

rows = []

for _, record in calendar.iterrows():

    for slot in [1, 2, 3]:

        season_name = record[f"NAME{slot}"]

        if pd.isna(season_name):
            continue

        if not str(season_name).strip():
            continue

        row = {
            "region": "mekong_delta",
            "province": record["audit_province"],
            "riceatlas_slot": slot,
            "riceatlas_season": str(
                season_name
            ).strip(),
            "source_record_index": record.get(
                "source_record_index"
            ),
            "source_objectid": record.get(
                "OBJECTID"
            ),
            "num_crop": record.get(
                "NUM_CROP"
            )
        }

        for field in date_fields:

            row[field.lower() + "_raw"] = (
                record[f"{field}{slot}"]
            )

        for field in [
            "SEED_AGE",
            "MATURITYS",
            "MATURITYE",
            "MATURITY"
        ]:

            row[field.lower() + "_raw"] = (
                record.get(f"{field}{slot}")
            )

        row["calendar_approved"] = False

        rows.append(row)

long = pd.DataFrame(rows)

require(
    len(long) == 39,
    f"Unexpected seasonal records: {len(long)}"
)

require(
    not long[
        ["province", "riceatlas_slot"]
    ].duplicated().any(),
    "Duplicate seasonal calendar keys."
)

print("Seasonal calendar rows:", len(long))

print(
    long.groupby(
        "riceatlas_season"
    ).size().to_string()
)

# ==========================================================
# 4. AUDIT RAW DATE VALUES
# ==========================================================

print("\n[4/9] Auditing raw calendar date values...")

raw_date_columns = [
    field.lower() + "_raw"
    for field in date_fields
]

date_audit = []

for column in raw_date_columns:

    values = long[column]

    numeric = pd.to_numeric(
        values,
        errors="coerce"
    )

    finite = (
        numeric.notna() &
        np.isfinite(numeric)
    )

    possible_doy = (
        finite &
        numeric.between(1, 366) &
        numeric.mod(1).eq(0)
    )

    date_audit.append({
        "field": column,
        "records": len(values),
        "missing": int(values.isna().sum()),
        "numeric": int(finite.sum()),
        "integer_1_to_366": int(
            possible_doy.sum()
        ),
        "numeric_min": (
            float(numeric[finite].min())
            if finite.any()
            else None
        ),
        "numeric_max": (
            float(numeric[finite].max())
            if finite.any()
            else None
        ),
        "unique_raw_values": "|".join(
            sorted(
                values.dropna()
                .astype(str)
                .unique()
                .tolist()
            )
        ),
        "date_encoding_verified": False
    })

date_audit = pd.DataFrame(date_audit)

export(
    date_audit,
    OUT / "calendar_date_value_audit.csv"
)

print(
    date_audit.drop(
        columns=["unique_raw_values"]
    ).to_string(index=False)
)

# Values between 1 and 366 are only possible DOY.
# Their meaning must be verified using documentation.

long["raw_dates_complete"] = (
    long[raw_date_columns]
    .notna()
    .all(axis=1)
)

long["date_encoding_verified"] = False

long["harvest_year_convention_verified"] = False

long["forecast_cutoff_verified"] = False

# ==========================================================
# 5. READ RICEATLAS VARIABLE DOCUMENTATION
# ==========================================================

print("\n[5/9] Reading RiceAtlas documentation...")

riceatlas_root = (
    ROOT / "data" / "raw" / "riceatlas"
)

documentation_files = sorted(
    riceatlas_root.glob(
        "*variables*.tab"
    )
)

require(
    bool(documentation_files),
    "RiceAtlas variable documentation missing."
)

documentation_sections = []

for path in documentation_files:

    text = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    documentation_sections.append(
        f"\nSOURCE: {path.name}\n{text}"
    )

    print(f"\nDOCUMENT: {path.name}")
    print(text)

documentation_text = "\n".join(
    documentation_sections
)

(
    OUT / "riceatlas_variable_documentation.txt"
).write_text(
    documentation_text,
    encoding="utf-8"
)

# ==========================================================
# 6. BUILD PROVISIONAL SEASON MAPPING
# ==========================================================

print("\n[6/9] Preparing season mapping candidates...")

mapping_rows = []

for province in sorted(
    staging["province"].unique()
):

    province_calendar = long.loc[
        long["province"].eq(province)
    ]

    for kaggle_season in [
        "dong_xuan",
        "he_thu-thu_dong"
    ]:

        if kaggle_season == "dong_xuan":

            candidates = province_calendar.loc[
                province_calendar[
                    "riceatlas_season"
                ].str.lower().eq(
                    "winter-spring"
                )
            ]

            mapping_type = (
                "provisional_name_equivalence"
            )

        else:

            candidates = province_calendar.loc[
                province_calendar[
                    "riceatlas_season"
                ].str.lower().isin([
                    "spring-summer",
                    "summer-autumn"
                ])
            ]

            mapping_type = (
                "unverified_combined_season"
            )

        mapping_rows.append({
            "province": province,
            "kaggle_season": kaggle_season,
            "candidate_riceatlas_slots":
                "|".join(
                    candidates[
                        "riceatlas_slot"
                    ].astype(str)
                ),
            "candidate_riceatlas_names":
                "|".join(
                    candidates[
                        "riceatlas_season"
                    ].astype(str)
                ),
            "candidate_count": len(candidates),
            "mapping_type": mapping_type,
            "mapping_approved": False,
            "weather_window_approved": False
        })

mapping = pd.DataFrame(mapping_rows)

require(
    len(mapping) == 26,
    "Unexpected season mapping count."
)

export(
    mapping,
    DATA_OUT / "season_mapping_candidates.csv"
)

print(
    mapping.groupby(
        [
            "kaggle_season",
            "mapping_type",
            "candidate_count"
        ]
    ).size().to_string()
)

# ==========================================================
# 7. INSPECT V1 WEATHER AND SOIL CONFIGURATION
# ==========================================================

print("\n[7/9] Inspecting V1 source configuration...")

script_names = [
    "phase02_collect_weather.py",
    "phase03b2_build_season_windows.py",
    "phase03c_collect_soilgrids.py",
    "phase03c2_audit_soil_pixels.py",
    "phase03c3_finalize_soil.py",
    "phase04a_integrate_datasets.py"
]

pattern = re.compile(
    r"https?://|"
    r"NASA|POWER|ERA5|OPEN.METEO|"
    r"SOILGRIDS|"
    r"T2M|RH2M|PRECTOT|"
    r"ALLSKY|WS2M|GWETROOT|"
    r"latitude|longitude|"
    r"depth|0-5cm|5-15cm|15-30cm|"
    r"cutoff|forecast|"
    r"plant_pk|harv_pk|harv_end|"
    r"timedelta|day.of.year|"
    r"area_lag2|weather_days|"
    r"soil_ph|soil_soc|"
    r"soil_nitrogen",
    re.IGNORECASE
)

source_inventory = []
source_matches = []

for name in script_names:

    path = ROOT / "scripts" / name

    if not path.is_file():

        source_inventory.append({
            "script": name,
            "exists": False,
            "sha256": None,
            "matched_lines": 0
        })

        continue

    original_hash = sha256(path)

    protected_hashes[str(path)] = original_hash

    lines = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    ).splitlines()

    matched = 0

    for line_number, line in enumerate(
        lines, start=1
    ):

        if pattern.search(line):

            # Avoid printing obvious credential lines.

            if re.search(
                r"password|secret|"
                r"api[_-]?key|token|"
                r"authorization",
                line,
                re.IGNORECASE
            ):
                continue

            source_matches.append({
                "script": name,
                "line": line_number,
                "content": line.strip()
            })

            matched += 1

    source_inventory.append({
        "script": name,
        "exists": True,
        "sha256": original_hash,
        "matched_lines": matched
    })

    print(
        f"{name}: {matched} relevant lines"
    )

export(
    pd.DataFrame(source_inventory),
    OUT / "v1_source_inventory.csv"
)

export(
    pd.DataFrame(
        source_matches,
        columns=[
            "script",
            "line",
            "content"
        ]
    ),
    OUT / "v1_environment_configuration.csv"
)

# ==========================================================
# 8. EXPORT CALENDAR CANDIDATES
# ==========================================================

print("\n[8/9] Exporting calendar candidates...")

long = long.sort_values(
    ["province", "riceatlas_slot"]
).reset_index(drop=True)

export(
    long,
    DATA_OUT / "riceatlas_mekong_calendar_long.csv"
)

display_columns = [
    "province",
    "riceatlas_slot",
    "riceatlas_season"
] + raw_date_columns

print("\nFULL CALENDAR VALUES:")

print(
    long[display_columns].to_string(
        index=False
    )
)

coverage = (
    long.groupby("riceatlas_season")
    .agg(
        records=("province", "size"),
        provinces=("province", "nunique"),
        complete_raw_dates=(
            "raw_dates_complete",
            "sum"
        )
    )
    .reset_index()
)

export(
    coverage,
    OUT / "calendar_coverage_summary.csv"
)

print("\nCALENDAR COVERAGE:")

print(coverage.to_string(index=False))

# ==========================================================
# 9. VERIFY INTEGRITY AND SAVE FINAL REPORT
# ==========================================================

print("\n[9/9] Verifying protected source files...")

for path, expected_hash in protected_hashes.items():

    require(
        sha256(Path(path)) == expected_hash,
        f"Protected file changed: {path}"
    )

print(
    "Protected files unchanged:",
    len(protected_hashes)
)

summary = {
    "phase": "12D2_CALENDAR_AUDIT",
    "previous_phase_verified": True,
    "riceatlas_source_sha256":
        protected_hashes[str(source_zip)],
    "mekong_provinces":
        int(long["province"].nunique()),
    "riceatlas_season_names":
        sorted(
            long["riceatlas_season"]
            .unique().tolist()
        ),
    "calendar_records": len(long),
    "complete_raw_date_records":
        int(long["raw_dates_complete"].sum()),
    "incomplete_raw_date_records":
        int((~long["raw_dates_complete"]).sum()),
    "season_mapping_candidates": len(mapping),
    "approved_season_mappings": 0,
    "documentation_files":
        len(documentation_files),
    "v1_scripts_inspected":
        sum(
            row["exists"]
            for row in source_inventory
        ),
    "protected_files_verified":
        len(protected_hashes),
    "date_encoding_verified": False,
    "harvest_year_convention_verified": False,
    "combined_season_definition_verified": False,
    "forecast_cutoff_verified": False,
    "units_verified": False,
    "license_verified": False,
    "new_weather_downloaded": False,
    "new_soil_downloaded": False,
    "v1_test_data_loaded": False,
    "v1_model_modified": False,
    "model_retraining": False,
    "integration_approved": False,
    "training_approved": False,
    "complete": True,
    "data_path": str(DATA_OUT),
    "report_path": str(OUT)
}

save_json(
    OUT / "summary.json",
    summary
)

manifest = []

for folder in [OUT, DATA_OUT]:

    for path in sorted(folder.glob("*")):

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
print("FINAL CALENDAR AUDIT SUMMARY")
print("=" * 75)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\nSTATUS: CALENDAR EXTRACTION COMPLETE")
print("SEASON MAPPING APPROVAL: PENDING")
print("WEATHER DOWNLOAD APPROVAL: PENDING")
print("TRAINING APPROVAL: PENDING")
print("V1 ARTIFACTS PRESERVED")
print("=" * 75)
