import re
import json
import shutil
import hashlib
import unicodedata
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import urlopen, Request
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from huggingface_hub import HfApi, hf_hub_download


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT_DIR = ROOT / "data" / "interim" / RUN_ID
REPORT_DIR = ROOT / "reports" / "phase03a" / RUN_ID

OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

KEYS = ["province", "year", "season"]

TABLES = [
    ("V06.16", "spring", "area_thousand_ha"),
    ("V06.22", "mua", "area_thousand_ha"),
    ("V06.18", "spring", "production_thousand_ton"),
    ("V06.24", "mua", "production_thousand_ton"),
]

PROVINCES = [
    "Hà Nội",
    "Hải Phòng",
    "Quảng Ninh",
    "Vĩnh Phúc",
    "Bắc Ninh",
    "Hải Dương",
    "Hưng Yên",
    "Thái Bình",
    "Hà Nam",
    "Nam Định",
    "Ninh Bình",
]


def save_csv(df, path):
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def normalize(value):

    value = str(value).strip().lower()
    value = value.replace("đ", "d")

    value = unicodedata.normalize("NFD", value)

    value = "".join(
        char for char in value
        if unicodedata.category(char) != "Mn"
    )

    value = re.sub(
        r"[^a-z0-9]+",
        " ",
        value
    )

    return value.strip()


def province_key(value):

    value = normalize(value)

    return re.sub(
        r"^(thanh pho|tinh|tp)\s+",
        "",
        value
    ).strip()


PROVINCE_MAP = {
    province_key(name): name
    for name in PROVINCES
}


def parse_year(value):

    matches = re.findall(
        r"(?<!\d)(?:19|20)\d{2}(?!\d)",
        str(value)
    )

    if len(matches) != 1:
        return None

    return int(matches[0])


def find_column(df, candidates):

    columns = {
        normalize(column): column
        for column in df.columns
    }

    for candidate in candidates:
        key = normalize(candidate)

        if key in columns:
            return columns[key]

    raise ValueError(
        f"Cannot identify column: {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def latest_summary(phase):

    files = sorted(
        (ROOT / "reports" / phase).glob(
            "*/summary.json"
        ),
        reverse=True
    )

    if not files:
        raise FileNotFoundError(
            f"No summary found for {phase}"
        )

    return load_json(files[0])


print("=" * 65)
print("PHASE 03A - CULTIVATION DATA COLLECTION")
print("=" * 65)


# ============================================================
# 2. VERIFY PREVIOUS PHASES
# ============================================================

print("\n[1/7] Validating previous phases...")

phase01 = latest_summary("phase01")
phase02 = latest_summary("phase02")

if not phase01.get("complete"):
    raise RuntimeError("Phase 01 is incomplete.")

if not phase02.get("complete"):
    raise RuntimeError("Phase 02 is incomplete.")

yield_path = Path(
    phase01["dataset_path"]
)

weather_path = Path(
    phase02["weather_dataset"]
)

if not yield_path.exists():
    raise FileNotFoundError(yield_path)

if not weather_path.exists():
    raise FileNotFoundError(weather_path)

if Path(
    phase02["yield_dataset"]
).resolve() != yield_path.resolve():

    raise RuntimeError(
        "Phase 01 and phase 02 lineage mismatch."
    )

yield_df = pd.read_csv(
    yield_path,
    encoding="utf-8-sig"
)

if len(yield_df) != 330:
    raise RuntimeError(
        "Unexpected number of yield labels."
    )

if yield_df.duplicated(KEYS).any():
    raise RuntimeError("Duplicate yield labels.")

if set(yield_df["province"]) != set(PROVINCES):
    raise RuntimeError("Province mapping mismatch.")

expected_keys = pd.MultiIndex.from_product(
    [
        PROVINCES,
        range(2010, 2025),
        ["spring", "mua"]
    ],
    names=KEYS
).to_frame(index=False)

key_check = expected_keys.merge(
    yield_df[KEYS],
    on=KEYS,
    how="outer",
    indicator=True,
    validate="one_to_one"
)

if not key_check["_merge"].eq("both").all():
    raise RuntimeError("Yield coverage mismatch.")

print("Phase 01: PASS")
print("Phase 02: PASS")
print("Yield labels:", len(yield_df))


# ============================================================
# 3. CONNECT TO ORIGINAL HF REVISION
# ============================================================

print("\n[2/7] Connecting to NSO dataset mirror...")

REPO_ID = phase01["repository"]
REVISION = phase01["revision"]

api = HfApi()

repo_files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset",
    revision=REVISION,
    token=False
)

RAW_DIR = (
    ROOT / "data" / "raw" / "nso" / REVISION
)

RAW_DIR.mkdir(parents=True, exist_ok=True)

print("Repository:", REPO_ID)
print("Pinned revision:", REVISION)


def find_table_file(table_id):

    native = (
        f"tables/"
        f"{table_id.replace('.', '_')}.parquet"
    )

    if native in repo_files:
        return native

    candidates = [
        filename
        for filename in repo_files
        if filename.endswith(
            f"__{table_id}.px.parquet"
        )
    ]

    if len(candidates) == 1:
        return candidates[0]

    raise FileNotFoundError(
        f"Cannot find {table_id}: {candidates}"
    )


# ============================================================
# 4. DOWNLOAD AREA AND PRODUCTION
# ============================================================

print("\n[3/7] Downloading cultivation tables...")

area_frames = []
production_frames = []
manifest = []

for table_id, season, variable in TABLES:

    filename = find_table_file(table_id)

    local_path = RAW_DIR / (
        f"{table_id}.parquet"
    )

    if not local_path.exists():

        downloaded = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            repo_type="dataset",
            revision=REVISION,
            token=False
        )

        shutil.copy2(
            downloaded,
            local_path
        )

    raw = pd.read_parquet(local_path)

    province_col = find_column(
        raw,
        [
            "Tỉnh, thành phố",
            "Province",
            "Địa phương"
        ]
    )

    year_col = find_column(
        raw,
        ["Năm", "Year"]
    )

    value_col = find_column(
        raw,
        ["value", "giá trị"]
    )

    df = pd.DataFrame({
        "province_source": raw[province_col],
        "year_source": raw[year_col],
        "value_source": raw[value_col]
    })

    df["province"] = df[
        "province_source"
    ].map(
        lambda value: PROVINCE_MAP.get(
            province_key(value)
        )
    )

    df["year"] = df[
        "year_source"
    ].map(parse_year)

    df["season"] = season
    df["source_table"] = table_id

    df[variable] = pd.to_numeric(
        df["value_source"]
        .astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False),
        errors="coerce"
    )

    # Earlier area data is required for lagged features.

    start_year = (
        2008
        if variable == "area_thousand_ha"
        else 2010
    )

    mask = (
        df["province"].notna()
        & df["year"].between(
            start_year,
            2024
        )
    )

    df = df.loc[mask].copy()

    df["year"] = df["year"].astype(int)

    duplicate_mask = df.duplicated(
        KEYS,
        keep=False
    )

    duplicate_rows = df.loc[
        duplicate_mask
    ]

    save_csv(
        duplicate_rows,
        REPORT_DIR / f"{table_id}_duplicates.csv"
    )

    if duplicate_mask.any():
        raise RuntimeError(
            f"Duplicate keys in {table_id}"
        )

    valid_mask = (
        df[variable].notna()
        & np.isfinite(df[variable])
        & (df[variable] > 0)
    )

    invalid = df.loc[~valid_mask].copy()

    save_csv(
        invalid,
        REPORT_DIR / f"{table_id}_invalid.csv"
    )

    valid = df.loc[valid_mask].copy()

    save_csv(
        df,
        REPORT_DIR / f"{table_id}_filtered.csv"
    )

    valid = valid[
        KEYS + [variable, "source_table"]
    ]

    if variable == "area_thousand_ha":

        valid["area_ha"] = (
            valid[variable] * 1000
        )

        area_frames.append(valid)

        unit = "thousand ha"

    else:

        valid["production_ton"] = (
            valid[variable] * 1000
        )

        production_frames.append(valid)

        unit = "thousand ton"

    manifest.append({
        "repository": REPO_ID,
        "revision": REVISION,
        "table": table_id,
        "season": season,
        "variable": variable,
        "original_unit": unit,
        "filename": filename,
        "local_path": str(local_path),
        "sha256": sha256_file(local_path),
        "raw_rows": len(raw),
        "filtered_rows": len(df),
        "valid_rows": len(valid),
        "invalid_rows": len(invalid)
    })

    print(
        f"{table_id} | {season} | "
        f"valid={len(valid)} | invalid={len(invalid)}"
    )


area = pd.concat(
    area_frames,
    ignore_index=True
).sort_values(KEYS)

production = pd.concat(
    production_frames,
    ignore_index=True
).sort_values(KEYS)

if area.duplicated(KEYS).any():
    raise RuntimeError("Duplicate area keys.")

if production.duplicated(KEYS).any():
    raise RuntimeError("Duplicate production keys.")

save_csv(
    area,
    OUT_DIR / "rice_area_historical.csv"
)

save_csv(
    production,
    OUT_DIR / "rice_production_audit_only.csv"
)

save_json(
    manifest,
    REPORT_DIR / "source_manifest.json"
)


# ============================================================
# 5. CHECK YIELD CONSISTENCY
# ============================================================

print("\n[4/7] Auditing yield consistency...")

audit = yield_df[
    KEYS + ["yield_ton_ha"]
].merge(
    area[KEYS + ["area_ha"]],
    on=KEYS,
    how="left",
    validate="one_to_one"
).merge(
    production[
        KEYS + ["production_ton"]
    ],
    on=KEYS,
    how="left",
    validate="one_to_one"
)

audit["calculated_yield_ton_ha"] = (
    audit["production_ton"]
    / audit["area_ha"]
)

audit["absolute_difference_ton_ha"] = (
    audit["calculated_yield_ton_ha"]
    - audit["yield_ton_ha"]
).abs()

# Heuristic audit threshold, not an official standard.

AUDIT_THRESHOLD = 0.15

audit["review_required"] = (
    audit["calculated_yield_ton_ha"].isna()
    | (
        audit["absolute_difference_ton_ha"]
        > AUDIT_THRESHOLD
    )
)

save_csv(
    audit,
    REPORT_DIR / "yield_consistency_audit.csv"
)

save_csv(
    audit[audit["review_required"]],
    REPORT_DIR / "yield_review_required.csv"
)

print("Yield audit rows:", len(audit))

print(
    "Rows requiring review:",
    int(audit["review_required"].sum())
)

print(
    "Mean absolute difference:",
    audit["absolute_difference_ton_ha"].mean()
)


# ============================================================
# 6. BUILD LEAKAGE-AWARE AREA FEATURE
# ============================================================

print("\n[5/7] Building historical area features...")

lagged_area = area[
    KEYS + ["area_ha"]
].copy()

lagged_area["area_source_year"] = (
    lagged_area["year"]
)

lagged_area["year"] = (
    lagged_area["year"] + 2
)

lagged_area = lagged_area.rename(
    columns={
        "area_ha": "area_lag2_ha"
    }
)

features = yield_df[
    KEYS
].merge(
    lagged_area,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

available = features[
    "area_lag2_ha"
].notna()

if not (
    features.loc[
        available,
        "area_source_year"
    ]
    ==
    features.loc[
        available,
        "year"
    ] - 2
).all():

    raise RuntimeError(
        "Invalid area feature year."
    )

features["area_source_year"] = (
    features["area_source_year"]
    .astype("Int64")
)

missing_features = features[
    ~available
].copy()

save_csv(
    features,
    OUT_DIR / "cultivation_features.csv"
)

save_csv(
    missing_features,
    REPORT_DIR / "missing_cultivation_features.csv"
)

print(
    "Historical area rows:",
    len(area)
)

print(
    "Production audit rows:",
    len(production)
)

print(
    "Area lag-2 feature rows:",
    len(features)
)

print(
    "Missing area features:",
    len(missing_features)
)

save_json({
    "candidate_model_features": [
        "area_lag2_ha"
    ],
    "join_keys": KEYS,
    "metadata_only": [
        "area_source_year"
    ],
    "forbidden_model_features": [
        "production_ton",
        "production_thousand_ton",
        "area_ha_current_season_final",
        "calculated_yield_ton_ha",
        "absolute_difference_ton_ha",
        "review_required"
    ],
    "publication_time_verified": False,
    "note": (
        "Two-year lag is a conservative proxy. "
        "Historical publication vintages must "
        "still be verified."
    )
}, REPORT_DIR / "feature_policy.json")


# ============================================================
# 7. DISCOVER RICEATLAS CALENDAR FILES
# ============================================================

print("\n[6/7] Discovering RiceAtlas dataset...")

RICEATLAS_DOI = "doi:10.7910/DVN/JE6R2R"

RICEATLAS_API = (
    "https://dataverse.harvard.edu"
    "/api/datasets/:persistentId/?"
    + urlencode({
        "persistentId": RICEATLAS_DOI
    })
)

RICEATLAS_RAW = (
    ROOT / "data" / "raw" / "riceatlas"
)

RICEATLAS_RAW.mkdir(
    parents=True,
    exist_ok=True
)

riceatlas_status = "NOT_CHECKED"
riceatlas_file_count = 0

try:

    request = Request(
        RICEATLAS_API,
        headers={
            "User-Agent": "CropYieldTFT-Research/1.0"
        }
    )

    with urlopen(
        request,
        timeout=60
    ) as response:

        raw_metadata = response.read()

    payload = json.loads(
        raw_metadata.decode("utf-8")
    )

    if payload.get("status") != "OK":
        raise RuntimeError(
            "RiceAtlas API returned an error."
        )

    dataset = payload["data"]
    version = dataset["latestVersion"]

    metadata_path = (
        RICEATLAS_RAW
        / f"metadata_{RUN_ID}.json"
    )

    metadata_path.write_bytes(raw_metadata)

    inventory = []

    for entry in version.get("files", []):

        datafile = entry.get("dataFile", {})

        file_id = datafile.get("id")

        file_size = datafile.get(
            "filesize",
            0
        )

        inventory.append({
            "file_id": file_id,
            "filename": datafile.get(
                "filename",
                entry.get("label", "")
            ),
            "size_bytes": file_size,
            "size_mb": round(
                file_size / 1024 / 1024,
                3
            ),
            "content_type": datafile.get(
                "contentType",
                ""
            ),
            "restricted": bool(
                entry.get("restricted", False)
            ),
            "download_url": (
                "https://dataverse.harvard.edu"
                f"/api/access/datafile/{file_id}"
                if file_id
                else ""
            )
        })

    inventory_df = pd.DataFrame(inventory)

    save_csv(
        inventory_df,
        REPORT_DIR / "riceatlas_file_inventory.csv"
    )

    riceatlas_file_count = len(inventory_df)

    riceatlas_status = (
        "INVENTORY_COMPLETE"
        if riceatlas_file_count > 0
        else "NO_FILES_FOUND"
    )

    print(
        "RiceAtlas files:",
        riceatlas_file_count
    )

    if not inventory_df.empty:

        print(
            inventory_df[
                [
                    "file_id",
                    "filename",
                    "size_mb",
                    "restricted"
                ]
            ].to_string(index=False)
        )

except Exception as exc:

    riceatlas_status = "API_REVIEW_REQUIRED"

    print(
        "RiceAtlas API warning:",
        str(exc)
    )

    save_json({
        "status": riceatlas_status,
        "error": str(exc),
        "dataset_url": (
            "https://doi.org/"
            "10.7910/DVN/JE6R2R"
        )
    }, REPORT_DIR / "riceatlas_error.json")


# ============================================================
# 8. BUILD COVERAGE REPORT
# ============================================================

expected_area = pd.MultiIndex.from_product(
    [
        PROVINCES,
        range(2008, 2025),
        ["spring", "mua"]
    ],
    names=KEYS
).to_frame(index=False)

area_coverage = expected_area.merge(
    area[KEYS],
    on=KEYS,
    how="left",
    indicator=True,
    validate="one_to_one"
)

missing_area = area_coverage[
    area_coverage["_merge"] == "left_only"
]

save_csv(
    missing_area,
    REPORT_DIR / "missing_historical_area.csv"
)

production_coverage = expected_keys.merge(
    production[KEYS],
    on=KEYS,
    how="left",
    indicator=True,
    validate="one_to_one"
)

missing_production = production_coverage[
    production_coverage["_merge"] == "left_only"
]

save_csv(
    missing_production,
    REPORT_DIR / "missing_production.csv"
)

audit_review_rows = int(
    audit["review_required"].sum()
)

all_invalid_rows = int(
    sum(
        record["invalid_rows"]
        for record in manifest
    )
)

complete = (
    len(missing_area) == 0
    and len(missing_production) == 0
    and len(missing_features) == 0
    and audit_review_rows == 0
    and all_invalid_rows == 0
)

summary = {
    "revision": REVISION,
    "yield_labels": len(yield_df),
    "expected_area_rows": len(expected_area),
    "actual_area_rows": len(area),
    "missing_area_rows": len(missing_area),
    "expected_production_rows": len(expected_keys),
    "actual_production_rows": len(production),
    "missing_production_rows": len(missing_production),
    "cultivation_feature_rows": len(features),
    "missing_cultivation_features": len(missing_features),
    "invalid_source_rows": all_invalid_rows,
    "audit_review_rows": audit_review_rows,
    "audit_threshold_ton_ha": AUDIT_THRESHOLD,
    "riceatlas_status": riceatlas_status,
    "riceatlas_file_count": riceatlas_file_count,
    "cultivation_numeric_checks_complete": bool(
        complete
    ),
    "publication_time_verified": False,
    "soil_data_collected": False,
    "riceatlas_calendar_extracted": False,
    "cultivation_dataset": str(
        OUT_DIR / "cultivation_features.csv"
    ),
    "report_path": str(REPORT_DIR)
}

save_json(
    summary,
    REPORT_DIR / "summary.json"
)


print("\n[7/7] FINAL RESULTS")
print("=" * 65)

print("Yield labels:", len(yield_df))
print("Expected area rows:", len(expected_area))
print("Actual area rows:", len(area))
print("Missing area rows:", len(missing_area))
print("Production rows:", len(production))
print("Missing production rows:", len(missing_production))
print("Cultivation features:", len(features))
print("Missing feature rows:", len(missing_features))
print("Invalid source rows:", all_invalid_rows)
print("Yield audit review rows:", audit_review_rows)
print("RiceAtlas status:", riceatlas_status)

print("\nFIRST 10 CULTIVATION SAMPLES:")

print(
    features.head(10).to_string(index=False)
)

print("\nDataset:", OUT_DIR)
print("Reports:", REPORT_DIR)

if complete:
    print("\nSTATUS: NUMERIC CULTIVATION CHECKS PASS")
else:
    print("\nSTATUS: QUALITY REVIEW REQUIRED")

print("=" * 65)

