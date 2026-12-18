import re
import json
import shutil
import hashlib
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


ROOT = Path(__file__).resolve().parents[1]

REPO_ID = "tmquan/nso-gov-vn"

START_YEAR = 2010
END_YEAR = 2024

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

TABLES = {
    "spring": "V06.17",
    "mua": "V06.23",
}

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

REPORT_DIR = ROOT / "reports" / "phase01" / RUN_ID
INTERIM_DIR = ROOT / "data" / "interim" / RUN_ID

REPORT_DIR.mkdir(parents=True, exist_ok=True)
INTERIM_DIR.mkdir(parents=True, exist_ok=True)


def normalize(value):
    value = str(value).strip().lower()
    value = value.replace("đ", "d")
    value = unicodedata.normalize("NFD", value)

    value = "".join(
        char for char in value
        if unicodedata.category(char) != "Mn"
    )

    value = re.sub(r"[^a-z0-9]+", " ", value)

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
        if normalize(candidate) in columns:
            return columns[normalize(candidate)]

    raise ValueError(
        f"Cannot find column {candidates}. "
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


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


print("=" * 65)
print("PHASE 01 - COLLECT HISTORICAL RICE YIELD")
print("=" * 65)

print("\n[1/5] Connecting to Hugging Face...")

api = HfApi()

info = api.dataset_info(
    REPO_ID,
    token=False
)

revision = info.sha

if not revision:
    raise RuntimeError("Cannot identify dataset revision.")

repo_files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset",
    revision=revision,
    token=False
)

RAW_DIR = ROOT / "data" / "raw" / "nso" / revision
RAW_DIR.mkdir(parents=True, exist_ok=True)

print("Repository:", REPO_ID)
print("Revision:", revision)

all_frames = []
source_manifest = []


def find_table_file(table_id):
    native = f"tables/{table_id.replace('.', '_')}.parquet"

    if native in repo_files:
        return native

    candidates = [
        name for name in repo_files
        if name.endswith(f"__{table_id}.px.parquet")
    ]

    if len(candidates) == 1:
        return candidates[0]

    raise FileNotFoundError(
        f"Cannot uniquely locate {table_id}: "
        f"{candidates}"
    )


print("\n[2/5] Downloading yield datasets...")

for season, table_id in TABLES.items():

    filename = find_table_file(table_id)

    downloaded_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type="dataset",
        revision=revision,
        token=False
    )

    local_path = RAW_DIR / f"{table_id}.parquet"

    if not local_path.exists():
        shutil.copy2(downloaded_path, local_path)

    df = pd.read_parquet(local_path)

    print(f"\nTable: {table_id}")
    print("Season:", season)
    print("Original rows:", len(df))
    print("Columns:", list(df.columns))

    df.head(100).to_csv(
        REPORT_DIR / f"{table_id}_preview.csv",
        index=False,
        encoding="utf-8-sig"
    )

    province_col = find_column(
        df,
        [
            "Tỉnh, thành phố",
            "Tỉnh/thành phố",
            "Province",
            "Địa phương",
            "Phân theo địa phương"
        ]
    )

    year_col = find_column(
        df,
        ["Năm", "Year"]
    )

    value_col = find_column(
        df,
        ["value", "giá trị"]
    )

    result = pd.DataFrame({
        "province_source": df[province_col],
        "year_source": df[year_col],
        "value_source": df[value_col],
    })

    result["province"] = result["province_source"].map(
        lambda value: PROVINCE_MAP.get(
            province_key(value)
        )
    )

    result["year"] = result["year_source"].map(
        parse_year
    )

    result["season"] = season
    result["source_table"] = table_id

    result["yield_quintal_ha"] = pd.to_numeric(
        result["value_source"]
        .astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False),
        errors="coerce"
    )

    result["yield_ton_ha"] = (
        result["yield_quintal_ha"] / 10
    )

    result[
        ["province_source", "province"]
    ].drop_duplicates().to_csv(
        REPORT_DIR / f"{table_id}_province_mapping.csv",
        index=False,
        encoding="utf-8-sig"
    )

    mask = (
        result["province"].notna()
        & result["year"].between(
            START_YEAR,
            END_YEAR
        )
    )

    result = result.loc[mask].copy()

    result["year"] = result["year"].astype(int)

    all_frames.append(result)

    source_manifest.append({
        "table": table_id,
        "season": season,
        "repository": REPO_ID,
        "revision": revision,
        "filename": filename,
        "local_path": str(local_path),
        "sha256": sha256_file(local_path),
        "source_rows": len(df),
        "filtered_rows": len(result),
        "original_unit_assumed": "quintal/ha",
        "converted_unit": "ton/ha"
    })


print("\n[3/5] Cleaning and validating data...")

combined = pd.concat(
    all_frames,
    ignore_index=True
)

keys = ["province", "year", "season"]

combined.to_csv(
    REPORT_DIR / "filtered_rows.csv",
    index=False,
    encoding="utf-8-sig"
)

duplicates = combined[
    combined.duplicated(keys, keep=False)
].copy()

duplicates.to_csv(
    REPORT_DIR / "duplicate_keys.csv",
    index=False,
    encoding="utf-8-sig"
)

valid_mask = (
    combined["yield_ton_ha"].notna()
    & np.isfinite(combined["yield_ton_ha"])
    & (combined["yield_ton_ha"] > 0)
)

invalid = combined.loc[~valid_mask].copy()

invalid.to_csv(
    REPORT_DIR / "invalid_labels.csv",
    index=False,
    encoding="utf-8-sig"
)

valid = combined.loc[valid_mask].copy()

save_json(
    source_manifest,
    REPORT_DIR / "source_manifest.json"
)

if not duplicates.empty:
    raise RuntimeError(
        "Duplicate province-year-season keys found. "
        f"Check {REPORT_DIR / 'duplicate_keys.csv'}"
    )

valid = valid.sort_values(keys).reset_index(drop=True)

expected = pd.MultiIndex.from_product(
    [
        PROVINCES,
        range(START_YEAR, END_YEAR + 1),
        list(TABLES.keys())
    ],
    names=keys
).to_frame(index=False)

coverage = expected.merge(
    valid[keys],
    on=keys,
    how="left",
    indicator=True,
    validate="one_to_one"
)

missing = coverage[
    coverage["_merge"] == "left_only"
].drop(columns="_merge")

coverage.to_csv(
    REPORT_DIR / "coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

missing.to_csv(
    REPORT_DIR / "missing_labels.csv",
    index=False,
    encoding="utf-8-sig"
)

if valid.empty:
    raise RuntimeError(
        "No valid rice yield labels found."
    )

print("\n[4/5] Exporting cleaned dataset...")

output = INTERIM_DIR / "rice_yield.csv"

valid.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

province_summary = valid.groupby(
    "province"
).agg(
    samples=("yield_ton_ha", "count"),
    mean_yield=("yield_ton_ha", "mean"),
    min_yield=("yield_ton_ha", "min"),
    max_yield=("yield_ton_ha", "max")
).reset_index()

province_summary.to_csv(
    REPORT_DIR / "province_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

year_summary = valid.groupby(
    ["year", "season"]
).agg(
    samples=("yield_ton_ha", "count"),
    mean_yield=("yield_ton_ha", "mean")
).reset_index()

year_summary.to_csv(
    REPORT_DIR / "year_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "repository": REPO_ID,
    "revision": revision,
    "start_year": START_YEAR,
    "end_year": END_YEAR,
    "provinces": len(PROVINCES),
    "seasons": list(TABLES.keys()),
    "expected_samples": len(expected),
    "filtered_rows": len(combined),
    "valid_samples": len(valid),
    "missing_samples": len(missing),
    "invalid_rows": len(invalid),
    "duplicate_rows": len(duplicates),
    "complete": (
        len(missing) == 0
        and len(invalid) == 0
        and len(duplicates) == 0
    ),
    "dataset_path": str(output),
    "report_path": str(REPORT_DIR)
}

save_json(
    summary,
    REPORT_DIR / "summary.json"
)

print("\n[5/5] FINAL RESULTS")

print("=" * 65)
print("Expected samples:", len(expected))
print("Valid samples:", len(valid))
print("Missing samples:", len(missing))
print("Invalid rows:", len(invalid))
print("Duplicate rows:", len(duplicates))

print("\nFIRST 10 SAMPLES:")

print(
    valid[
        [
            "province",
            "year",
            "season",
            "yield_ton_ha"
        ]
    ].head(10).to_string(index=False)
)

print("\nYIELD STATISTICS (TON/HA):")

print(valid["yield_ton_ha"].describe())

print("\nDataset:", output)
print("Report:", REPORT_DIR)

if summary["complete"]:
    print("\nSTATUS: COVERAGE COMPLETE")
else:
    print("\nSTATUS: PARTIAL COVERAGE - REVIEW REQUIRED")

print("=" * 65)

