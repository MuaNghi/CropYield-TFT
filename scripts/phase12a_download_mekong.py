from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil

import pandas as pd
import kagglehub


ROOT = Path(__file__).resolve().parents[1]

DATASET_ID = (
    "locduke2910/"
    "vietnamese-mekong-delta-rice-yield-dataset"
)

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

DATA_DIR = (
    ROOT / "data" / "external" /
    "mekong_delta_kaggle" / RUN_ID
)

REPORT_DIR = (
    ROOT / "reports" / "phase12a" / RUN_ID
)

DATA_DIR.mkdir(parents=True, exist_ok=False)
REPORT_DIR.mkdir(parents=True, exist_ok=False)


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_csv(path):
    errors = []

    for encoding in [
        "utf-8-sig",
        "utf-8",
        "cp1258",
        "latin1"
    ]:
        try:
            frame = pd.read_csv(
                path,
                encoding=encoding,
                sep=None,
                engine="python"
            )
            return frame, encoding

        except Exception as exc:
            errors.append(str(exc))

    raise RuntimeError(
        f"Cannot read {path.name}: {errors}"
    )


print("=" * 70)
print("PHASE 12A - MEKONG DELTA DATASET ACQUISITION")
print("EXISTING DATASETS AND MODELS REMAIN UNCHANGED")
print("=" * 70)

print("\n[1/5] Downloading Kaggle dataset...")

download_path = Path(
    kagglehub.dataset_download(DATASET_ID)
)

print(f"Downloaded to: {download_path}")

if not download_path.is_dir():
    raise RuntimeError("Invalid download directory.")


print("\n[2/5] Preserving original files...")

shutil.copytree(
    download_path,
    DATA_DIR,
    dirs_exist_ok=True
)

all_files = sorted(
    p for p in DATA_DIR.rglob("*")
    if p.is_file()
)

if not all_files:
    raise RuntimeError("Downloaded dataset is empty.")

manifest = []

for path in all_files:
    entry = {
        "file": str(path.relative_to(DATA_DIR)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path)
    }

    manifest.append(entry)

    print(
        f"{entry['file']} | "
        f"{entry['size_bytes']:,} bytes"
    )


print("\n[3/5] Inspecting CSV datasets...")

csv_files = [
    path for path in all_files
    if path.suffix.lower() == ".csv"
]

if not csv_files:
    raise RuntimeError("No CSV files found.")

dataset_reports = []
column_reports = []

for index, path in enumerate(csv_files, start=1):

    print("\n" + "=" * 70)
    print(f"FILE: {path.name}")
    print("=" * 70)

    df, encoding = read_csv(path)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Encoding: {encoding}")

    print("\nCOLUMN NAMES:")

    for column in df.columns:
        print(f"  - {column}")

    print("\nDATA TYPES:")
    print(df.dtypes.to_string())

    print("\nFIRST FIVE ROWS:")
    print(df.head().to_string(index=False))

    print("\nMISSING VALUES:")
    print(df.isna().sum().to_string())

    duplicate_rows = int(df.duplicated().sum())

    print(f"\nDuplicate rows: {duplicate_rows}")

    for column in df.columns:

        series = df[column]

        column_reports.append({
            "dataset": path.name,
            "column": str(column),
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique()),
            "examples": " | ".join(
                series.dropna()
                .astype(str)
                .unique()[:5]
            )
        })

    numeric = df.select_dtypes(include="number")

    if not numeric.empty:
        numeric.describe().T.to_csv(
            REPORT_DIR /
            f"{index:02d}_numeric_statistics.csv",
            encoding="utf-8-sig"
        )

    df.head(20).to_csv(
        REPORT_DIR / f"{index:02d}_preview.csv",
        index=False,
        encoding="utf-8-sig"
    )

    dataset_reports.append({
        "file": path.name,
        "relative_path": str(
            path.relative_to(DATA_DIR)
        ),
        "rows": int(len(df)),
        "columns_count": int(len(df.columns)),
        "columns": df.columns.astype(str).tolist(),
        "missing_cells": int(
            df.isna().sum().sum()
        ),
        "duplicate_rows": duplicate_rows,
        "encoding": encoding
    })


print("\n[4/5] Exporting dataset inventory...")

pd.DataFrame(column_reports).to_csv(
    REPORT_DIR / "column_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

with (REPORT_DIR / "file_manifest.json").open(
    "w", encoding="utf-8"
) as file:
    json.dump(
        manifest, file,
        ensure_ascii=False, indent=2
    )

with (REPORT_DIR / "dataset_profiles.json").open(
    "w", encoding="utf-8"
) as file:
    json.dump(
        dataset_reports, file,
        ensure_ascii=False, indent=2
    )


print("\n[5/5] Generating final summary...")

summary = {
    "phase": "12A_MEKONG_DATASET_ACQUISITION",
    "dataset_id": DATASET_ID,
    "dataset_url": (
        "https://www.kaggle.com/datasets/"
        + DATASET_ID
    ),
    "download_cache_path": str(download_path),
    "data_path": str(DATA_DIR),
    "report_path": str(REPORT_DIR),
    "files_downloaded": len(all_files),
    "csv_files": len(csv_files),
    "datasets": dataset_reports,
    "existing_dataset_modified": False,
    "existing_models_modified": False,
    "model_retraining": False,
    "integration_approved": False,
    "complete": True
}

with (REPORT_DIR / "summary.json").open(
    "w", encoding="utf-8"
) as file:
    json.dump(
        summary, file,
        ensure_ascii=False, indent=2
    )

print("\n" + "=" * 70)
print("FINAL DATASET SUMMARY")
print("=" * 70)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\nSTATUS: DATASET ACQUISITION COMPLETE")
print("NEXT: PHASE 12B - DATASET VALIDATION")
print("=" * 70)
