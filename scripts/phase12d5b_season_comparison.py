from pathlib import Path
from datetime import datetime
import hashlib
import json
import re
import unicodedata

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
RUN = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUT = ROOT / "reports" / "phase12d5b" / RUN
DATA = ROOT / "data" / "external" / "mekong_nso_seasons" / RUN

OUT.mkdir(parents=True)
DATA.mkdir(parents=True)

REPO = "tmquan/nso-gov-vn"
REV = "0fa139f597ac6c0d78419cb30ca70ee18926dd97"

PREV = ROOT / "reports" / "phase12d5a" / "20261223_085851_988496"

NSO = ROOT / "data" / "external" / "mekong_nso" / "20261223_085851_988496"

STAGING = (
    ROOT / "data" / "external" / "mekong_standardized"
    / "20261223_081318_209079"
    / "mekong_standardized_staging.csv"
)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def normalize(value):
    text = unicodedata.normalize("NFD", str(value))
    text = "".join(
        c for c in text
        if unicodedata.category(c) != "Mn"
    )
    text = text.lower().replace("\u0111", "d")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()

def download(filename):
    return Path(hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        revision=REV,
        filename=filename
    ))

def save_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def export(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")

def main():
    print("PHASE 12D5B - SEASON AND UNIT COMPARISON")

    previous = json.loads(
        (PREV / "summary.json").read_text(encoding="utf-8-sig")
    )

    require(previous["complete"], "Previous phase incomplete")

    protected = {STAGING: sha256(STAGING)}

    manifest = json.loads(
        (PREV / "source_manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )

    for item in manifest:
        path = Path(item["local_file"])
        require(
            sha256(path) == item["sha256"],
            "NSO source checksum mismatch"
        )
        protected[path] = item["sha256"]

    staging = pd.read_csv(STAGING)

    require(len(staging) == 780, "Unexpected staging rows")

    province_map = {
        normalize(p): p
        for p in staging["province"].unique()
    }

    print("[1/4] Downloading NSO table metadata...")

    inventory_path = download(
        "assets/16_full_table_inventory.csv"
    )

    inventory = pd.read_csv(inventory_path)

    inventory_text = inventory.astype(str).agg(
        " | ".join, axis=1
    )

    selected = inventory[
        inventory_text.str.contains(
            r"V06[_-](1[3-9]|2[0-4])\b",
            case=False,
            regex=True
        )
    ].copy()

    export(inventory, DATA / "nso_table_inventory.csv")
    export(selected, OUT / "rice_table_metadata.csv")

    print("[2/4] Reading nine NSO reference tables...")

    tables = {}
    sources = []

    for i in range(16, 25):
        code = f"V06_{i:02d}"
        path = NSO / f"{code}.parquet"

        if not path.exists():
            local = download(f"tables/{code}.parquet")
            path = DATA / f"{code}.parquet"
            path.write_bytes(local.read_bytes())

        df = pd.read_parquet(path)

        province_col = "T\u1ec9nh, th\u00e0nh ph\u1ed1"
        year_col = "N\u0103m"

        require(
            {province_col, year_col, "value"}.issubset(df.columns),
            f"Invalid table schema: {code}"
        )

        df["province"] = df[province_col].map(
            normalize
        ).map(province_map)

        df["year"] = pd.to_numeric(
            df[year_col], errors="coerce"
        )

        df[code] = pd.to_numeric(
            df["value"], errors="coerce"
        )

        df = df[
            df["province"].notna()
            & df["year"].between(1995, 2024)
        ][["province", "year", code]].copy()

        require(
            not df.duplicated(["province", "year"]).any(),
            f"Duplicate reference keys: {code}"
        )

        df["year"] = df["year"].astype(int)

        tables[code] = df

        sources.append({
            "table": code,
            "file": str(path),
            "sha256": sha256(path),
            "rows": len(df)
        })

        print(code, "| Mekong rows:", len(df))

    print("[3/4] Comparing candidate season mappings...")

    comparisons = []
    metrics = []

    candidates = [
        ("dong_xuan", "V06_16", "V06_17", "V06_18"),
        ("he_thu-thu_dong", "V06_19", "V06_20", "V06_21"),
        ("he_thu-thu_dong", "V06_22", "V06_23", "V06_24")
    ]

    for season, area, yld, prod in candidates:

        df = staging[
            staging["season"] == season
        ].copy()

        for code in [area, yld, prod]:
            df = df.merge(
                tables[code],
                on=["province", "year"],
                how="left",
                validate="one_to_one"
            )

        df["reference_group"] = f"{area}/{yld}/{prod}"

        df["reference_area"] = df[area]
        df["reference_production"] = df[prod]
        df["reference_yield_t_ha"] = df[yld] / 10

        df["reference_ratio"] = (
            df[prod] / df[area].where(df[area] > 0)
        )

        for name, original, reference in [
            ("area", "area_original", "reference_area"),
            ("production", "production_original", "reference_production"),
            ("yield", "yield_ratio_candidate", "reference_yield_t_ha")
        ]:
            df[f"{name}_difference"] = (
                df[original] - df[reference]
            ).abs()

        matched = df[
            np.isfinite(df["yield_ratio_candidate"])
            & np.isfinite(df["reference_yield_t_ha"])
        ].copy()

        difference = matched["yield_difference"]

        metrics.append({
            "kaggle_season": season,
            "reference_group": f"{area}/{yld}/{prod}",
            "kaggle_rows": len(df),
            "comparable_yield_rows": len(matched),
            "mean_absolute_yield_difference": (
                float(difference.mean()) if len(matched) else None
            ),
            "median_absolute_yield_difference": (
                float(difference.median()) if len(matched) else None
            ),
            "maximum_yield_difference": (
                float(difference.max()) if len(matched) else None
            ),
            "within_0_15_t_ha": int(difference.le(0.15).sum()),
            "above_0_15_t_ha": int(difference.gt(0.15).sum()),
            "area_comparable_rows": int(
                df["area_difference"].notna().sum()
            ),
            "area_equal_rows": int(
                np.isclose(
                    df["area_original"],
                    df["reference_area"],
                    rtol=0,
                    atol=1e-6
                ).sum()
            ),
            "production_comparable_rows": int(
                df["production_difference"].notna().sum()
            ),
            "production_equal_rows": int(
                np.isclose(
                    df["production_original"],
                    df["reference_production"],
                    rtol=0,
                    atol=1e-6
                ).sum()
            )
        })

        comparisons.append(df)

    result = pd.concat(comparisons, ignore_index=True)
    metric_df = pd.DataFrame(metrics)

    export(result, OUT / "season_reference_comparison.csv")
    export(metric_df, OUT / "season_mapping_metrics.csv")

    print("[4/4] Final verification...")

    for path, expected in protected.items():
        require(
            sha256(path) == expected,
            "Protected source changed"
        )

    for item in sources:
        require(
            sha256(Path(item["file"])) == item["sha256"],
            "Reference source changed"
        )

    save_json(OUT / "source_manifest.json", sources)

    summary = {
        "phase": "12D5B_SEASON_UNIT_COMPARISON",
        "reference_tables": len(tables),
        "metadata_rows_found": len(selected),
        "candidate_mappings_tested": len(candidates),
        "comparison_rows": len(result),
        "original_kaggle_rows": len(staging),
        "kaggle_targets_modified": False,
        "extreme_targets_removed": False,
        "target_units_verified": False,
        "season_mapping_approved": False,
        "forecast_cutoff_verified": False,
        "soil_exception_approved": False,
        "integration_approved": False,
        "training_approved": False,
        "complete": True,
        "report_path": str(OUT),
        "data_path": str(DATA)
    }

    save_json(OUT / "summary.json", summary)

    review = result[
        result["target_review_required"]
    ]

    cols = [
        "province", "year", "season",
        "reference_group",
        "yield_ratio_candidate",
        "reference_yield_t_ha",
        "yield_difference"
    ]

    report = (
        json.dumps(summary, ensure_ascii=False, indent=2)
        + "\n\nNSO RICE TABLE METADATA\n"
        + selected.to_string(index=False)
        + "\n\nSEASON COMPARISON METRICS\n"
        + metric_df.to_string(index=False)
        + "\n\nEXTREME TARGET REVIEW\n"
        + review[cols].to_string(index=False)
    )

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        report, encoding="utf-8"
    )

    print(metric_df.to_string(index=False))
    print("STATUS: SEASON COMPARISON COMPLETE")

try:
    main()
except Exception:
    import traceback
    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        traceback.format_exc(),
        encoding="utf-8"
    )
    raise
