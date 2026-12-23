from pathlib import Path
from datetime import datetime
import hashlib
import json
import re
import unicodedata

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
RUN = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUT = ROOT / "reports" / "phase12d5a" / RUN
DATA = ROOT / "data" / "external" / "mekong_nso" / RUN

OUT.mkdir(parents=True)
DATA.mkdir(parents=True)

REPO = "tmquan/nso-gov-vn"
REVISION = "0fa139f597ac6c0d78419cb30ca70ee18926dd97"

STAGING = (
    ROOT / "data" / "external" / "mekong_standardized"
    / "20261223_081318_209079"
    / "mekong_standardized_staging.csv"
)

SOIL = (
    ROOT / "data" / "external" / "mekong_soil_final"
    / "20261223_085726_263342"
    / "mekong_soil_static_features_candidate.csv"
)

SOIL_HASH = "c43629f7d33c5b457f6223408159b13d8498bb5ed6168857a9cb4f53659428cb"

TABLES = {
    "V06_16": "spring_area",
    "V06_17": "spring_yield",
    "V06_18": "spring_production",
    "V06_22": "mua_area",
    "V06_23": "mua_yield",
    "V06_24": "mua_production"
}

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

def save_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def main():
    print("PHASE 12D5A - NSO LABEL REFERENCE")

    require(STAGING.exists(), "Mekong staging missing")
    require(sha256(SOIL) == SOIL_HASH, "Soil checksum mismatch")

    protected = {
        STAGING: sha256(STAGING),
        SOIL: sha256(SOIL)
    }

    staging = pd.read_csv(STAGING)

    require(len(staging) == 780, "Unexpected staging rows")

    provinces = sorted(staging["province"].unique())
    province_map = {normalize(p): p for p in provinces}

    require(len(province_map) == 13, "Expected 13 provinces")

    print("[1/4] Reading pinned NSO repository...")

    api = HfApi()

    files = api.list_repo_files(
        repo_id=REPO,
        repo_type="dataset",
        revision=REVISION
    )

    inventory = pd.DataFrame({
        "file": files
    })

    inventory.to_csv(
        OUT / "nso_repository_inventory.csv",
        index=False,
        encoding="utf-8-sig"
    )

    related = [
        f for f in files
        if re.search(r"V06[_-]", f, re.I)
    ]

    metadata_files = [
        f for f in files
        if Path(f).suffix.lower() in [
            ".json", ".csv", ".md", ".txt", ".yaml", ".yml"
        ]
    ]

    print("Repository files:", len(files))
    print("V06 related files:", len(related))

    print("[2/4] Downloading reference tables...")

    profiles = []
    manifest = []
    selected_tables = []

    for code, role in TABLES.items():

        matches = [
            f for f in files
            if Path(f).stem.upper() == code
            and f.lower().endswith(".parquet")
        ]

        require(
            len(matches) == 1,
            f"Ambiguous or missing table: {code}"
        )

        local = Path(hf_hub_download(
            repo_id=REPO,
            repo_type="dataset",
            revision=REVISION,
            filename=matches[0]
        ))

        destination = DATA / f"{code}.parquet"
        destination.write_bytes(local.read_bytes())

        df = pd.read_parquet(destination)

        require(
            {"T\u1ec9nh, th\u00e0nh ph\u1ed1", "N\u0103m", "value"}
            .issubset(df.columns),
            f"Unexpected schema: {code}"
        )

        province_col = "T\u1ec9nh, th\u00e0nh ph\u1ed1"
        year_col = "N\u0103m"

        df["province_key"] = df[province_col].map(normalize)
        df["year_numeric"] = pd.to_numeric(
            df[year_col], errors="coerce"
        )

        selected = df[
            df["province_key"].isin(province_map)
            & df["year_numeric"].between(1993, 2024)
        ].copy()

        selected["province"] = selected[
            "province_key"
        ].map(province_map)

        selected["table_code"] = code
        selected["reference_role"] = role

        selected["year"] = selected["year_numeric"].astype(int)

        selected["value_numeric"] = pd.to_numeric(
            selected["value"], errors="coerce"
        )

        selected.to_csv(
            DATA / f"{code}_mekong_reference.csv",
            index=False,
            encoding="utf-8-sig"
        )

        selected_tables.append(selected)

        profile = {
            "table": code,
            "role": role,
            "source_rows": len(df),
            "mekong_rows": len(selected),
            "provinces": selected["province"].nunique(),
            "year_min": int(selected["year"].min()) if len(selected) else None,
            "year_max": int(selected["year"].max()) if len(selected) else None,
            "missing_numeric_values": int(
                selected["value_numeric"].isna().sum()
            ),
            "duplicate_province_year": int(
                selected.duplicated(["province", "year"]).sum()
            ),
            "columns": list(df.columns)
        }

        profiles.append(profile)

        manifest.append({
            "table": code,
            "repository_file": matches[0],
            "local_file": str(destination),
            "sha256": sha256(destination)
        })

        print(
            code,
            role,
            "| rows:", len(selected),
            "| provinces:", profile["provinces"]
        )

    print("[3/4] Comparing winter-spring yield...")

    references = pd.concat(
        selected_tables,
        ignore_index=True
    )

    reference_yield = references[
        references["table_code"] == "V06_17"
    ][["province", "year", "value_numeric"]].copy()

    reference_yield = reference_yield.rename(
        columns={"value_numeric": "nso_yield_original"}
    )

    require(
        not reference_yield.duplicated(
            ["province", "year"]
        ).any(),
        "NSO yield keys are not unique"
    )

    winter = staging[
        staging["season"] == "dong_xuan"
    ].copy()

    comparison = winter.merge(
        reference_yield,
        on=["province", "year"],
        how="left",
        validate="one_to_one"
    )

    # Same conversion used in V1: quintal/ha to tonne/ha.
    comparison["nso_yield_t_ha_candidate"] = (
        comparison["nso_yield_original"] / 10
    )

    comparison["absolute_difference"] = (
        comparison["yield_ratio_candidate"]
        - comparison["nso_yield_t_ha_candidate"]
    ).abs()

    comparison["comparable"] = (
        comparison["yield_ratio_candidate"].notna()
        & comparison["nso_yield_t_ha_candidate"].notna()
    )

    matched = comparison[
        comparison["comparable"]
    ].copy()

    comparison.to_csv(
        OUT / "winter_spring_yield_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    review = comparison[
        comparison["target_review_required"]
    ].copy()

    review.to_csv(
        OUT / "manual_target_review.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("[4/4] Saving audit reports...")

    for path, expected in protected.items():
        require(
            sha256(path) == expected,
            "Protected source changed"
        )

    save_json(OUT / "table_profiles.json", profiles)
    save_json(OUT / "source_manifest.json", manifest)

    summary = {
        "phase": "12D5A_NSO_LABEL_REFERENCE",
        "repository": REPO,
        "revision": REVISION,
        "reference_tables_downloaded": len(manifest),
        "mekong_provinces": len(provinces),
        "kaggle_winter_spring_rows": len(winter),
        "comparable_yield_rows": len(matched),
        "mean_absolute_difference": (
            float(matched["absolute_difference"].mean())
            if len(matched) else None
        ),
        "median_absolute_difference": (
            float(matched["absolute_difference"].median())
            if len(matched) else None
        ),
        "within_0_15_t_ha": int(
            matched["absolute_difference"].le(0.15).sum()
        ),
        "above_0_15_t_ha": int(
            matched["absolute_difference"].gt(0.15).sum()
        ),
        "manual_review_rows": len(review),
        "target_units_verified": False,
        "season_mapping_approved": False,
        "kaggle_targets_modified": False,
        "soil_exception_approved": False,
        "integration_approved": False,
        "training_approved": False,
        "complete": True,
        "data_path": str(DATA),
        "report_path": str(OUT)
    }

    save_json(OUT / "summary.json", summary)

    columns = [
        "province", "year",
        "yield_ratio_candidate",
        "nso_yield_original",
        "nso_yield_t_ha_candidate",
        "absolute_difference"
    ]

    largest = matched.nlargest(
        15, "absolute_difference"
    )[columns]

    report = (
        json.dumps(summary, ensure_ascii=False, indent=2)
        + "\n\nTABLE PROFILES\n"
        + pd.DataFrame(profiles).to_string(index=False)
        + "\n\nV06 REPOSITORY FILES\n"
        + "\n".join(related)
        + "\n\nMETADATA CANDIDATES\n"
        + "\n".join(metadata_files[:80])
        + "\n\nMANUAL TARGET REVIEW\n"
        + review[columns].to_string(index=False)
        + "\n\nLARGEST YIELD DIFFERENCES\n"
        + largest.to_string(index=False)
    )

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        report, encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("STATUS: NSO REFERENCE AUDIT COMPLETE")

try:
    main()
except Exception:
    import traceback
    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        traceback.format_exc(), encoding="utf-8"
    )
    raise
