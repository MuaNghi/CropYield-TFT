from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUT = ROOT / "reports" / "phase12d5d" / RUN
DATA = ROOT / "data" / "external" / "mekong_weather_features" / RUN

OUT.mkdir(parents=True)
DATA.mkdir(parents=True)

HARM = ROOT / "reports" / "phase12d5c" / "20261223_090119_328447"
CAL = ROOT / "reports" / "phase12d2" / "20261223_083935_449180"
WEATHER = ROOT / "reports" / "phase12d3b" / "20261223_084252_459063"

PARAMETERS = [
    "T2M", "T2M_MAX", "T2M_MIN", "RH2M",
    "PRECTOTCORR", "ALLSKY_SFC_SW_DWN",
    "WS2M", "GWETROOT"
]

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def export(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")

def doy_date(year, doy):
    return pd.Timestamp(year=int(year), month=1, day=1) + pd.Timedelta(
        days=int(doy)-1
    )

def main():
    print("PHASE 12D5D - MEKONG WEATHER WINDOWS")

    print("[1/6] Verifying source manifests...")

    protected = {}

    for folder in [HARM, CAL, WEATHER]:
        manifest = read_json(folder / "output_manifest.json")

        for item in manifest:
            path = Path(item["file"])

            require(
                sha256(path) == item["sha256"],
                f"Checksum mismatch: {path.name}"
            )

            protected[path] = item["sha256"]

    def source(filename):
        matches = [p for p in protected if p.name == filename]
        require(len(matches) == 1, f"Missing or ambiguous: {filename}")
        return matches[0]

    panel = pd.read_csv(
        source("mekong_harmonized_candidate.csv")
    )

    calendar = pd.read_csv(
        source("riceatlas_mekong_calendar_long.csv")
    )

    weather = pd.read_csv(
        source("mekong_province_weather_daily.csv"),
        parse_dates=["date"]
    )

    require(len(panel) == 780, "Invalid panel size")
    require(len(calendar) == 39, "Invalid calendar size")
    require(len(weather) == 147199, "Invalid weather size")
    require(panel["sample_id"].is_unique, "Duplicate sample IDs")

    require(
        not weather.duplicated(["province", "date"]).any(),
        "Duplicate province dates"
    )

    require(
        np.isfinite(weather[PARAMETERS]).all().all(),
        "Invalid daily weather"
    )

    # Resolve calendar fields from the actual CSV schema.

    aliases = {
        "plant_start": [
            "plant_start_doy", "plant_start_raw",
            "PLANT_ST", "PLANT_ST_raw", "plant_st_raw"
        ],
        "plant_peak": [
            "plant_peak_doy", "plant_peak_raw",
            "PLANT_PK", "PLANT_PK_raw", "plant_pk_raw"
        ],
        "harvest_start": [
            "harvest_start_doy", "harvest_start_raw",
            "HARV_ST", "HARV_ST_raw", "harv_st_raw"
        ],
        "harvest_peak": [
            "harvest_peak_doy", "harvest_peak_raw",
            "HARV_PK", "HARV_PK_raw", "harv_pk_raw"
        ]
    }

    def resolve(names):
        lookup = {str(c).lower(): c for c in calendar.columns}

        for name in names:
            if name.lower() in lookup:
                return lookup[name.lower()]

        raise RuntimeError(
            "Calendar field not found: "
            + str(names)
            + " | Actual columns: "
            + str(list(calendar.columns))
        )

    fields = {
        name: resolve(names)
        for name, names in aliases.items()
    }

    require(
        not calendar.duplicated(
            ["province", "riceatlas_slot"]
        ).any(),
        "Duplicate calendar keys"
    )

    cal = calendar.set_index(["province", "riceatlas_slot"])

    weather_groups = {
        province: group.set_index("date").sort_index()
        for province, group in weather.groupby("province")
    }

    print("[2/6] Constructing reference windows...")

    windows = []
    sequences = []
    aggregates = []

    for row in panel.itertuples(index=False):

        province = row.province
        year = int(row.year)
        season = row.season

        if season == "dong_xuan":
            first_slot = 1
            last_slot = 1
            plant_year = year - 1

        elif season == "he_thu-thu_dong":
            first_slot = 2
            last_slot = 3
            plant_year = year

        else:
            raise RuntimeError(f"Unknown season: {season}")

        first = cal.loc[(province, first_slot)]
        last = cal.loc[(province, last_slot)]

        start = doy_date(
            plant_year, first[fields["plant_start"]]
        )

        harvest_peak = doy_date(
            year, last[fields["harvest_peak"]]
        )

        harvest_start = doy_date(
            year, last[fields["harvest_start"]]
        )

        plant_peak = doy_date(
            plant_year, first[fields["plant_peak"]]
        )

        final_plant_peak = doy_date(
            plant_year, last[fields["plant_peak"]]
        )

        cutoff = harvest_peak - pd.Timedelta(days=30)

        require(
            cutoff >= max(plant_peak, final_plant_peak),
            "Cutoff before planting peak"
        )

        require(
            cutoff < harvest_start,
            "Cutoff not before final harvest start"
        )

        dates = pd.date_range(start, cutoff, freq="D")

        require(len(dates) > 0, "Empty window")

        daily = weather_groups[province].reindex(dates)

        require(
            daily[PARAMETERS].notna().all().all(),
            f"Missing weather: {row.sample_id}"
        )

        key = {
            "sample_id": row.sample_id,
            "province": province,
            "year": year,
            "season": season
        }

        windows.append({
            **key,
            "first_calendar_slot": first_slot,
            "last_calendar_slot": last_slot,
            "plant_start_reference_date": start,
            "harvest_peak_reference_date": harvest_peak,
            "forecast_cutoff_date": cutoff,
            "forecast_horizon_days": 30,
            "expected_weather_days": len(dates),
            "actual_weather_days": len(daily),
            "combined_season": first_slot != last_slot,
            "calendar_is_annual_observed": False
        })

        seq = daily[PARAMETERS].copy()
        seq["date"] = seq.index

        for name, value in key.items():
            seq[name] = value

        seq["forecast_cutoff_date"] = cutoff
        seq["day_index"] = np.arange(1, len(seq)+1)
        seq["days_to_forecast"] = (cutoff - seq.index).days

        sequences.append(seq.reset_index(drop=True))

        aggregates.append({
            **key,
            "weather_days": len(daily),
            "temp_mean": daily["T2M"].mean(),
            "temp_std": daily["T2M"].std(ddof=1),
            "temp_max": daily["T2M_MAX"].max(),
            "temp_min": daily["T2M_MIN"].min(),
            "humidity_mean": daily["RH2M"].mean(),
            "humidity_std": daily["RH2M"].std(ddof=1),
            "rainfall_total": daily["PRECTOTCORR"].sum(),
            "rainfall_mean": daily["PRECTOTCORR"].mean(),
            "rain_days": int(daily["PRECTOTCORR"].ge(1).sum()),
            "solar_mean": daily["ALLSKY_SFC_SW_DWN"].mean(),
            "solar_total": daily["ALLSKY_SFC_SW_DWN"].sum(),
            "wind_mean": daily["WS2M"].mean(),
            "wind_max": daily["WS2M"].max(),
            "soil_moisture_mean": daily["GWETROOT"].mean(),
            "soil_moisture_min": daily["GWETROOT"].min()
        })

    print("[3/6] Checking weather sequences...")

    window_df = pd.DataFrame(windows)
    sequence_df = pd.concat(sequences, ignore_index=True)
    feature_df = pd.DataFrame(aggregates)

    require(len(window_df) == 780, "Window count mismatch")
    require(len(feature_df) == 780, "Feature count mismatch")

    require(
        not sequence_df.duplicated(["sample_id", "date"]).any(),
        "Duplicate weather dates within a sample"
    )

    future_rows = int(
        (
            sequence_df["date"]
            > sequence_df["forecast_cutoff_date"]
        ).sum()
    )

    require(future_rows == 0, "Future weather leakage")

    require(
        len(sequence_df) == window_df["expected_weather_days"].sum(),
        "Weather coverage mismatch"
    )

    feature_columns = [
        c for c in feature_df.columns
        if c not in ["sample_id", "province", "year", "season"]
    ]

    require(len(feature_columns) == 16, "Feature count mismatch")

    require(
        np.isfinite(feature_df[feature_columns]).all().all(),
        "Non-finite aggregated weather"
    )

    print("[4/6] Auditing extreme rainfall...")

    extreme = sequence_df[
        sequence_df["PRECTOTCORR"] >= 300
    ].copy()

    export(extreme, OUT / "extreme_rainfall_review.csv")

    coverage = window_df.groupby("season").agg(
        samples=("sample_id", "size"),
        minimum_days=("actual_weather_days", "min"),
        maximum_days=("actual_weather_days", "max"),
        total_days=("actual_weather_days", "sum")
    ).reset_index()

    print("[5/6] Saving weather features...")

    export(window_df, DATA / "mekong_season_windows.csv")
    export(sequence_df, DATA / "mekong_weather_sequences_daily.csv")
    export(feature_df, DATA / "mekong_weather_features.csv")
    export(coverage, OUT / "weather_window_coverage.csv")

    # Compare candidate feature names with V1 source.
    # No V1 test samples are loaded.

    v1_script = ROOT / "scripts" / "phase04a_integrate_datasets.py"
    v1_text = v1_script.read_text(encoding="utf-8-sig")

    naming_audit = pd.DataFrame({
        "candidate_feature": feature_columns,
        "name_present_in_v1_source": [
            name in v1_text for name in feature_columns
        ]
    })

    export(naming_audit, OUT / "v1_feature_naming_audit.csv")

    print("[6/6] Final verification...")

    for path, expected in protected.items():
        require(
            sha256(path) == expected,
            f"Protected file changed: {path.name}"
        )

    summary = {
        "phase": "12D5D_WEATHER_WINDOWS",
        "source_weather_rows": len(weather),
        "season_windows": len(window_df),
        "aggregated_feature_rows": len(feature_df),
        "weather_features": len(feature_columns),
        "daily_sequence_rows": len(sequence_df),
        "future_weather_rows": future_rows,
        "missing_weather_cells": 0,
        "duplicate_sample_dates": 0,
        "extreme_rainfall_sequence_rows": len(extreme),
        "maximum_daily_rainfall": float(
            sequence_df["PRECTOTCORR"].max()
        ),
        "extreme_rainfall_removed": False,
        "weather_imputation": False,
        "forecast_horizon_days": 30,
        "combined_season_cutoff": "slot3_peak_harvest_minus_30_days",
        "combined_season_protocol_approved": False,
        "historical_weather_vintage_verified": False,
        "v1_feature_names_matched": int(
            naming_audit["name_present_in_v1_source"].sum()
        ),
        "area_unit_metadata_verified": False,
        "soil_exception_approved": False,
        "protected_files_verified": len(protected),
        "v1_test_data_loaded": False,
        "v1_model_modified": False,
        "training_approved": False,
        "complete": True,
        "data_path": str(DATA),
        "report_path": str(OUT)
    }

    save_json(OUT / "summary.json", summary)

    report = (
        json.dumps(summary, ensure_ascii=False, indent=2)
        + "\n\nWINDOW COVERAGE\n"
        + coverage.to_string(index=False)
        + "\n\nFEATURE NAMING AUDIT\n"
        + naming_audit.to_string(index=False)
        + "\n\nWINDOW EXAMPLES\n"
        + window_df.groupby("season").head(2).to_string(index=False)
        + "\n\nEXTREME RAINFALL EXAMPLES\n"
        + extreme[[
            "province", "date", "PRECTOTCORR"
        ]].drop_duplicates().nlargest(
            5, "PRECTOTCORR"
        ).to_string(index=False)
    )

    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        report, encoding="utf-8"
    )

    files = [
        p for folder in [OUT, DATA]
        for p in folder.iterdir()
        if p.is_file()
    ]

    save_json(OUT / "output_manifest.json", [
        {
            "file": str(p),
            "bytes": p.stat().st_size,
            "sha256": sha256(p)
        }
        for p in files
    ])

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("STATUS: WEATHER FEATURES READY")

try:
    main()
except Exception:
    (OUT / "REPORT_TO_CHATGPT.txt").write_text(
        traceback.format_exc(), encoding="utf-8"
    )
    raise
finally:
    report = OUT / "REPORT_TO_CHATGPT.txt"
    if report.exists():
        shutil.copyfile(
            report, ROOT / "reports" / "REPORT_TO_CHATGPT.txt"
        )
