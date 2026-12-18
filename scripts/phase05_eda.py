import json
import hashlib
from pathlib import Path
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(r"D:\CropYield-TFT")

PHASE04_REPORT = (
    ROOT / "reports" / "phase04a"
    / "20261218_075710_601516"
)

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

REPORT = (
    ROOT / "reports" / "phase05" / RUN_ID
)

FIGURES = REPORT / "figures"

TARGET = "yield_ton_ha"

SEASON_NAMES = {
    "spring": "Spring",
    "mua": "Autumn"
}

COLORS = {
    "spring": "#278554",
    "mua": "#4779cd"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False
})


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_json(path):
    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def save_json(data, path):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_csv(data, name, index=False):
    data.to_csv(
        REPORT / name,
        index=index,
        encoding="utf-8-sig"
    )


def save_plot(fig, name):
    fig.tight_layout()

    fig.savefig(
        FIGURES / name,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"  Created: {name}")


print("=" * 70)
print("PHASE 05 - EXPLORATORY DATA ANALYSIS")
print("SCOPE: TRAINING DATA ONLY")
print("=" * 70)


# ============================================================
# 1. VERIFY PHASE 04A AND DATA INTEGRITY
# ============================================================

print("\n[1/8] Verifying source integrity...")

previous = load_json(
    PHASE04_REPORT / "summary.json"
)

require(
    previous["complete"] is True,
    "Phase 04A has not passed"
)

DATA = Path(
    previous["processed_path"]
)

manifest = load_json(
    PHASE04_REPORT / "output_manifest.json"
)

manifest = {
    row["name"]: row["sha256"]
    for row in manifest
}

files_to_verify = [
    "tabular_train.csv",
    "sequence_train.csv",
    "feature_schema.json"
]

for name in files_to_verify:

    path = DATA / name

    require(
        path.is_file(),
        f"Missing file: {name}"
    )

    require(
        name in manifest,
        f"File not in manifest: {name}"
    )

    require(
        sha256_file(path) == manifest[name],
        f"SHA256 mismatch: {name}"
    )

    print(f"{name}: SHA256 PASS")

schema = load_json(
    DATA / "feature_schema.json"
)

NUMERIC = schema["numeric_features"]

CATEGORICAL = schema[
    "categorical_features"
]

DAILY = schema[
    "daily_dynamic_features"
]

require(
    TARGET not in NUMERIC,
    "Target leakage in feature schema"
)

require(
    TARGET not in CATEGORICAL,
    "Target leakage in categorical features"
)


# ============================================================
# 2. LOAD TRAINING DATA ONLY
# ============================================================

print("\n[2/8] Loading training data only...")

train = pd.read_csv(
    DATA / "tabular_train.csv",
    encoding="utf-8-sig"
)

weather = pd.read_csv(
    DATA / "sequence_train.csv",
    encoding="utf-8-sig"
)

require(
    len(train) == 220,
    "Expected exactly 220 training samples"
)

require(
    len(weather) == 22022,
    "Expected exactly 22022 training weather rows"
)

require(
    set(train["split"]) == {"train"},
    "Non-training labels found"
)

require(
    set(weather["split"]) == {"train"},
    "Non-training weather rows found"
)

require(
    train["year"].min() == 2010
    and train["year"].max() == 2019,
    "Unexpected training period"
)

require(
    weather["year"].min() == 2010
    and weather["year"].max() == 2019,
    "Unexpected weather period"
)

require(
    train["sample_id"].is_unique,
    "Duplicate training sample IDs"
)

require(
    set(train["sample_id"])
    == set(weather["sample_id"]),
    "Weather/sample ID mismatch"
)

require(
    not train.isna().any().any(),
    "Missing training cells"
)

require(
    not weather.isna().any().any(),
    "Missing weather cells"
)

require(
    np.isfinite(
        train[NUMERIC + [TARGET]]
        .to_numpy(dtype=float)
    ).all(),
    "Invalid numeric training values"
)

require(
    np.isfinite(
        weather[DAILY]
        .to_numpy(dtype=float)
    ).all(),
    "Invalid numeric weather values"
)

require(
    TARGET not in weather.columns,
    "Yield target repeated in daily records"
)

require(
    not weather.duplicated(
        ["sample_id", "days_to_cutoff"]
    ).any(),
    "Duplicate weather sequence steps"
)

require(
    (weather["days_to_cutoff"] >= 0).all(),
    "Weather after forecast cutoff detected"
)

REPORT.mkdir(
    parents=True,
    exist_ok=False
)

FIGURES.mkdir(
    parents=True,
    exist_ok=False
)

print("Training samples:", len(train))
print("Weather rows:", len(weather))
print("Numeric features:", len(NUMERIC))
print(
    "Categorical features:",
    len(CATEGORICAL)
)

print("Validation labels loaded: 0")
print("Test labels loaded: 0")


# ============================================================
# 3. DESCRIPTIVE STATISTICS
# ============================================================

print("\n[3/8] Computing descriptive statistics...")

numeric_data = train[
    NUMERIC + [TARGET]
].astype(float)

description = (
    numeric_data.describe().T
)

description["unique_values"] = (
    numeric_data.nunique()
)

description["missing_values"] = (
    numeric_data.isna().sum()
)

save_csv(
    description,
    "descriptive_statistics.csv",
    index=True
)

season_stats = (
    train.groupby("season")[TARGET]
    .agg([
        "count",
        "mean",
        "std",
        "median",
        "min",
        "max"
    ])
    .reset_index()
)

province_stats = (
    train.groupby("province")[TARGET]
    .agg([
        "count",
        "mean",
        "std",
        "median",
        "min",
        "max"
    ])
    .reset_index()
)

year_stats = (
    train.groupby(
        ["year", "season"]
    )[TARGET]
    .agg([
        "count",
        "mean",
        "std",
        "min",
        "max"
    ])
    .reset_index()
)

province_season_stats = (
    train.groupby(
        ["province", "season"]
    )[TARGET]
    .agg([
        "count",
        "mean",
        "std",
        "min",
        "max"
    ])
    .reset_index()
)

save_csv(
    season_stats,
    "yield_by_season.csv"
)

save_csv(
    province_stats,
    "yield_by_province.csv"
)

save_csv(
    year_stats,
    "yield_by_year_season.csv"
)

save_csv(
    province_season_stats,
    "yield_by_province_season.csv"
)

target_stats = train[TARGET].describe()

print("\nTARGET STATISTICS (ton/ha):")

print(
    target_stats.to_string()
)

print("\nYIELD BY SEASON:")

print(
    season_stats.to_string(
        index=False
    )
)


# ============================================================
# 4. CORRELATION ANALYSIS
# ============================================================

print("\n[4/8] Analyzing correlations...")

pearson = numeric_data.corr(
    method="pearson"
)

spearman = numeric_data.corr(
    method="spearman"
)

save_csv(
    pearson,
    "pearson_correlation.csv",
    index=True
)

save_csv(
    spearman,
    "spearman_correlation.csv",
    index=True
)

# Remove province-season group means.
# Static features have no within-group variation.

groups = train.groupby(
    ["province", "season"]
)

within_data = (
    numeric_data
    - groups[
        NUMERIC + [TARGET]
    ].transform("mean")
)

for column in NUMERIC + [TARGET]:

    has_variation = (
        groups[column]
        .nunique()
        .gt(1)
        .any()
    )

    if not has_variation:
        within_data[column] = np.nan

within_corr = within_data.corr(
    method="pearson"
)

target_corr = pd.DataFrame({
    "feature": NUMERIC,

    "pearson": [
        pearson.loc[column, TARGET]
        for column in NUMERIC
    ],

    "spearman": [
        spearman.loc[column, TARGET]
        for column in NUMERIC
    ],

    "within_province_season_pearson": [
        within_corr.loc[column, TARGET]
        for column in NUMERIC
    ]
})

target_corr["abs_pearson"] = (
    target_corr["pearson"].abs()
)

target_corr = target_corr.sort_values(
    "abs_pearson",
    ascending=False
).reset_index(drop=True)

save_csv(
    target_corr,
    "target_correlations.csv"
)

save_csv(
    within_corr,
    "within_group_correlation.csv",
    index=True
)

high_corr_pairs = []

for first, second in combinations(
    NUMERIC,
    2
):

    value = pearson.loc[
        first,
        second
    ]

    if (
        pd.notna(value)
        and abs(value) >= 0.95
    ):
        high_corr_pairs.append({
            "feature_1": first,
            "feature_2": second,
            "pearson_r": float(value),
            "absolute_correlation":
                float(abs(value))
        })

high_corr = pd.DataFrame(
    high_corr_pairs,
    columns=[
        "feature_1",
        "feature_2",
        "pearson_r",
        "absolute_correlation"
    ]
)

high_corr = high_corr.sort_values(
    "absolute_correlation",
    ascending=False
)

save_csv(
    high_corr,
    "high_correlation_pairs.csv"
)

print("\nTOP 10 TARGET CORRELATIONS:")

print(
    target_corr.head(10)
    .round(4)
    .to_string(index=False)
)

print(
    "\nHighly correlated feature pairs:",
    len(high_corr)
)


# ============================================================
# 5. OUTLIER AND CONSTANT FEATURE AUDIT
# ============================================================

print("\n[5/8] Auditing outliers and constants...")

outlier_summary = []
outlier_records = []

for column in NUMERIC + [TARGET]:

    values = train[column]

    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    if iqr > 0:
        flagged = (
            (values < lower)
            | (values > upper)
        )
    else:
        flagged = pd.Series(
            False,
            index=train.index
        )

    count = int(flagged.sum())

    outlier_summary.append({
        "feature": column,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower,
        "upper_bound": upper,
        "flagged_samples": count,
        "flagged_pct":
            100 * count / len(train),
        "iqr_test_applied": iqr > 0
    })

    if count:

        for _, row in train.loc[
            flagged
        ].iterrows():

            outlier_records.append({
                "sample_id":
                    row["sample_id"],
                "province":
                    row["province"],
                "year":
                    row["year"],
                "season":
                    row["season"],
                "feature": column,
                "value":
                    float(row[column]),
                "lower_bound": lower,
                "upper_bound": upper
            })

outlier_df = pd.DataFrame(
    outlier_summary
).sort_values(
    "flagged_samples",
    ascending=False
)

save_csv(
    outlier_df,
    "outlier_summary.csv"
)

save_csv(
    pd.DataFrame(
        outlier_records,
        columns=[
            "sample_id",
            "province",
            "year",
            "season",
            "feature",
            "value",
            "lower_bound",
            "upper_bound"
        ]
    ),
    "outlier_records.csv"
)

constant_features = [
    column for column in NUMERIC
    if train[column].nunique() <= 1
]

save_csv(
    pd.DataFrame({
        "constant_feature":
            constant_features
    }),
    "constant_features.csv"
)

texture_sum = train[
    [
        "soil_clay_pct",
        "soil_sand_pct",
        "soil_silt_pct"
    ]
].sum(axis=1)

print(
    "Constant numeric features:",
    constant_features
)

print("\nIQR FLAG SUMMARY:")

print(
    outlier_df[
        [
            "feature",
            "flagged_samples",
            "flagged_pct"
        ]
    ].head(10).round(2)
    .to_string(index=False)
)

print("Samples removed: 0")


# ============================================================
# 6. TARGET DISTRIBUTION PLOTS
# ============================================================

print("\n[6/8] Creating yield plots...")

# 01 - Yield distribution

fig, ax = plt.subplots(
    figsize=(9, 5)
)

ax.hist(
    train[TARGET],
    bins=15,
    color="#278554",
    edgecolor="white"
)

ax.axvline(
    train[TARGET].mean(),
    color="#b04728",
    linestyle="--",
    linewidth=2,
    label="Training mean"
)

ax.set(
    title="Rice Yield Distribution - Training Set",
    xlabel="Rice yield (ton/ha)",
    ylabel="Number of seasonal samples"
)

ax.legend()
ax.grid(
    axis="y",
    alpha=0.2
)

save_plot(
    fig,
    "01_yield_distribution.png"
)


# 02 - Yield by season

fig, ax = plt.subplots(
    figsize=(8, 5)
)

season_order = [
    "spring",
    "mua"
]

values = [
    train.loc[
        train["season"] == season,
        TARGET
    ].to_numpy()
    for season in season_order
]

boxes = ax.boxplot(
    values,
    patch_artist=True
)

for patch, season in zip(
    boxes["boxes"],
    season_order
):
    patch.set_facecolor(
        COLORS[season]
    )
    patch.set_alpha(0.4)

ax.set_xticks(
    [1, 2],
    ["Spring", "Autumn"]
)

ax.set(
    title="Rice Yield by Season",
    ylabel="Rice yield (ton/ha)"
)

ax.grid(
    axis="y",
    alpha=0.2
)

save_plot(
    fig,
    "02_yield_by_season.png"
)


# 03 - Annual yield trend

fig, ax = plt.subplots(
    figsize=(11, 5)
)

for season in season_order:

    subset = year_stats[
        year_stats["season"] == season
    ].sort_values("year")

    ax.plot(
        subset["year"],
        subset["mean"],
        marker="o",
        linewidth=2,
        color=COLORS[season],
        label=SEASON_NAMES[season]
    )

ax.set_xticks(
    range(2010, 2020)
)

ax.set(
    title="Annual Mean Rice Yield by Season",
    xlabel="Year",
    ylabel="Mean yield (ton/ha)"
)

ax.legend()
ax.grid(alpha=0.2)

save_plot(
    fig,
    "03_yield_trend.png"
)


# 04 - Yield by province

province_order = province_stats.sort_values(
    "mean",
    ascending=False
)["province"].tolist()

fig, ax = plt.subplots(
    figsize=(13, 6)
)

province_values = [
    train.loc[
        train["province"] == province,
        TARGET
    ].to_numpy()
    for province in province_order
]

ax.boxplot(
    province_values,
    patch_artist=True,
    boxprops={
        "facecolor": "#a7d7ba",
        "edgecolor": "#278554"
    },
    medianprops={
        "color": "#17482c"
    }
)

ax.set_xticks(
    range(1, len(province_order) + 1),
    province_order,
    rotation=40,
    ha="right"
)

ax.set(
    title="Rice Yield Distribution by Province",
    ylabel="Rice yield (ton/ha)"
)

ax.grid(
    axis="y",
    alpha=0.2
)

save_plot(
    fig,
    "04_yield_by_province.png"
)


# ============================================================
# 7. CORRELATION AND WEATHER VISUALIZATION
# ============================================================

print("\n[7/8] Creating correlation and weather plots...")

# 05 - Pearson correlation heatmap

fig, ax = plt.subplots(
    figsize=(15, 13)
)

heatmap = ax.imshow(
    pearson.to_numpy(),
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    aspect="equal"
)

labels = pearson.columns.tolist()

ax.set_xticks(
    range(len(labels)),
    labels,
    rotation=90,
    fontsize=8
)

ax.set_yticks(
    range(len(labels)),
    labels,
    fontsize=8
)

fig.colorbar(
    heatmap,
    ax=ax,
    fraction=0.045,
    pad=0.03,
    label="Pearson correlation coefficient"
)

ax.set_title(
    "Training Feature Correlation Matrix"
)

save_plot(
    fig,
    "05_pearson_heatmap.png"
)


# 06 - Target feature correlations

plot_corr = target_corr.sort_values(
    "pearson"
).dropna(
    subset=["pearson"]
)

fig, ax = plt.subplots(
    figsize=(11, 10)
)

bar_colors = [
    "#278554" if value >= 0
    else "#4779cd"
    for value in plot_corr["pearson"]
]

ax.barh(
    plot_corr["feature"],
    plot_corr["pearson"],
    color=bar_colors
)

ax.axvline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xlim(-1, 1)

ax.set(
    title="Feature Correlations with Rice Yield",
    xlabel="Pearson correlation coefficient"
)

ax.grid(
    axis="x",
    alpha=0.2
)

save_plot(
    fig,
    "06_target_correlations.png"
)


# 07 - Daily weather sequences

sequence_lengths = (
    weather.groupby("sample_id")
    .size()
)

common_days = int(
    sequence_lengths.min()
)

weather_common = weather[
    weather["days_to_cutoff"]
    < common_days
].copy()

common_counts = (
    weather_common
    .groupby("sample_id")
    .size()
)

require(
    len(common_counts) == len(train)
    and (common_counts == common_days).all(),
    "Common weather window mismatch"
)

weather_variables = [
    ("T2M",
     "Mean Temperature",
     "Temperature (C)"),

    ("PRECTOTCORR",
     "Daily Precipitation",
     "Precipitation (mm/day)"),

    ("RH2M",
     "Relative Humidity",
     "Humidity (%)"),

    ("GWETROOT",
     "Root-zone Wetness",
     "Wetness (dimensionless)")
]

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 9)
)

for ax, (column, title, unit) in zip(
    axes.flat,
    weather_variables
):

    for season in season_order:

        subset = weather_common[
            weather_common["season"]
            == season
        ]

        quantiles = (
            subset.groupby(
                "days_to_cutoff"
            )[column]
            .quantile([
                0.25,
                0.50,
                0.75
            ])
            .unstack()
            .sort_index()
        )

        x = quantiles.index.to_numpy(
            dtype=float
        )

        median = quantiles[
            0.50
        ].to_numpy(dtype=float)

        lower = quantiles[
            0.25
        ].to_numpy(dtype=float)

        upper = quantiles[
            0.75
        ].to_numpy(dtype=float)

        ax.plot(
            x,
            median,
            color=COLORS[season],
            label=SEASON_NAMES[season]
        )

        ax.fill_between(
            x,
            lower,
            upper,
            color=COLORS[season],
            alpha=0.15
        )

    ax.invert_xaxis()

    ax.set(
        title=title,
        xlabel="Days before forecast cutoff",
        ylabel=unit
    )

    ax.grid(alpha=0.2)
    ax.legend()

fig.suptitle(
    "Training Weather Profiles: Median and IQR",
    fontsize=15
)

save_plot(
    fig,
    "07_weather_sequences.png"
)


# 08 - Pooled vs within-group correlations

comparison = target_corr.dropna(
    subset=[
        "pearson",
        "within_province_season_pearson"
    ]
).sort_values("pearson")

fig, ax = plt.subplots(
    figsize=(11, 8)
)

positions = np.arange(
    len(comparison)
)

ax.barh(
    positions - 0.18,
    comparison["pearson"],
    height=0.34,
    color="#278554",
    label="Pooled Pearson"
)

ax.barh(
    positions + 0.18,
    comparison[
        "within_province_season_pearson"
    ],
    height=0.34,
    color="#4779cd",
    label="Within province-season"
)

ax.set_yticks(
    positions,
    comparison["feature"]
)

ax.set_xlim(-1, 1)

ax.axvline(
    0,
    color="black",
    linewidth=0.8
)

ax.set(
    title="Pooled vs Within-group Correlations",
    xlabel="Correlation coefficient"
)

ax.legend()
ax.grid(
    axis="x",
    alpha=0.2
)

save_plot(
    fig,
    "08_within_group_correlations.png"
)


# ============================================================
# 8. FINAL EDA SUMMARY
# ============================================================

print("\n[8/8] Exporting final EDA report...")

top_correlations = []

for _, row in target_corr.dropna(
    subset=["pearson"]
).head(5).iterrows():

    top_correlations.append({
        "feature": row["feature"],
        "pearson": float(
            row["pearson"]
        )
    })

target_outliers = int(
    outlier_df.loc[
        outlier_df["feature"] == TARGET,
        "flagged_samples"
    ].iloc[0]
)

summary = {
    "phase": "05_EDA",

    "source_phase04_report": str(
        PHASE04_REPORT
    ),

    "analysis_scope": "train_only",

    "training_period":
        "2010-2019",

    "training_samples": len(train),

    "training_weather_rows":
        len(weather),

    "validation_labels_loaded": 0,

    "test_labels_loaded": 0,

    "provinces": int(
        train["province"].nunique()
    ),

    "seasons": int(
        train["season"].nunique()
    ),

    "numeric_features": len(NUMERIC),

    "categorical_features":
        len(CATEGORICAL),

    "target_unit": "ton/ha",

    "target_mean": float(
        train[TARGET].mean()
    ),

    "target_std": float(
        train[TARGET].std()
    ),

    "target_min": float(
        train[TARGET].min()
    ),

    "target_max": float(
        train[TARGET].max()
    ),

    "target_median": float(
        train[TARGET].median()
    ),

    "missing_training_cells": 0,

    "constant_numeric_features":
        constant_features,

    "high_correlation_threshold":
        0.95,

    "high_correlation_pairs":
        len(high_corr),

    "iqr_target_outliers":
        target_outliers,

    "iqr_total_feature_flags": int(
        outlier_df[
            "flagged_samples"
        ].sum()
    ),

    "soil_texture_sum_min": float(
        texture_sum.min()
    ),

    "soil_texture_sum_max": float(
        texture_sum.max()
    ),

    "common_weather_plot_days":
        common_days,

    "samples_removed": 0,

    "features_removed": 0,

    "normalization_applied": False,

    "top_5_pooled_correlations":
        top_correlations,

    "plots_created": len(
        list(FIGURES.glob("*.png"))
    ),

    "limitations": [
        "EDA is descriptive, not causal.",
        "IQR flags are not proof of data errors.",
        "Soil features are constant by province.",
        "Within-group correlation is undefined for static features.",
        "Some provinces share weather reference grids.",
        "Weather profiles are descriptive and not independent daily labels.",
        "Publication vintages remain unverified."
    ],

    "complete": True,

    "report_path": str(REPORT),

    "figures_path": str(FIGURES)
}

save_json(
    summary,
    REPORT / "summary.json"
)

print("\n" + "=" * 70)

print("FINAL EDA SUMMARY")

print("=" * 70)

print(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    )
)

print("\nSTATUS: TRAINING EDA COMPLETE")

print("=" * 70)
