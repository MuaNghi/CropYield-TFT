from pathlib import Path
from datetime import datetime
import math
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

VAL = ROOT / "reports/phase14c/20261223_091917_308139/validation_predictions.csv"
TEST = ROOT / "reports/phase16b/20261223_120249_668832/test_predictions.csv"

OUT = ROOT / "reports/phase18" / datetime.now().strftime("%Y%m%d_%H%M%S")
OUT.mkdir(parents=True, exist_ok=False)

REPORT = ROOT / "reports/REPORT_TO_CHATGPT.txt"

def main():
    val = pd.read_csv(VAL)
    raw = pd.read_csv(TEST)

    print("Available models:")
    print(raw["model"].unique())

    # Select TFT Full only.
    names = raw["model"].astype(str).str.lower()
    names = names.str.replace(r"[^a-z0-9]", "", regex=True)
    test = raw.loc[names.eq("tftfull")].copy()

    if test.empty:
        raise ValueError("TFT Full model name not found.")

    # Select the common 142-sample evaluation set.
    if len(test) != 142 or test["sample_id"].duplicated().any():
        candidates = []
        for name, group in test.groupby("evaluation_set"):
            if len(group) == 142 and group["sample_id"].is_unique:
                candidates.append(group.copy())

        if len(candidates) != 1:
            raise ValueError(
                "Cannot identify unique 142-sample test set. "
                + str(test.groupby("evaluation_set").size().to_dict())
            )
        test = candidates[0]

    cols = ["actual", "p10", "p50", "p90"]

    for df, expected, years in [
        (val, 94, {2020, 2021}),
        (test, 142, {2022, 2023, 2024})
    ]:
        assert len(df) == expected, "Unexpected sample count"
        assert df["sample_id"].is_unique, "Duplicate samples"
        assert set(df["year"]).issubset(years), "Unexpected years"
        assert np.isfinite(df[cols].to_numpy(dtype=float)).all()
        assert (df["p10"] <= df["p50"]).all()
        assert (df["p50"] <= df["p90"]).all()

    assert not set(val.sample_id) & set(test.sample_id)

    def metrics(df, lower, upper):
        y = df["actual"].to_numpy()
        p = df["p50"].to_numpy()
        lo = df[lower].to_numpy()
        hi = df[upper].to_numpy()

        covered = (lo <= y) & (y <= hi)
        err = y - p

        return {
            "n": len(df),
            "covered": int(covered.sum()),
            "coverage_pct": 100 * covered.mean(),
            "mean_width": np.mean(hi - lo),
            "MAE": np.mean(np.abs(err)),
            "RMSE": np.sqrt(np.mean(err ** 2)),
            "R2": 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)
        }

    before = metrics(test, "p10", "p90")

    # Verify original experiment.
    assert before["covered"] == 86, before
    assert abs(before["MAE"] - 0.294161) < 0.0001
    assert abs(before["mean_width"] - 0.620259) < 0.0001

    # CQR calibration: validation only.
    alpha = 0.20
    scores = np.maximum(
        val["p10"] - val["actual"],
        val["actual"] - val["p90"]
    )

    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    q = float(np.sort(scores.to_numpy())[k - 1])

    # Conservative non-shrinking correction.
    q_used = max(0.0, q)

    for df in [val, test]:
        df["cqr_lower"] = df["p10"] - q_used
        df["cqr_upper"] = df["p90"] + q_used
        df["cqr_p50"] = df["p50"]

    after = metrics(test, "cqr_lower", "cqr_upper")

    rows = []
    for split, df in [("Validation", val), ("Test", test)]:
        for method, lo, hi in [
            ("Original", "p10", "p90"),
            ("CQR", "cqr_lower", "cqr_upper")
        ]:
            rows.append({
                "split": split,
                "method": method,
                **metrics(df, lo, hi)
            })

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "cqr_metrics.csv", index=False)

    test.to_csv(OUT / "cqr_test_predictions.csv", index=False)
    val.to_csv(OUT / "cqr_validation_predictions.csv", index=False)

    region_rows = []
    for region, df in test.groupby("region"):
        for method, lo, hi in [
            ("Original", "p10", "p90"),
            ("CQR", "cqr_lower", "cqr_upper")
        ]:
            region_rows.append({
                "region": region,
                "method": method,
                **metrics(df, lo, hi)
            })

    regions = pd.DataFrame(region_rows)
    regions.to_csv(OUT / "cqr_region_metrics.csv", index=False)

    # Chart 1: Coverage.
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        ["TFT Full", "TFT Full + CQR"],
        [before["coverage_pct"], after["coverage_pct"]],
        color=["#4472C4", "#269568"],
        width=0.5
    )
    ax.axhline(80, color="#D97706", linestyle="--", label="Target: 80%")
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Coverage (%)")
    ax.set_title("Prediction interval coverage - Test V2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "cqr_coverage.png", dpi=200)
    plt.close(fig)

    # Chart 2: Interval width.
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        ["TFT Full", "TFT Full + CQR"],
        [before["mean_width"], after["mean_width"]],
        color=["#4472C4", "#269568"],
        width=0.5
    )
    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.set_ylim(0, max(before["mean_width"], after["mean_width"]) * 1.2)
    ax.set_ylabel("Mean interval width (ton/ha)")
    ax.set_title("Prediction interval width - Test V2")
    fig.tight_layout()
    fig.savefig(OUT / "cqr_interval_width.png", dpi=200)
    plt.close(fig)

    # Chart 3: Prediction intervals.
    ordered = test.sort_values("actual").reset_index(drop=True)
    x = np.arange(len(ordered))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(
        x, ordered["cqr_lower"].to_numpy(),
        ordered["cqr_upper"].to_numpy(),
        color="#269568", alpha=0.18, label="CQR interval"
    )
    ax.fill_between(
        x, ordered["p10"].to_numpy(),
        ordered["p90"].to_numpy(),
        color="#4472C4", alpha=0.25, label="Original interval"
    )
    ax.plot(x, ordered["p50"], color="#4472C4", label="P50")
    ax.scatter(x, ordered["actual"], s=10, color="black", label="Actual")
    ax.set_xlabel("Test samples sorted by actual yield")
    ax.set_ylabel("Yield (ton/ha)")
    ax.set_title("Original and calibrated prediction intervals")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "cqr_prediction_intervals.png", dpi=200)
    plt.close(fig)

    report = "\n".join([
        "PHASE 18 - CQR COMPLETED",
        "STATUS: SUCCESS",
        f"OUTPUT: {OUT}",
        f"VALIDATION: {len(val)}",
        f"TEST: {len(test)}",
        f"ALPHA: {alpha}",
        f"ORDER STATISTIC: {k}",
        f"Q_RAW: {q:.8f}",
        f"Q_USED: {q_used:.8f}",
        "",
        "OVERALL METRICS",
        summary.to_string(index=False),
        "",
        "REGIONAL METRICS",
        regions.to_string(index=False),
        "",
        f"COVERAGE CHANGE: {after['coverage_pct'] - before['coverage_pct']:.4f} percentage points",
        f"WIDTH CHANGE: {after['mean_width'] - before['mean_width']:.4f} ton/ha",
        f"TARGET REACHED ON TEST: {after['coverage_pct'] >= 80}",
        "P50 UNCHANGED: True",
        "TEST NOT USED TO FIT Q: True",
        "EXPLORATORY POST-TEST CALIBRATION: True",
        "NO GUARANTEED FUTURE COVERAGE"
    ])

    REPORT.write_text(report, encoding="utf-8")
    (OUT / "summary.txt").write_text(report, encoding="utf-8")
    print(report)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        REPORT.write_text(
            "PHASE 18 FAILED\n" + traceback.format_exc(),
            encoding="utf-8"
        )
        raise
