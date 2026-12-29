from pathlib import Path
from datetime import datetime
import shutil
import json
import traceback

ROOT = Path.cwd()
APP = ROOT / "app"
REPORT = ROOT / "reports/REPORT_TO_CHATGPT.txt"
Q = 0.08104840

BACKUP = ROOT / "backups" / (
    "phase19_install_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError("Expected exactly one anchor: " + old[:100])
    return text.replace(old, new, 1)

def main():
    paths = {
        "server": APP / "server_v2.py",
        "html": APP / "templates/index_v2.html",
        "js": APP / "static/app_v2.js",
        "css": APP / "static/style_v2.css"
    }

    original = {
        key: path.read_text(encoding="utf-8-sig")
        for key, path in paths.items()
    }

    if "PHASE19_CQR" in original["server"]:
        raise RuntimeError("Phase 19 already installed.")

    shutil.copytree(APP, BACKUP / "app")

    print("Backup created:", BACKUP)

    # ==========================================
    # 1. BACKEND
    # ==========================================

    server = original["server"]

    backend_code = '''
# PHASE19_CQR
CQR_Q = 0.08104840

CQR_RESEARCH = {
    "method": "CQR",
    "alpha": 0.2,
    "q": CQR_Q,
    "validation_samples": 94,
    "test_samples": 142,
    "original_covered": 86,
    "calibrated_covered": 107,
    "original_coverage": 86 / 142,
    "calibrated_coverage": 107 / 142,
    "original_mean_width": 0.620259,
    "calibrated_mean_width": 0.782356,
    "validation_original_coverage": 67 / 94,
    "validation_calibrated_coverage": 76 / 94,
    "regional_coverage": {
        "red_river_delta": {
            "original": 44 / 66,
            "calibrated": 54 / 66
        },
        "mekong_delta": {
            "original": 42 / 76,
            "calibrated": 53 / 76
        }
    },
    "p50_unchanged": True,
    "test_used_for_calibration": False,
    "exploratory_post_test": True,
    "future_coverage_guaranteed": False
}

def attach_cqr(result):
    lower = float(result["p10"]) - CQR_Q
    upper = float(result["p90"]) + CQR_Q

    comparison = result.get("historical_comparison")
    observed = comparison.get("actual_yield") if comparison else None

    result["cqr"] = {
        "method": "CQR",
        "alpha": 0.2,
        "q": CQR_Q,
        "lower": lower,
        "p50": float(result["p50"]),
        "upper": upper,
        "width": upper - lower,
        "inside_interval": (
            lower <= observed <= upper
            if observed is not None else None
        ),
        "original_coverage_test": 86 / 142,
        "coverage_test": 107 / 142,
        "calibration_source": "Validation 2020-2021",
        "exploratory_post_test": True,
        "future_coverage_guaranteed": False
    }
    return result

'''

    server = replace_once(
        server,
        "class Handler(v1.CropYieldHandler):",
        backend_code + "class Handler(v1.CropYieldHandler):"
    )

    server = replace_once(
        server,
        "else: r['historical_comparison']=None\n            self.send_json(r)",
        "else: r['historical_comparison']=None\n"
        "            attach_cqr(r)\n"
        "            self.send_json(r)"
    )

    server = replace_once(
        server,
        "elif u.path=='/api/v2/research': result=research",
        "elif u.path=='/api/v2/research': "
        "result=dict(research,cqr=CQR_RESEARCH)"
    )

    compile(server, str(paths["server"]), "exec")

    # ==========================================
    # 2. HTML
    # ==========================================

    html = original["html"]

    html = replace_once(
        html,
        '<span>P10 · Cận dưới</span>',
        '<span id="cqrLowerLabel">P10 · Cận dưới</span>'
    )

    html = replace_once(
        html,
        '<span>P90 · Cận trên</span>',
        '<span id="cqrUpperLabel">P90 · Cận trên</span>'
    )

    html = replace_once(
        html,
        '<h2>Khoảng dự báo phân vị</h2>',
        '''
        <div class="cqr-heading">
            <h2 id="cqrIntervalTitle">Khoảng dự báo phân vị</h2>
            <label class="cqr-switch-label">
                <input type="checkbox" id="cqrToggle">
                <span class="cqr-slider"></span>
                <span>Bật hiệu chỉnh CQR</span>
            </label>
        </div>

        <div class="cqr-info">
            <strong>Conformalized Quantile Regression</strong>
            <p>
                Hiệu chỉnh trên 94 mẫu Validation.
                Không huấn luyện lại mô hình, không thay đổi P50.
            </p>
            <p>Hệ số hiệu chỉnh: 0,08104840 tấn/ha mỗi cận.</p>
        </div>
        '''
    )

    html = replace_once(
        html,
        '<span><i class="dot green"></i> Khoảng P10–P90</span>',
        '<span><i class="dot green"></i> '
        '<span id="cqrLegend">Khoảng P10–P90</span></span>'
    )

    html = replace_once(
        html,
        '<p class="muted">\n'
        '                    Khoảng phân vị danh nghĩa 80%;',
        '<p class="muted" id="cqrCoverageNote">\n'
        '                    Khoảng phân vị danh nghĩa 80%;'
    )

    html = replace_once(
        html,
        '<div id="researchMetrics" class="metric-grid"></div>',
        '''
        <div id="researchMetrics" class="metric-grid"></div>

        <section class="panel" id="cqrResearchPanel">
            <h2>Hiệu chỉnh khoảng dự báo bằng CQR</h2>
            <p class="muted">
                Thực nghiệm bổ sung trên 142 mẫu Test V2.
                Hệ số hiệu chỉnh được tính từ Validation.
            </p>

            <div class="cqr-comparison">
                <article class="metric">
                    <span>Coverage trước CQR</span>
                    <strong id="cqrBeforeCoverage">—</strong>
                    <small>86/142 mẫu</small>
                </article>

                <article class="metric primary">
                    <span>Coverage sau CQR</span>
                    <strong id="cqrAfterCoverage">—</strong>
                    <small>107/142 mẫu</small>
                </article>

                <article class="metric">
                    <span>Mức cải thiện</span>
                    <strong id="cqrGain">—</strong>
                    <small>điểm phần trăm</small>
                </article>
            </div>

            <div id="cqrResearchBars" class="bars"></div>

            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th>Chỉ số</th>
                            <th>Trước CQR</th>
                            <th>Sau CQR</th>
                        </tr>
                    </thead>
                    <tbody id="cqrResearchTable"></tbody>
                </table>
            </div>

            <div class="notice">
                CQR không thay đổi dự báo P50, MAE, RMSE và R².
                Khoảng dự báo rộng hơn. Coverage toàn bộ Test
                vẫn chưa đạt mức danh nghĩa 80%.
                Đây là thực nghiệm thăm dò sau kiểm thử,
                không bảo đảm độ phủ trên dữ liệu tương lai.
            </div>
        </section>
        '''
    )

    # ==========================================
    # 3. JAVASCRIPT
    # ==========================================

    js = original["js"]

    frontend_code = '''
// PHASE19_CQR

function updateCQRView() {
    const data = latestPrediction;
    if (!data || !data.cqr) return;

    const enabled = $("cqrToggle").checked;
    const c = data.cqr;

    const lower = enabled ? c.lower : data.p10;
    const upper = enabled ? c.upper : data.p90;

    $("p10").textContent = fmt(lower,4);
    $("p90").textContent = fmt(upper,4);

    $("cqrLowerLabel").textContent =
        enabled ? "CQR · Cận dưới" : "P10 · Cận dưới";

    $("cqrUpperLabel").textContent =
        enabled ? "CQR · Cận trên" : "P90 · Cận trên";

    $("cqrIntervalTitle").textContent =
        enabled ? "Khoảng dự báo sau hiệu chỉnh CQR"
                : "Khoảng dự báo phân vị";

    $("cqrLegend").textContent =
        enabled ? "Khoảng CQR" : "Khoảng P10–P90";

    // Temporary display object: raw API values remain unchanged.
    const view = {
        ...data,
        p10: lower,
        p90: upper,
        inverted_interval: lower > upper,
        quantile_crossing:
            !(lower <= data.p50 && data.p50 <= upper),
        historical_comparison: data.historical_comparison
            ? {
                ...data.historical_comparison,
                inside_p10_p90: enabled
                    ? c.inside_interval
                    : data.historical_comparison.inside_p10_p90
            }
            : null
    };

    renderInterval(view);

    if (enabled) {
        const msg = $("intervalMessage");

        if (view.quantile_crossing) {
            msg.textContent =
                "Khoảng hiệu chỉnh không hợp lệ; cần kiểm tra.";
            msg.className = "result-message warning";
        } else if (c.inside_interval === true) {
            msg.textContent =
                "Năng suất thực tế nằm trong khoảng CQR.";
            msg.className = "result-message";
        } else if (c.inside_interval === false) {
            msg.textContent =
                "Năng suất thực tế nằm ngoài khoảng CQR.";
            msg.className = "result-message warning";
        } else {
            msg.textContent = "Chưa có năng suất thực tế.";
            msg.className = "result-message";
        }
    }

    const coverage = enabled
        ? c.coverage_test : c.original_coverage_test;

    $("cqrCoverageNote").textContent =
        "Coverage trên 142 mẫu Test V2: " +
        fmt(coverage * 100,2) +
        "%. Mức danh nghĩa: 80%. " +
        "Không bảo đảm độ phủ trên dữ liệu tương lai.";

    $("intervalBand").classList.toggle("cqr-active", enabled);
}

function renderCQRResearch(data) {
    const c = data.cqr;
    if (!c) return;

    const before = c.original_coverage * 100;
    const after = c.calibrated_coverage * 100;

    $("cqrBeforeCoverage").textContent = fmt(before,2) + "%";
    $("cqrAfterCoverage").textContent = fmt(after,2) + "%";
    $("cqrGain").textContent = "+" + fmt(after-before,2);

    const bars = $("cqrResearchBars");
    bars.replaceChildren();

    bar(bars,"Coverage gốc",before,100,"",2,"%");
    bar(bars,"Coverage CQR",after,100,"active",2,"%");
    bar(bars,"Mức danh nghĩa",80,100,"ablation",2,"%");

    const table = $("cqrResearchTable");
    table.replaceChildren();

    const m = data.models.find(r =>
        r.model === "TFT_Full" &&
        r.evaluation_set === "matched" &&
        Number(r.samples) === 142
    );

    if (!m) throw new Error("TFT Full research row missing");

    const rows = [
        ["MAE",fmt(m.MAE,4),fmt(m.MAE,4)],
        ["RMSE",fmt(m.RMSE,4),fmt(m.RMSE,4)],
        ["R²",fmt(m.R2,4),fmt(m.R2,4)],
        ["Coverage",fmt(before,2)+"%",fmt(after,2)+"%"],
        ["Số mẫu bao phủ","86/142","107/142"],
        ["Độ rộng (tấn/ha)",
            fmt(c.original_mean_width,4),
            fmt(c.calibrated_mean_width,4)],
        ["Đồng bằng sông Hồng",
            fmt(c.regional_coverage.red_river_delta.original*100,2)+"%",
            fmt(c.regional_coverage.red_river_delta.calibrated*100,2)+"%"],
        ["Đồng bằng sông Cửu Long",
            fmt(c.regional_coverage.mekong_delta.original*100,2)+"%",
            fmt(c.regional_coverage.mekong_delta.calibrated*100,2)+"%"]
    ];

    rows.forEach(row => tableRow(table,row));
}

$("cqrToggle").addEventListener("change", updateCQRView);

'''

    js = replace_once(
        js,
        "function renderPrediction(data, history) {",
        frontend_code + "\nfunction renderPrediction(data, history) {"
    )

    js = replace_once(
        js,
        "    requestAnimationFrame(drawHistory);\n}\n\nfunction drawHistory()",
        "    updateCQRView();\n"
        "    requestAnimationFrame(drawHistory);\n"
        "}\n\nfunction drawHistory()"
    )

    js = replace_once(
        js,
        "renderResearch(research);}",
        "renderResearch(research);renderCQRResearch(research);}"
    )

    js = replace_once(
        js,
        '[JSON.stringify(latestPrediction,null,2)]',
        '''[JSON.stringify({
            ...latestPrediction,
            display_interval_method: $("cqrToggle").checked
                ? "CQR" : "original_quantiles"
        },null,2)]'''
    )

    # ==========================================
    # 4. CSS
    # ==========================================

    css = original["css"] + '''

/* PHASE19_CQR */

.cqr-heading {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 14px;
}

.cqr-switch-label {
    display: flex;
    align-items: center;
    gap: 10px;
    cursor: pointer;
    color: var(--dark);
    font-size: 14px;
}

.cqr-switch-label input {
    position: absolute;
    opacity: 0;
    width: 1px;
    height: 1px;
}

.cqr-slider {
    position: relative;
    width: 46px;
    height: 26px;
    border-radius: 20px;
    background: #aab7ae;
    transition: background .2s;
}

.cqr-slider::after {
    content: "";
    position: absolute;
    width: 20px;
    height: 20px;
    top: 3px;
    left: 3px;
    background: white;
    border-radius: 50%;
    transition: transform .2s;
}

.cqr-switch-label input:checked + .cqr-slider {
    background: var(--green);
}

.cqr-switch-label input:checked + .cqr-slider::after {
    transform: translateX(20px);
}

.cqr-switch-label input:focus-visible + .cqr-slider {
    outline: 3px solid #98c8a8;
    outline-offset: 3px;
}

.cqr-info {
    margin-top: 14px;
    padding: 14px 16px;
    background: #edf5ee;
    border: 1px solid var(--border);
    border-radius: 9px;
    color: var(--dark);
    font-size: 13px;
}

.cqr-info p {
    margin: 5px 0;
}

.cqr-comparison {
    display: grid;
    grid-template-columns: repeat(3,minmax(0,1fr));
    gap: 14px;
    margin: 18px 0;
}

#cqrResearchBars {
    margin-bottom: 24px;
}

.interval-band.cqr-active {
    background: #269568;
}

@media(max-width:620px) {
    .cqr-comparison {
        grid-template-columns: 1fr;
    }
}
'''

    updated = {
        "server": server,
        "html": html,
        "js": js,
        "css": css
    }

    # Write only after all anchors and Python syntax pass.
    try:
        for key, path in paths.items():
            path.write_text(updated[key], encoding="utf-8")
            print("Updated:", path.relative_to(ROOT))
    except Exception:
        for key, path in paths.items():
            source = BACKUP / "app" / path.relative_to(APP)
            shutil.copy2(source, path)
        raise

    result = "\n".join([
        "PHASE 19 - CQR WEB INTEGRATION",
        "STATUS: INSTALL SUCCESS",
        f"BACKUP: {BACKUP}",
        "BACKEND: UPDATED",
        "FRONTEND HTML: UPDATED",
        "FRONTEND JS: UPDATED",
        "FRONTEND CSS: UPDATED",
        "Q: 0.08104840",
        "ORIGINAL COVERAGE: 60.563380%",
        "CQR COVERAGE: 75.352113%",
        "P50 UNCHANGED: True",
        "V1 UNCHANGED: True",
        "MODEL CHECKPOINTS UNCHANGED: True",
        "CQR DEFAULT: OFF",
        "PYTHON SYNTAX: PASSED",
        "LIVE API TEST: PENDING",
        "BROWSER TEST: PENDING",
        "GITHUB PUSH: NOT PERFORMED"
    ])

    REPORT.write_text(result, encoding="utf-8")

    print()
    print(result)
    print()
    print("PHASE 19 INSTALLED")
    print("Restart server and open /v2.")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        REPORT.write_text(
            "PHASE 19 FAILED\n" + traceback.format_exc(),
            encoding="utf-8"
        )
        raise
