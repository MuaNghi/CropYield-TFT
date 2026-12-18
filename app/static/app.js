"use strict";

const $ = id => document.getElementById(id);

let latestPrediction = null;
let historyRecords = [];
let currentYear = 2024;

const fmt = (value, digits=2) =>
    value === null || value === undefined || !Number.isFinite(Number(value))
    ? "—"
    : Number(value).toLocaleString("vi-VN", {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits
    });

const seasonLabel = value =>
    value === "spring" ? "Vụ xuân" : "Vụ mùa";

const modelLabel = name => ({
    TFT_Full:"TFT Full",
    TFT_Regularized:"TFT Regularized",
    TFT_No_Weather:"TFT bỏ thời tiết",
    TFT_No_Soil:"TFT bỏ dữ liệu đất",
    TFT_No_Cultivation:"TFT bỏ điều kiện canh tác",
    Ridge_current_matched:"Ridge Current Matched",
    LSTM_ensemble:"LSTM Ensemble",
    GRU_ensemble:"GRU Ensemble"
}[name] || name.replaceAll("_"," "));

const featureLabels = {
    weather_days:["Số ngày quan sát","ngày"],
    temp_mean:["Nhiệt độ trung bình","°C"],
    temp_std:["Độ lệch chuẩn nhiệt độ","°C"],
    temp_max:["Nhiệt độ cao nhất","°C"],
    temp_min:["Nhiệt độ thấp nhất","°C"],
    humidity_mean:["Độ ẩm trung bình","%"],
    humidity_std:["Độ lệch chuẩn độ ẩm","%"],
    rainfall_total:["Tổng lượng mưa","mm"],
    rainfall_mean:["Lượng mưa trung bình","mm/ngày"],
    rain_days:["Số ngày mưa","ngày"],
    solar_mean:["Bức xạ trung bình","MJ/m²/ngày"],
    solar_total:["Bức xạ tích lũy","MJ/m²"],
    wind_mean:["Tốc độ gió trung bình","m/s"],
    wind_max:["Tốc độ gió lớn nhất","m/s"],
    root_wetness_mean:["Độ ẩm vùng rễ trung bình",""],
    root_wetness_min:["Độ ẩm vùng rễ thấp nhất",""],
    soil_ph:["Độ pH",""],
    soil_soc_g_kg:["Carbon hữu cơ","g/kg"],
    soil_nitrogen_g_kg:["Nitơ tổng số","g/kg"],
    soil_clay_pct:["Tỷ lệ sét","%"],
    soil_sand_pct:["Tỷ lệ cát","%"],
    soil_silt_pct:["Tỷ lệ limon","%"],
    area_lag2_ha:["Diện tích cùng vụ hai năm trước","ha"]
};

async function api(path, options={}) {
    const response = await fetch(path, options);
    const data = await response.json();

    if (!response.ok) {
        throw new Error(data.error || `HTTP ${response.status}`);
    }

    return data;
}

function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
}

function fillSelect(id, values, selected) {
    const select = $(id);
    select.replaceChildren();
    for (const item of values) {
        const value = typeof item === "object" ? item.value : item;
        const label = typeof item === "object" ? item.label : item;
        select.add(new Option(label, value));
    }
    if ([...select.options].some(x=>x.value===String(selected))) {
        select.value = selected;
    }
}

function tableRow(parent, values, highlight=false) {
    const tr = element("tr");
    if (highlight) tr.classList.add("highlight");

    for (const value of values) {
        tr.append(element("td", value));
    }

    parent.append(tr);
}

function renderData(id, values) {
    const container = $(id);
    container.replaceChildren();

    for (const [key, value] of Object.entries(values)) {
        const [label, unit] = featureLabels[key] || [key, ""];
        const row = element("div", undefined, "data-row");
        row.append(
            element("span", label),
            element("strong", `${fmt(value)} ${unit}`.trim())
        );
        container.append(row);
    }
}

function renderInterval(data) {
    const observed = data.historical_comparison.actual_yield;

    const values = [
        data.p10,
        data.p50,
        data.p90,
        observed
    ];

    const padding = Math.max(
        (Math.max(...values)-Math.min(...values))*.15,
        .03
    );

    const min = Math.min(...values)-padding;
    const max = Math.max(...values)+padding;
    const position = value => 100*(value-min)/(max-min);

    $("medianMarker").style.left = `${position(data.p50)}%`;
    $("actualMarker").style.left = `${position(observed)}%`;

    $("intervalBand").hidden = data.inverted_interval;

    if (!data.inverted_interval) {
        $("intervalBand").style.left = `${position(data.p10)}%`;
        $("intervalBand").style.width =
            `${position(data.p90)-position(data.p10)}%`;
    }

    const message = $("intervalMessage");

    if (data.quantile_crossing) {
        message.textContent =
            "Phát hiện giao nhau giữa các phân vị. " +
            "Giữ nguyên đầu ra gốc; cần thận trọng khi diễn giải.";
        message.className = "result-message warning";

    } else if (data.historical_comparison.inside_p10_p90) {
        message.textContent =
            "Năng suất thực tế nằm trong khoảng P10–P90.";
        message.className = "result-message";

    } else {
        message.textContent =
            "Năng suất thực tế nằm ngoài khoảng P10–P90. " +
            "Đây là sai lệch dự báo cần lưu ý.";
        message.className = "result-message warning";
    }
}

function renderPrediction(data, history) {
    latestPrediction = data;
    historyRecords = history.records;
    currentYear = data.year;

    $("resultSection").hidden = false;

    $("resultTitle").textContent =
        `${data.province} · ${seasonLabel(data.season)} ${data.year}`;

    $("resultSubtitle").textContent =
        `TFT Ensemble · ${data.sample_id} · ` +
        `${data.split === "test" ? "Tập Test" : "Tập Validation"}`;

    $("p10").textContent = fmt(data.p10,4);
    $("p50").textContent = fmt(data.p50,4);
    $("p90").textContent = fmt(data.p90,4);

    $("actual").textContent =
        fmt(data.historical_comparison.actual_yield);

    $("errorValue").textContent =
        `Sai số ${fmt(data.historical_comparison.absolute_error,4)} tấn/ha`;

    renderInterval(data);

    renderData("weatherData", data.weather_features);

    renderData("soilData", {
        ...data.soil_features,
        area_lag2_ha: data.area_lag2_ha
    });

    $("historyYears").textContent =
        `Lịch sử ${data.history_years.join(", ")}`;

    $("seedTable").replaceChildren();

    data.seed_predictions.forEach(row =>
        tableRow($("seedTable"), [
            `Seed ${row.seed}`,
            fmt(row.p10,4),
            fmt(row.p50,4),
            fmt(row.p90,4)
        ])
    );

    tableRow($("seedTable"), [
        "TFT Ensemble",
        fmt(data.p10,4),
        fmt(data.p50,4),
        fmt(data.p90,4)
    ], true);

    $("historyTable").replaceChildren();

    historyRecords.forEach(row =>
        tableRow($("historyTable"), [
            row.year,
            fmt(row.yield_ton_ha),
            fmt(row.p10,4),
            fmt(row.p50,4),
            fmt(row.p90,4)
        ], row.year === data.year)
    );

    requestAnimationFrame(drawHistory);
}

function drawHistory() {
    if (!historyRecords.length) return;

    const canvas = $("historyChart");
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width < 10 || height < 10) return;

    const dpr = window.devicePixelRatio || 1;

    canvas.width = width*dpr;
    canvas.height = height*dpr;

    const ctx = canvas.getContext("2d");
    ctx.scale(dpr,dpr);

    const padding = {
        left:48, right:22, top:20, bottom:35
    };

    const plotWidth = width-padding.left-padding.right;
    const plotHeight = height-padding.top-padding.bottom;

    const records = historyRecords.slice()
        .sort((a,b)=>a.year-b.year);

    const allValues = records.flatMap(row =>
        [row.yield_ton_ha,row.p10,row.p50,row.p90]
        .filter(value=>value!==null && Number.isFinite(value))
    );

    const min = Math.floor(Math.min(...allValues)*2)/2-.1;
    const max = Math.ceil(Math.max(...allValues)*2)/2+.1;

    const firstYear = records[0].year;
    const lastYear = records.at(-1).year;

    const x = year => padding.left +
        (year-firstYear)/(lastYear-firstYear)*plotWidth;

    const y = value => padding.top +
        (max-value)/(max-min)*plotHeight;

    ctx.font = "11px Segoe UI, Arial";
    ctx.fillStyle = "#63766d";
    ctx.strokeStyle = "#e0e9e2";
    ctx.lineWidth = 1;

    ctx.textAlign = "right";

    for(let i=0;i<=5;i++) {
        const value = min+(max-min)*i/5;
        const py = y(value);

        ctx.beginPath();
        ctx.moveTo(padding.left,py);
        ctx.lineTo(width-padding.right,py);
        ctx.stroke();
        ctx.fillText(value.toFixed(1),padding.left-8,py+4);
    }

    ctx.textAlign = "center";

    records.forEach((row,index) => {
        if(index % (width<500?3:2)===0 || index===records.length-1) {
            ctx.fillText(
                row.year,
                x(row.year),
                height-12
            );
        }
    });

    const archived = records.filter(
        row => Number.isFinite(row.p10)
            && Number.isFinite(row.p90)
            && row.p10<=row.p90
    );

    if(archived.length>1) {
        ctx.beginPath();

        archived.forEach((row,i)=>{
            if(i===0)ctx.moveTo(x(row.year),y(row.p90));
            else ctx.lineTo(x(row.year),y(row.p90));
        });

        [...archived].reverse().forEach(row=>
            ctx.lineTo(x(row.year),y(row.p10))
        );

        ctx.closePath();
        ctx.fillStyle="#d5ebda";
        ctx.fill();
    }

    function line(key,color,dashed=false) {
        ctx.beginPath();
        ctx.strokeStyle=color;
        ctx.lineWidth=2.5;
        ctx.setLineDash(dashed?[5,4]:[]);
        let started=false;

        for (const row of records) {
            if(!Number.isFinite(row[key])) {
                started=false;
                continue;
            }

            if(!started) {
                ctx.moveTo(x(row.year),y(row[key]));
                started=true;
            } else {
                ctx.lineTo(x(row.year),y(row[key]));
            }
        }

        ctx.stroke();
        ctx.setLineDash([]);

        for(const row of records) {
            if(!Number.isFinite(row[key])) continue;
            ctx.beginPath();
            ctx.arc(x(row.year),y(row[key]),3,0,Math.PI*2);
            ctx.fillStyle=color;
            ctx.fill();
        }
    }

    line("yield_ton_ha","#154c36");
    line("p50","#53a46d",true);

    ctx.strokeStyle="#a99476";
    ctx.setLineDash([3,3]);
    ctx.lineWidth=1;
    ctx.beginPath();
    ctx.moveTo(x(currentYear),padding.top);
    ctx.lineTo(x(currentYear),height-padding.bottom);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle="#63766d";
    ctx.textAlign="left";
    ctx.fillText("tấn/ha",7,12);
}

function bar(container, label, value, max, className="", digits=4, suffix="") {
    const row = element("div");
    const labels = element("div",undefined,"bar-label");

    labels.append(
        element("span",label),
        element("strong",fmt(value,digits)+suffix)
    );

    const track = element("div",undefined,"bar-track");
    const fill = element("div",undefined,`bar-fill ${className}`);

    fill.style.width =
        `${Math.max(0,Math.min(100,Number(value)/max*100))}%`;

    track.append(fill);
    row.append(labels,track);
    container.append(row);
}

function renderResearch(data) {
    const metrics = data.summary.primary_tft_test_metrics;

    $("researchMetrics").replaceChildren();

    [
        ["MAE",metrics.mae,4,"tấn/ha"],
        ["RMSE",metrics.rmse,4,"tấn/ha"],
        ["R²",metrics.r2,4,"Hệ số xác định"],
        ["MAPE",metrics.mape_pct,2,"%"]
    ].forEach(([label,value,digits,unit])=>{

        const card = element(
            "article",
            undefined,
            label==="MAE"?"metric primary":"metric"
        );

        card.append(
            element("span",label),
            element("strong",fmt(value,digits)),
            element("small",unit)
        );

        $("researchMetrics").append(card);
    });

    const rows = data.models.slice()
        .sort((a,b)=>a.mae-b.mae);

    $("modelTable").replaceChildren();

    rows.forEach(row =>
        tableRow($("modelTable"),[
            modelLabel(row.model),
            row.analysis_role === "ablation" ? "Ablation" : "Đối chứng / chính",
            fmt(row.mae,4),
            fmt(row.rmse,4),
            fmt(row.r2,4),
            fmt(row.mape_pct,2)
        ],row.model==="TFT_Full")
    );

    const main = rows
        .filter(row=>[
            "Ridge_current_matched",
            "TFT_Full",
            "Ridge_full",
            "LSTM_ensemble",
            "GRU_ensemble",
            "XGBoost_full",
            "RandomForest_full"
        ].includes(row.model));

    $("mainComparison").replaceChildren();

    const mainMax = Math.max(...main.map(x=>x.mae));

    main.forEach(row=>
        bar(
            $("mainComparison"),
            modelLabel(row.model),
            row.mae,
            mainMax,
            row.model==="TFT_Full"?"active":""
        )
    );

    const ablations = rows
        .filter(row=>
            row.analysis_role==="ablation" ||
            row.model==="TFT_Full"
        );

    $("ablationComparison").replaceChildren();

    const ablationMax = Math.max(
        ...ablations.map(x=>x.mae)
    );

    ablations.forEach(row=>
        bar(
            $("ablationComparison"),
            modelLabel(row.model),
            row.mae,
            ablationMax,
            row.model==="TFT_Full"?"active":"ablation"
        )
    );

    const note = element(
        "p",
        `Độ phủ P10–P90: ${fmt(metrics.coverage_p10_p90_pct,2)}%. ` +
        `Giao nhau phân vị: ${metrics.quantile_crossings} mẫu.`,
        "muted"
    );

    $("ablationComparison").append(note);
}

async function loadXAI() {
    const container = $("xaiContent");

    try {
        const data = await api("/static/research-xai.json");

        container.replaceChildren();

        if (!data.available) {
            container.append(
                element("p",
                    "Chưa tìm được bảng trọng số tổng hợp phù hợp " +
                    "trong báo cáo Phase 09A.",
                    "muted"
                )
            );
            return;
        }

        const labels = {
            static:"Biến tĩnh",
            encoder:"Đặc trưng lịch sử",
            decoder:"Đặc trưng mùa dự báo",
            attention:"Temporal Attention"
        };

        for (const [component, rows] of Object.entries(data.groups)) {
            const block = element("div",undefined,"xai-block");

            block.append(
                element("h3",labels[component]||component)
            );

            const bars = element("div",undefined,"bars");
            const max = Math.max(...rows.map(r=>r.weight));

            rows.forEach(row=>{
                const label =
                    featureLabels[row.feature]?.[0] ||
                    ({
                        province:"Tỉnh / Thành phố",
                        season:"Mùa vụ",
                        year_t_minus_1:"Một năm trước",
                        year_t_minus_2:"Hai năm trước",
                        year_t_minus_3:"Ba năm trước"
                    }[row.feature]) ||
                    row.feature;

                bar(bars,label,row.weight,max,"active",2,"%");
            });

            block.append(bars);
            container.append(block);
        }

    } catch(error) {
        container.replaceChildren(
            element("p","Chưa tải được báo cáo XAI.","muted")
        );
    }
}

async function runPrediction(event) {
    if(event) event.preventDefault();

    const button = $("predictButton");
    button.disabled = true;
    button.textContent = "Đang chạy TFT...";
    $("requestStatus").className = "";
    $("requestStatus").textContent =
        "Đang dự báo trực tiếp từ ba checkpoint.";

    const payload = {
        province:$("province").value,
        season:$("season").value,
        year:Number($("year").value)
    };

    try {

        const [prediction,history] = await Promise.all([
            api("/api/predict", {
                method:"POST",
                headers:{"Content-Type":"application/json"},
                body:JSON.stringify(payload)
            }),
            api("/api/history?"+new URLSearchParams({
                province:payload.province,
                season:payload.season
            }))
        ]);

        renderPrediction(prediction,history);

        $("requestStatus").textContent =
            "Dự báo hoàn thành. Không sử dụng năng suất thực tế làm đầu vào.";

    } catch(error) {

        $("requestStatus").className = "error";
        $("requestStatus").textContent =
            "Không thể dự báo: "+error.message;

    } finally {

        button.disabled = false;
        button.textContent = "Dự báo năng suất";
    }
}

$("forecastForm").addEventListener(
    "submit",
    runPrediction
);

$("downloadButton").addEventListener("click",()=>{

    if(!latestPrediction) return;

    const blob = new Blob(
        [JSON.stringify(latestPrediction,null,2)],
        {type:"application/json"}
    );

    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");

    a.href = url;
    a.download = `CropYield_${latestPrediction.sample_id}.json`;
    a.click();

    setTimeout(()=>URL.revokeObjectURL(url),1000);
});

window.addEventListener("resize",()=>{
    requestAnimationFrame(drawHistory);
});

async function initialize() {

    try {

        const [health,options,research] = await Promise.all([
            api("/api/health"),
            api("/api/options"),
            api("/api/research")
        ]);

        $("serverStatus").className = "status online";
        $("serverStatus").lastChild.textContent =
            ` ${health.models_loaded} TFT đã nạp`;

        fillSelect("province",options.provinces,"Bắc Ninh");
        fillSelect("season",options.seasons,"mua");
        fillSelect("year",options.years,2024);

        renderResearch(research);

        $("predictButton").disabled = false;

        loadXAI();

        await runPrediction();

    } catch(error) {

        $("serverStatus").className = "status offline";
        $("serverStatus").lastChild.textContent =
            " Không thể kết nối";

        $("requestStatus").className = "error";
        $("requestStatus").textContent =
            "Không tải được dữ liệu: "+error.message;
    }
}

initialize();
