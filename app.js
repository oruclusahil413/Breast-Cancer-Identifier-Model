const API_BASE = "http://127.0.0.1:8000";

const FEATURES = [
    { name: "Radius (mean)", group: "Mean Measurements", min: 6.98, max: 28.11, def: 14.13, step: 0.01, dec: 2 },
    { name: "Texture (mean)", min: 9.71, max: 39.28, def: 19.29, step: 0.01, dec: 2 },
    { name: "Perimeter (mean)", min: 43.79, max: 188.50, def: 91.97, step: 0.01, dec: 2 },
    { name: "Area (mean)", min: 143.50, max: 2501.00, def: 654.89, step: 0.1, dec: 2 },
    { name: "Smoothness (mean)", min: 0.05, max: 0.16, def: 0.10, step: 0.001, dec: 3 },
    { name: "Compactness (mean)", min: 0.02, max: 0.35, def: 0.10, step: 0.001, dec: 3 },
    { name: "Concavity (mean)", min: 0.00, max: 0.43, def: 0.09, step: 0.001, dec: 3 },
    { name: "Concave points (mean)", min: 0.00, max: 0.20, def: 0.05, step: 0.001, dec: 3 },
    { name: "Symmetry (mean)", min: 0.11, max: 0.30, def: 0.18, step: 0.001, dec: 3 },
    { name: "Fractal dimension (mean)", min: 0.05, max: 0.10, def: 0.06, step: 0.0005, dec: 4 },

    { name: "Radius (se)", group: "Standard Error (SE)", min: 0.11, max: 2.87, def: 0.41, step: 0.01, dec: 2 },
    { name: "Texture (se)", min: 0.36, max: 4.89, def: 1.22, step: 0.01, dec: 2 },
    { name: "Perimeter (se)", min: 0.76, max: 21.98, def: 2.87, step: 0.01, dec: 2 },
    { name: "Area (se)", min: 6.80, max: 542.20, def: 40.34, step: 0.1, dec: 2 },
    { name: "Smoothness (se)", min: 0.002, max: 0.031, def: 0.007, step: 0.0005, dec: 4 },
    { name: "Compactness (se)", min: 0.002, max: 0.135, def: 0.025, step: 0.0005, dec: 4 },
    { name: "Concavity (se)", min: 0.000, max: 0.396, def: 0.032, step: 0.001, dec: 3 },
    { name: "Concave points (se)", min: 0.000, max: 0.053, def: 0.012, step: 0.0005, dec: 4 },
    { name: "Symmetry (se)", min: 0.008, max: 0.079, def: 0.021, step: 0.0005, dec: 4 },
    { name: "Fractal dimension (se)", min: 0.001, max: 0.030, def: 0.004, step: 0.0002, dec: 4 },

    { name: "Radius (worst)", group: "Worst / Largest Values", min: 7.93, max: 36.04, def: 16.27, step: 0.01, dec: 2 },
    { name: "Texture (worst)", min: 12.02, max: 49.54, def: 25.68, step: 0.01, dec: 2 },
    { name: "Perimeter (worst)", min: 50.41, max: 251.20, def: 107.26, step: 0.01, dec: 2 },
    { name: "Area (worst)", min: 185.20, max: 4254.00, def: 880.58, step: 0.1, dec: 2 },
    { name: "Smoothness (worst)", min: 0.07, max: 0.22, def: 0.13, step: 0.001, dec: 3 },
    { name: "Compactness (worst)", min: 0.03, max: 1.06, def: 0.25, step: 0.001, dec: 3 },
    { name: "Concavity (worst)", min: 0.00, max: 1.25, def: 0.27, step: 0.001, dec: 3 },
    { name: "Concave points (worst)", min: 0.00, max: 0.29, def: 0.11, step: 0.001, dec: 3 },
    { name: "Symmetry (worst)", min: 0.16, max: 0.66, def: 0.29, step: 0.001, dec: 3 },
    { name: "Fractal dimension (worst)", min: 0.06, max: 0.21, def: 0.08, step: 0.0005, dec: 4 }
];

const RADAR_LABELS = [
    "Radius", "Texture", "Perimeter", "Area", "Smoothness",
    "Compactness", "Concavity", "Concave Points", "Symmetry", "Fractal Dimension"
];

let radarChart = null;

function buildSliders() {
    const container = document.getElementById("slidersContainer");
    FEATURES.forEach((feat, idx) => {
        if (feat.group) {
            const grp = document.createElement("div");
            grp.className = "slider-group-label";
            grp.textContent = feat.group;
            container.appendChild(grp);
        }

        const item = document.createElement("div");
        item.className = "slider-item";
        item.innerHTML = `
            <div class="slider-top">
                <span class="slider-name">${feat.name}</span>
                <span class="slider-badge" id="val-${idx}">${feat.def.toFixed(feat.dec)}</span>
            </div>
            <input type="range" id="slider-${idx}" min="${feat.min}" max="${feat.max}" step="${feat.step}" value="${feat.def}">
            <div class="slider-limits">
                <span>${feat.min.toFixed(2)}</span>
                <span>${feat.max.toFixed(2)}</span>
            </div>
        `;
        container.appendChild(item);

        const slider = item.querySelector("input");
        slider.addEventListener("input", () => {
            const v = parseFloat(slider.value);
            document.getElementById(`val-${idx}`).textContent = v.toFixed(feat.dec);
            updateRadarChart();
            updateKpis();
        });
    });
}

function getNormalizedGroups() {
    const norm = FEATURES.map((feat, idx) => {
        const val = parseFloat(document.getElementById(`slider-${idx}`).value);
        const pct = ((val - feat.min) / (feat.max - feat.min)) * 100;
        return Math.max(0, Math.min(100, Number(pct.toFixed(1))));
    });

    return {
        mean: norm.slice(0, 10),
        se: norm.slice(10, 20),
        worst: norm.slice(20, 30)
    };
}

function initRadarChart() {
    const ctx = document.getElementById("radarChart").getContext("2d");
    const groups = getNormalizedGroups();

    radarChart = new Chart(ctx, {
        type: "radar",
        data: {
            labels: RADAR_LABELS,
            datasets: [
                {
                    label: "Mean Value",
                    data: groups.mean,
                    borderColor: "#3b82f6",
                    backgroundColor: "rgba(59, 130, 246, 0.22)",
                    borderWidth: 2,
                    pointRadius: 3,
                    pointBackgroundColor: "#3b82f6"
                },
                {
                    label: "Standard Error",
                    data: groups.se,
                    borderColor: "#22d3ee",
                    backgroundColor: "rgba(34, 211, 238, 0.20)",
                    borderWidth: 2,
                    pointRadius: 3,
                    pointBackgroundColor: "#22d3ee"
                },
                {
                    label: "Worst Value",
                    data: groups.worst,
                    borderColor: "#f87171",
                    backgroundColor: "rgba(248, 113, 113, 0.22)",
                    borderWidth: 2,
                    pointRadius: 3,
                    pointBackgroundColor: "#f87171"
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    min: 0,
                    max: 100,
                    ticks: {
                        stepSize: 20,
                        color: "#64748b",
                        backdropColor: "transparent",
                        font: { size: 10 },
                        callback: (v) => `${v}%`
                    },
                    grid: {
                        color: "rgba(148, 163, 184, 0.16)"
                    },
                    angleLines: {
                        color: "rgba(148, 163, 184, 0.16)"
                    },
                    pointLabels: {
                        color: "#e2e8f0",
                        font: { size: 11, weight: "500" }
                    }
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
}

function updateRadarChart() {
    if (!radarChart) return;
    const groups = getNormalizedGroups();
    radarChart.data.datasets[0].data = groups.mean;
    radarChart.data.datasets[1].data = groups.se;
    radarChart.data.datasets[2].data = groups.worst;
    radarChart.update("none");
}

function updateKpis() {
    const groups = getNormalizedGroups();
    const avgMean = groups.mean.reduce((a, b) => a + b, 0) / 10;
    const avgWorst = groups.worst.reduce((a, b) => a + b, 0) / 10;
    const avgSe = groups.se.reduce((a, b) => a + b, 0) / 10;

    document.getElementById("kpiRisk").textContent = `${((avgMean + avgWorst) / 2).toFixed(1)} / 100`;
    document.getElementById("kpiUniformity").textContent = `${(100 - avgSe).toFixed(1)}%`;
    document.getElementById("kpiDeviation").textContent = `${Math.abs(avgWorst - avgMean).toFixed(1)}%`;
}

function getCurrentFeatures() {
    return FEATURES.map((_, idx) => parseFloat(document.getElementById(`slider-${idx}`).value));
}

function setSliderValues(values) {
    values.forEach((val, idx) => {
        const feat = FEATURES[idx];
        const slider = document.getElementById(`slider-${idx}`);
        slider.value = val;
        document.getElementById(`val-${idx}`).textContent = Number(val).toFixed(feat.dec);
    });
    updateRadarChart();
    updateKpis();
}

function resetBaseline() {
    setSliderValues(FEATURES.map(f => f.def));
    document.getElementById("patientIdPill").textContent = "Patient ID: BC-BASELINE";
    runPrediction();
}

async function loadRandomSample() {
    try {
        const res = await fetch(`${API_BASE}/random-sample`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();

        setSliderValues(data.features);
        const randomId = Math.floor(10000 + Math.random() * 90000);
        document.getElementById("patientIdPill").textContent = `Patient ID: BC-${randomId} (${data.actual_label})`;
        await runPrediction();
    } catch (err) {
        setOfflineStatus();
    }
}

async function runPrediction() {
    const features = getCurrentFeatures();
    try {
        const res = await fetch(`${API_BASE}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ features })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "API Error");

        setOnlineStatus();
        renderPrediction(data);
    } catch (err) {
        setOfflineStatus();
    }
}

function renderPrediction(data) {
    const card = document.getElementById("predictionCard");
    const isMalignant = data.prediction === 1;

    card.className = `prediction-card ${isMalignant ? "malignant" : "benign"}`;
    document.getElementById("predIcon").textContent = isMalignant ? "▲" : "●";
    document.getElementById("predTitle").textContent = isMalignant
        ? "Prediction: Malignant (Positive)"
        : "Prediction: Benign (Negative)";
    document.getElementById("predProb").textContent = `${data.probability}%`;
    document.getElementById("predThreshold").textContent = `Threshold: ${data.threshold}`;
    document.getElementById("probBarFill").style.width = `${Math.min(100, Math.max(0, data.probability))}%`;

    if (data.model_metrics) {
        const m = data.model_metrics;
        document.getElementById("predMetrics").textContent =
            `Accuracy: ${m.accuracy}% · Precision: ${m.precision}% · Recall: ${m.recall}% · F1: ${m.f1_score}%`;
    }
}

function setOnlineStatus() {
    document.getElementById("apiStatus").innerHTML =
        `Model Status: <strong class="online">Active</strong> | Connected to API`;
}

function setOfflineStatus() {
    document.getElementById("apiStatus").innerHTML =
        `Model Status: <strong class="offline">Disconnected</strong> | Run uvicorn server:app`;
}

document.getElementById("resetBtn").addEventListener("click", resetBaseline);
document.getElementById("randomBtn").addEventListener("click", loadRandomSample);
document.getElementById("predictBtn").addEventListener("click", runPrediction);

buildSliders();
initRadarChart();
updateKpis();
runPrediction();