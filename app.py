"""Breast cancer prediction dashboard. Run: streamlit run app.py

Expected in ./artifacts: logistic_regression.joblib, scaler.joblib (if saved separately),
metrics.json containing {"test_accuracy": 0.965}.
"""
import json
import warnings
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from Model_Wrapper import CustomScaler, CustomLogisticRegression

ART = Path(__file__).parent / "artifacts"
MODEL_PATH, SCALER_PATH, METRICS_PATH = ART / "logistic_regression.joblib", ART / "scaler.joblib", ART / "metrics.json"
USE_SCALER = True  # set False if trained on raw values; ignored when the model is a Pipeline
ACCURACY_WARN = 80.0

SECTIONS = {"Mean": "mean", "Standard error": "se", "Worst": "worst"}
BASE = ["radius", "texture", "perimeter", "area", "smoothness", "compactness",
        "concavity", "concave points", "symmetry", "fractal_dimension"]
FEATURES = [f"{b}_{s}" for s in SECTIONS.values() for b in BASE]  # fallback training order

RED, GREEN, ACID, IDLE = "#FF1744", "#39FF14", "#E6FF00", "#6F7FA8"
STATE = {  # malignant? -> (color, circle size px, circle text, prediction text)
    None: (IDLE, 220, "Awaiting input", "No prediction yet"),
    True: (RED, 310, "MALIGNANT", "Malignant"),
    False: (GREEN, 180, "BENIGN", "Benign"),
}


@st.cache_resource
def load():
    model = joblib.load(MODEL_PATH)
    scaler = None if isinstance(model, Pipeline) or not USE_SCALER else joblib.load(SCALER_PATH)
    order = list(getattr(model if scaler is None else scaler, "feature_names_in_", FEATURES))
    if sorted(order) != sorted(FEATURES):
        raise ValueError("Model column names differ from the 30 fields in this app. Edit BASE in app.py.")
    return model, scaler, order


def load_accuracy():
    try:
        value = float(json.loads(METRICS_PATH.read_text())["test_accuracy"])
        return value * 100 if value <= 1 else value
    except Exception:
        return None


def predict(values):
    model, scaler, order = load()
    X = pd.DataFrame([[values[n] for n in order]], columns=order)  # training column order
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if scaler is not None:
            X = scaler.transform(X)
        label = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
    p_malignant = None if proba is None else float(proba[list(model.classes_).index(1)])
    return label == 1, p_malignant


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');
html,body,.stApp{background:__BG__!important}
.stApp,.stApp p,.stApp label,.stApp input,.stApp button{font-family:'Sora',sans-serif}
[data-testid="stHeader"],footer{display:none}
.block-container{max-width:1100px;padding-top:2rem}
.title{font-size:clamp(1.7rem,3.4vw,2.4rem);font-weight:600;color:__FG__;margin-bottom:1.2rem}
.alert{margin-bottom:1rem;padding:1rem 1.3rem;border-radius:16px;background:#0C1000;border:2px solid #E6FF00;color:#E6FF00;font-weight:700;font-size:clamp(1.05rem,2.4vw,1.5rem);box-shadow:0 0 36px #E6FF0070}
.alert small{display:block;margin-top:.2rem;font-size:.88rem;font-weight:400;color:#EEF7A8}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:.9rem;margin-bottom:1rem}
.stats>div{padding:1rem 1.2rem;border-radius:16px;background:#0D1424;border:1px solid #1F2A46;color:#E7ECFF;font-size:1.2rem;font-weight:600}
.stats small{display:block;margin-bottom:.3rem;font-size:.8rem;font-weight:400;color:#93A0C6}
.stats small.p{margin:.4rem 0 0}
.stats .acc{font-size:2rem;font-weight:700;color:#39FF14}
.stats .acc.low{color:#E6FF00}
.stage{display:grid;place-items:center;height:400px;margin-bottom:1rem;border-radius:28px;background:#0D1424;border:1px solid #1F2A46}
.orb{display:grid;place-items:center;width:min(var(--s),70vw);aspect-ratio:1;border-radius:50%;text-align:center;
font-size:calc(var(--s)*.1);font-weight:700;color:var(--c);border:3px solid var(--c);text-shadow:0 0 14px var(--c);
background:radial-gradient(circle at 50% 35%,var(--g),#050810 75%);
box-shadow:0 0 30px var(--c),0 0 100px var(--h),inset 0 0 40px var(--g);
animation:arrive .8s cubic-bezier(.2,.9,.3,1.15) both,glow 3s ease-in-out .8s infinite}
.orb.low{outline:4px solid #E6FF00;outline-offset:16px;filter:drop-shadow(0 0 12px #E6FF00)}
@keyframes arrive{from{transform:scale(.55);opacity:0}to{transform:scale(1);opacity:1}}
@keyframes glow{50%{box-shadow:0 0 46px var(--c),0 0 150px var(--h),inset 0 0 52px var(--g)}}
@media (prefers-reduced-motion:reduce){.orb{animation:none}}
[data-testid="stForm"]{padding:1.2rem;border-radius:20px;background:#0D1424;border:1px solid #1F2A46}
[data-testid="stWidgetLabel"] p{font-size:.8rem;color:#93A0C6}
[data-testid="stNumberInput"] div[data-baseweb="input"]{border-radius:10px;background:#0A101D;border:1px solid #1F2A46}
[data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within{border-color:#38E1FF;box-shadow:0 0 14px #38E1FF55}
[data-testid="stNumberInput"] div[data-baseweb="base-input"],[data-testid="stNumberInput"] button{background:transparent}
[data-testid="stNumberInput"] input{color:#E7ECFF}
.stTabs [data-baseweb="tab-highlight"]{background:#38E1FF}
[data-testid="stFormSubmitButton"] button{width:100%;min-height:3.6rem;margin-bottom:.8rem;border:0;border-radius:14px;
background:linear-gradient(135deg,#38E1FF,#4D8DFF);box-shadow:0 0 28px #38E1FF60;transition:transform .15s,box-shadow .25s}
[data-testid="stFormSubmitButton"] button:hover{transform:translateY(-1px);box-shadow:0 0 44px #38E1FF99}
[data-testid="stFormSubmitButton"] button p{font-size:1.1rem;font-weight:700;color:#04101C}
"""


def dashboard(accuracy, result):
    warn = accuracy is not None and accuracy < ACCURACY_WARN
    malignant = None if result is None else result[0]
    color, size, label, prediction = STATE[malignant]
    if malignant is None and warn:
        color = ACID
    alert = (f'<div class="alert">MODEL ACCURACY IS BELOW 80%<small>Test accuracy is {accuracy:.1f}%. '
             f'Model performance is limited.</small></div>') if warn else ""
    proba = "" if result is None or result[1] is None else (
        f'<small class="p">Malignant {result[1]:.1%} / Benign {1 - result[1]:.1%}</small>')
    return (f'<div class="title">Breast cancer prediction</div>{alert}'
            f'<div class="stats"><div><small>Algorithm</small>Logistic Regression</div>'
            f'<div class="acc {"low" if warn else ""}"><small>Model accuracy</small>{"N/A" if accuracy is None else f"{accuracy:.1f}%"}</div>'
            f'<div><small>Prediction</small>{prediction}{proba}</div></div>'
            f'<div class="stage"><div class="orb {"low" if warn else ""}" '
            f'style="--c:{color};--g:{color}30;--h:{color}80;--s:{size}px">{label}</div></div>')


def main():
    st.set_page_config(page_title="Breast cancer prediction", layout="wide")
    accuracy = load_accuracy()
    warn = accuracy is not None and accuracy < ACCURACY_WARN
    css = CSS.replace("__BG__", "#F0FF1F" if warn else "#060A14").replace("__FG__", "#10140A" if warn else "#E7ECFF")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    top, result = st.empty(), None
    with st.form("measurements"):
        go = st.form_submit_button("PREDICT", type="primary")
        message = st.container()
        values = {}
        for tab, suffix in zip(st.tabs(list(SECTIONS)), SECTIONS.values()):
            with tab:
                names = [f"{b}_{suffix}" for b in BASE]
                for row in (names[:5], names[5:]):
                    for col, name in zip(st.columns(5), row):
                        values[name] = col.number_input(name, min_value=0.0, value=None, step=0.001,
                                                        format="%g", placeholder="Required")
    if go:
        missing = [n for n, v in values.items() if v is None]
        if missing:
            message.error(f"Fill in all 30 fields. Empty: {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}")
        else:
            try:
                result = predict(values)
            except Exception as exc:
                message.error(f"{type(exc).__name__}: {exc}")
    top.markdown(dashboard(accuracy, result), unsafe_allow_html=True)


main()