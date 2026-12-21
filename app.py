"""Wi-Fi jamming detection demo (COMSATS CSC 354 CEP). Self-contained: reads ./models next to this file.

Run locally:  python -m streamlit run app.py
Every window shown comes from recordings / time blocks the demo models never saw in training (outer fold 0 test part).
"""
import os
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "models")
st.set_page_config(page_title="Wi-Fi jamming detector", layout="wide")

CONFIG = {
    "JamShield (Wi-Fi link statistics, 10-reading windows)": dict(
        key="jamshield", group_by="file",
        models={"Random Forest, 25 trees (chosen)": "jamshield_rf25.joblib",
                "Random Forest, tuned (100 trees)": "jamshield_rf.joblib",
                "SVM-RBF, tuned": "jamshield_svm.joblib"}),
    "FedJam (5 KPIs, 256-sample windows)": dict(
        key="fedjam", group_by="class",
        models={"Random Forest, 50 trees (chosen)": "fedjam_rf50.joblib",
                "Random Forest, tuned (100 trees)": "fedjam_rf.joblib",
                "SVM-RBF, tuned": "fedjam_svm.joblib"}),
}


@st.cache_resource
def load_model(fname):
    return joblib.load(os.path.join(M, fname))


@st.cache_data
def load_demo(key):
    d = np.load(os.path.join(M, f"{key}_demo_unseen.npz"), allow_pickle=True)
    classes = [str(c) for c in d["classes"]]
    meta = None
    if key == "jamshield":
        meta = pd.read_csv(os.path.join(M, "jamshield_demo_unseen_meta.csv"))
    return d["X"], d["y"], classes, meta


st.title("Wi-Fi jamming detection and jammer-type classification")
st.caption("COMSATS Lahore, Machine Learning (CSC 354) CEP. Windows below come from recordings the models never saw in training. "
           "Data: JamShield and FedJam public testbed datasets (Yale University).")

side = st.sidebar
ds_name = side.selectbox("Dataset", list(CONFIG))
cfg = CONFIG[ds_name]
X, y, classes, meta = load_demo(cfg["key"])
mname = side.selectbox("Model", list(cfg["models"]))
model = load_model(cfg["models"][mname])["model"]

if cfg["group_by"] == "file":
    groups = meta.file.values
    label = "Unseen recording"
else:
    groups = np.array([classes[i] for i in y])
    label = "Held-out windows of class"
choice = side.selectbox(label, sorted(set(groups)))
idx = np.where(groups == choice)[0]
side.write(f"{len(idx)} windows, true class: **{classes[y[idx[0]]]}**")


def predict(rows):
    t = time.perf_counter()
    p = model.predict(X[rows])
    return p, (time.perf_counter() - t) * 1000 / len(rows)


def verdict(true, pred):
    if true == 0 and pred == 0:
        return "correct: no jamming"
    if true == 0:
        return "FALSE ALARM"
    if pred == 0:
        return "MISSED attack"
    return "detected, type correct" if true == pred else "detected, wrong type"


tab1, tab2, tab3 = st.tabs(["One window", "Replay", "Whole unseen set"])
with tab1:
    k = st.slider("Window number", 0, len(idx) - 1, 0)
    row = idx[k]
    p, ms = predict([row])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("True class", classes[y[row]])
    c2.metric("Predicted", classes[p[0]])
    c3.metric("Verdict", verdict(y[row], p[0]))
    c4.metric("Prediction time", f"{ms:.2f} ms")
    if hasattr(model, "predict_proba") and not hasattr(model, "named_steps"):
        st.bar_chart(pd.DataFrame({"probability": model.predict_proba(X[[row]])[0]}, index=classes))
    else:
        st.info("The SVM is used without probability estimates (not needed for the decision).")

with tab2:
    n = st.slider("Windows to replay", 20, min(400, len(idx)), min(120, len(idx)))
    start = st.slider("Start at window", 0, max(0, len(idx) - n), 0)
    rows = idx[start:start + n]
    p, ms = predict(rows)
    df = pd.DataFrame({"window": range(start, start + len(rows)), "true": [classes[i] for i in y[rows]],
                       "predicted": [classes[i] for i in p], "verdict": [verdict(a, b) for a, b in zip(y[rows], p)]})
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy on these windows", f"{(y[rows] == p).mean():.2f}")
    c2.metric("Flagged as jammed", f"{(p > 0).mean():.2f}")
    c3.metric("Time per window", f"{ms:.3f} ms")
    st.line_chart(pd.DataFrame({"true class": y[rows], "predicted class": p}, index=df.window))
    st.caption("Class codes: " + ", ".join(f"{i} = {c}" for i, c in enumerate(classes)))
    st.dataframe(df, height=260)

with tab3:
    p, ms = predict(np.arange(len(X)))
    jam, alarm = y > 0, p > 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy (4 classes)", f"{(p == y).mean():.3f}")
    c2.metric("Detection rate", f"{alarm[jam].mean():.3f}")
    c3.metric("False-alarm rate", f"{alarm[~jam].mean():.3f}")
    c4.metric("Time per window (batch)", f"{ms:.4f} ms")
    st.dataframe(pd.crosstab(pd.Series([classes[i] for i in y], name="true"),
                             pd.Series([classes[i] for i in p], name="predicted")))
    st.caption("One outer fold of the evaluation (held-out recordings / time block); the report gives the mean over all 4 folds.")
