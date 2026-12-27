"""Local Streamlit demo. Run with python -m streamlit run app.py."""
import json

import joblib
import pandas as pd
import streamlit as st

from src.data import FEATURES, MODEL, NUM, REPORT

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📶", layout="wide")
st.markdown("""<style>
.block-container{max-width:1100px;padding-top:3rem}
.eyebrow{color:#087e79;letter-spacing:.16em;font-weight:700;font-size:.8rem}
</style><div class="eyebrow">TELECOM &nbsp; / &nbsp; RETENTION LAB</div>""", unsafe_allow_html=True)
st.title("Customer Churn Prediction")
st.write("Use activity through month 9 to estimate whether a subscriber will leave by month 12.")


@st.cache_resource
def load_bundle(modified):
    return joblib.load(MODEL)


if not MODEL.exists():
    st.error("Run python train.py from the project directory first.")
    st.stop()

bundle = load_bundle(MODEL.stat().st_mtime_ns)
predict, evidence = st.tabs(["Customer assessment", "Model performance"])
labels = ["Subscription length (months)", "Charge band (0–10)", "Call duration (seconds)",
          "Total calls", "Text messages", "Distinct numbers called", "Failed calls"]
with predict:
    st.caption("Enter totals for the observation period. Defaults are training medians. No customer ID is needed.")
    with st.form("profile"):
        fields = {}
        cols = st.columns(3)
        for i, (key, label) in enumerate(zip(NUM, labels)):
            low, median, high = bundle["bounds"][key]
            fields[key] = cols[i % 3].number_input(label, low, high, median, step=1,
                                                    help=f"Training range {low}–{high}")
        fields["complains"] = int(cols[1].selectbox("Complaint recorded", ["No", "Yes"]) == "Yes")
        fields["tariff_plan"] = 1 + int(cols[2].selectbox("Plan", ["Pay as you go", "Contract"]) == "Contract")
        submit = st.form_submit_button("Predict churn", type="primary")
    if submit:
        row = pd.DataFrame([fields], columns=FEATURES)
        probability = float(bundle["model"].predict_proba(row)[0, 1])
        flag = probability >= bundle["threshold"]
        with st.container(border=True):
            left, right = st.columns(2)
            left.metric("Churn score", f"{probability:.1%}")
            right.metric("Prediction", "Churn" if flag else "Stay")
            st.progress(probability)
            st.caption(f"{bundle['name']} · Churn threshold {bundle['threshold']:.0%} · "
                       "Score is uncalibrated. Review before taking action.")
with evidence:
    metrics = json.loads((REPORT / "test.json").read_text())
    st.subheader(metrics["model"] + " · held-out evaluation")
    for col, key in zip(st.columns(4), ["precision", "recall", "f1", "roc_auc"]):
        col.metric(key.upper().replace("_", " "), f"{metrics[key]:.3f}")
    st.image(str(REPORT / "figures/test.png"))
    st.subheader("Five-fold validation")
    st.image(str(REPORT / "figures/comparison.png"))
    st.caption("Longer validation bars indicate better churn ranking. A large training gap suggests overfitting.")
st.caption("Learning demo · [UCI Iranian Churn](https://doi.org/10.24432/C5JW3Z) · CC BY 4.0")
