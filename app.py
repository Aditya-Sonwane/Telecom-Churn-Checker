import json

import joblib
import streamlit as st

import train
from src.model import (CONTRACT, INTERNET, METRICS_PATH, MODEL_PATH, MODEL_VERSION, PAYMENT,
                       predict_churn, risk_band)

st.set_page_config(page_title="Telecom Churn Checker", page_icon="📶", layout="centered")

st.markdown("""
<style>
.card{border-radius:14px;padding:1.5rem 1.8rem;margin:1.2rem 0 .6rem 0;color:#fff}
.card.lower{background:linear-gradient(135deg,#047857,#34d399)}
.card.moderate{background:linear-gradient(135deg,#b45309,#fbbf24)}
.card.higher{background:linear-gradient(135deg,#991b1b,#f87171)}
.card .big{font-size:2.6rem;font-weight:700;line-height:1.15}
.card .sub{opacity:.95}
.note{color:#667;font-size:.88rem}
</style>
""", unsafe_allow_html=True)


def is_current():
    """True only if the saved model and metrics were produced by this version of the code."""
    try:
        return (MODEL_PATH.exists()
                and json.loads(METRICS_PATH.read_text()).get("version") == MODEL_VERSION)
    except (OSError, ValueError):
        return False


@st.cache_resource
def get_model():
    if not is_current():
        with st.spinner("Getting things ready for the first time (about a minute)..."):
            train.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_info():
    return json.loads(METRICS_PATH.read_text())


model, info = get_model(), get_info()
stats = info["feature_stats"]
yes_no = lambda label, help=None: st.radio(label, ["No", "Yes"], horizontal=True, help=help) == "Yes"

st.title("📶 Telecom Churn Checker")
st.write("Enter a telecom customer's details to see how likely they are to cancel their service.")

with st.form("form"):
    st.subheader("Account")
    c1, c2 = st.columns(2)
    tenure = c1.number_input("Months with the company", 1, 72, int(stats["tenure_months"]["median"]), 1)
    contract = c2.selectbox("Contract", CONTRACT)
    bill = c1.number_input("Monthly bill ($)", 18.0, 120.0, round(stats["monthly_charges"]["median"], 0), 1.0,
                           format="%.2f")
    payment = c2.selectbox("Payment method", PAYMENT)
    paperless = yes_no("Paperless billing")

    st.subheader("Services")
    c3, c4 = st.columns(2)
    internet = c3.selectbox("Internet service", INTERNET)
    security = c3.radio("Online security add-on", ["No", "Yes"], horizontal=True) == "Yes"
    support = c4.radio("Tech support add-on", ["No", "Yes"], horizontal=True) == "Yes"
    tv = c4.radio("Streaming TV", ["No", "Yes"], horizontal=True) == "Yes"
    st.caption("Choose No for add-ons if the customer has no internet service.")

    st.subheader("Customer")
    c5, c6, c7 = st.columns(3)
    senior = c5.radio("Senior citizen (65+)", ["No", "Yes"], horizontal=True) == "Yes"
    partner = c6.radio("Has a partner", ["No", "Yes"], horizontal=True) == "Yes"
    deps = c7.radio("Has dependents", ["No", "Yes"], horizontal=True) == "Yes"
    go = st.form_submit_button("Check churn risk", type="primary")

if go:
    p = predict_churn(model, {
        "tenure_months": tenure, "monthly_charges": bill, "internet": internet, "contract": contract,
        "payment": payment, "senior": int(senior), "partner": int(partner), "dependents": int(deps),
        "online_security": int(security), "tech_support": int(support), "streaming_tv": int(tv),
        "paperless": int(paperless)})
    band = risk_band(p)
    title, text = {
        "lower": ("Lower risk", "This customer looks like those who usually stay."),
        "moderate": ("Moderate risk", "This customer shares some traits with customers who left."),
        "higher": ("Higher risk", "This customer looks like many who left. A retention offer may help."),
    }[band]
    st.markdown(f'<div class="card {band}"><div class="sub">{title}</div>'
                f'<div class="big">{p * 100:.0f}% chance of leaving</div>'
                f'<div class="sub">{text}</div></div>', unsafe_allow_html=True)
    st.markdown(f'<p class="note">Based on {info["rows"]:,} past customers, of whom '
                f'{info["churn_rate"] * 100:.0f}% left. An estimate to prioritise follow-up, '
                f'not a certainty about any one person.</p>', unsafe_allow_html=True)
