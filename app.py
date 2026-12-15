"""Streamlit app: paste a job posting, get Fake or Real.

Run:  streamlit run app.py
"""

import json
import os

import joblib
import pandas as pd
import streamlit as st

from src.features import build_features

st.set_page_config(page_title="Fake Job Posting Detector", page_icon="🔎", layout="centered")


@st.cache_resource
def load_model():
    bundle = joblib.load("models/model.joblib")
    return bundle["pipeline"], bundle["threshold"]


pipeline, threshold = load_model()

st.title("Fake Job Posting Detector")
st.write(
    "Paste the details of a job posting. A Random Forest model trained on 17,880 "
    "real and fake postings (EMSCAD dataset from Kaggle) predicts whether it is fraudulent."
)

EXAMPLES = {
    "Blank": {},
    "Suspicious example": {
        "title": "Data Entry Clerk - Work From Home",
        "company_profile": "",
        "description": "Earn $500 per day working from home! No experience needed. "
                       "Just a computer and internet. Send your details to get started "
                       "immediately. Limited positions available, apply now.",
        "requirements": "",
        "benefits": "Weekly pay, flexible hours",
        "salary_range": "",
        "telecommuting": True,
        "has_company_logo": False,
        "has_questions": False,
    },
    "Legit example": {
        "title": "Backend Software Engineer",
        "company_profile": "We build payment infrastructure used by thousands of online "
                           "businesses. Our engineering team is based in Bangalore and Berlin.",
        "description": "You will design and maintain APIs in Python and Go, work with "
                       "PostgreSQL and Kafka, and own services end to end with code reviews, "
                       "testing and on-call rotation.",
        "requirements": "3+ years of backend development, strong knowledge of SQL, "
                        "experience with distributed systems and cloud platforms.",
        "benefits": "Health insurance, learning budget, hybrid work.",
        "department": "Engineering",
        "salary_range": "",
        "telecommuting": False,
        "has_company_logo": True,
        "has_questions": True,
    },
}

choice = st.selectbox("Load an example", list(EXAMPLES))
ex = EXAMPLES[choice]

with st.form("posting"):
    title = st.text_input("Job title", ex.get("title", ""))
    company_profile = st.text_area("Company profile", ex.get("company_profile", ""), height=90)
    description = st.text_area("Job description", ex.get("description", ""), height=150)
    requirements = st.text_area("Requirements", ex.get("requirements", ""), height=90)
    benefits = st.text_area("Benefits", ex.get("benefits", ""), height=70)
    c1, c2 = st.columns(2)
    department = c1.text_input("Department", ex.get("department", ""))
    salary_range = c2.text_input("Salary range (e.g. 40000-60000)", ex.get("salary_range", ""))
    c3, c4, c5 = st.columns(3)
    has_company_logo = c3.checkbox("Company logo shown", ex.get("has_company_logo", False))
    has_questions = c4.checkbox("Has screening questions", ex.get("has_questions", False))
    telecommuting = c5.checkbox("Remote job", ex.get("telecommuting", False))
    submitted = st.form_submit_button("Check posting", type="primary")

if submitted:
    if not (title or description):
        st.warning("Enter at least a title or a description.")
    else:
        row = pd.DataFrame([{
            "title": title, "company_profile": company_profile,
            "description": description, "requirements": requirements,
            "benefits": benefits, "department": department,
            "salary_range": salary_range,
            "telecommuting": int(telecommuting),
            "has_company_logo": int(has_company_logo),
            "has_questions": int(has_questions),
        }])
        proba = float(pipeline.predict_proba(build_features(row))[0, 1])
        if proba >= threshold:
            st.error(f"### FAKE job posting\nFraud score: {proba:.2f} (threshold {threshold:.2f})")
        else:
            st.success(f"### REAL job posting\nFraud score: {proba:.2f} (threshold {threshold:.2f})")
        st.progress(min(proba, 1.0))

with st.expander("Model performance"):
    if os.path.exists("reports/metrics.json"):
        with open("reports/metrics.json") as f:
            m = pd.DataFrame(json.load(f)).T
        st.dataframe(m[["accuracy", "precision", "recall", "f1", "roc_auc"]].round(3))
        st.caption("Precision, recall and F1 are for the Fake class on a held out 20% test set.")
    if os.path.exists("reports/figures/confusion_matrix.png"):
        st.image("reports/figures/confusion_matrix.png", width=380)
