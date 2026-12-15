"""Data cleaning and feature engineering shared by training and the app."""

import re

import numpy as np
import pandas as pd

TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]

# Structured fields that say something about how credible the employer is.
CREDIBILITY_FEATURES = [
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "has_company_profile",
    "has_requirements",
    "has_benefits",
    "has_salary_range",
    "has_department",
    "desc_length_log",
]

_URL = re.compile(r"(#URL_[^#]*#)|(https?://\S+)|(www\.\S+)")
_EMAIL = re.compile(r"(#EMAIL_[^#]*#)|(\S+@\S+)")
_PHONE = re.compile(r"#PHONE_[^#]*#")
_HTML = re.compile(r"<[^>]+>")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, replace URLs/emails/phones with tokens, drop symbols."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _URL.sub(" urltoken ", text)
    text = _EMAIL.sub(" emailtoken ", text)
    text = _PHONE.sub(" phonetoken ", text)
    text = _HTML.sub(" ", text)
    text = _NON_ALPHA.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def _filled(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().ne("").astype(int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a frame with one cleaned text column plus numeric credibility features."""
    df = df.copy()
    for col in TEXT_COLUMNS + ["salary_range", "department"]:
        if col not in df.columns:
            df[col] = ""
    for col in ["telecommuting", "has_company_logo", "has_questions"]:
        if col not in df.columns:
            df[col] = 0

    out = pd.DataFrame(index=df.index)
    out["text"] = (
        df[TEXT_COLUMNS].fillna("").astype(str).agg(" ".join, axis=1).map(clean_text)
    )
    out["telecommuting"] = df["telecommuting"].fillna(0).astype(int)
    out["has_company_logo"] = df["has_company_logo"].fillna(0).astype(int)
    out["has_questions"] = df["has_questions"].fillna(0).astype(int)
    out["has_company_profile"] = _filled(df["company_profile"])
    out["has_requirements"] = _filled(df["requirements"])
    out["has_benefits"] = _filled(df["benefits"])
    out["has_salary_range"] = _filled(df["salary_range"])
    out["has_department"] = _filled(df["department"])
    desc_len = df["description"].fillna("").astype(str).str.len()
    out["desc_length_log"] = np.log1p(desc_len)
    return out
