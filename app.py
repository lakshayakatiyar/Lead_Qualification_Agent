import os
import uuid
import pandas as pd
import numpy as np

from flask import Flask, request, render_template_string, send_file, redirect, url_for
from werkzeug.utils import secure_filename

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier


app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER


# ============================================================
# Helper Functions
# ============================================================

def clean_col(col):
    return str(col).strip().lower().replace(" ", "_")


def normalize_label(value):
    if pd.isna(value):
        return None

    text = str(value).strip().lower()

    if text in ["hot", "hot lead", "high", "high intent", "qualified hot"]:
        return "Hot"

    if text in ["warm", "warm lead", "medium", "medium intent", "qualified warm"]:
        return "Warm"

    if text in ["cold", "cold lead", "low", "low intent", "not interested"]:
        return "Cold"

    return None


def find_target_column(df):
    possible_target_cols = [
        "lead_status",
        "status",
        "label",
        "qualification",
        "lead_type",
        "lead_category",
        "lead_quality"
    ]

    for col in df.columns:
        cleaned = clean_col(col)

        if cleaned in possible_target_cols:
            normalized_values = df[col].apply(normalize_label)
            valid_count = normalized_values.notna().sum()

            if valid_count > 0:
                return col

    return None


def find_column(df, keywords):
    for col in df.columns:
        col_clean = clean_col(col)

        for keyword in keywords:
            if keyword in col_clean:
                return col

    return None


def is_yes(value):
    if pd.isna(value):
        return False

    text = str(value).strip().lower()

    yes_words = [
        "yes", "y", "true", "interested", "booked", "done",
        "confirmed", "scheduled", "positive", "ready", "agree"
    ]

    return any(word in text for word in yes_words)


def safe_number(value):
    try:
        if pd.isna(value):
            return 0

        text = str(value)
        text = text.replace(",", "")
        text = text.replace("₹", "")
        text = text.replace("$", "")
        text = text.strip()

        return float(text)

    except Exception:
        return 0


# ============================================================
# Rule-Based Lead Scoring
# ============================================================

def calculate_rule_score(row, df):
    score = 0
    reasons = []

    budget_col = find_column(df, ["budget", "amount", "price", "fee"])
    timeline_col = find_column(df, ["timeline", "urgency", "required", "need", "joining"])
    source_col = find_column(df, ["source", "platform", "channel"])
    calls_col = find_column(df, ["call", "calls"])
    messages_col = find_column(df, ["message", "messages", "whatsapp", "sms"])
    email_engagement_col = find_column(df, ["email_open", "email_opens", "mail_open", "email_click", "mail_click"])
    visit_col = find_column(df, ["visit", "website", "page_view"])
    demo_col = find_column(df, ["demo", "meeting", "appointment", "booking"])
    interest_col = find_column(df, ["interest", "response", "remark", "comment", "note"])
    last_activity_col = find_column(df, ["last_activity", "last_contact", "days_since", "inactive"])

    # Demo / meeting signal
    if demo_col and is_yes(row.get(demo_col)):
        score += 30
        reasons.append("Demo/meeting booked")

    # Interest signal
    if interest_col:
        interest_text = str(row.get(interest_col, "")).lower()

        positive_words = [
            "interested", "call me", "callback", "need", "details",
            "send", "ready", "urgent", "want", "yes", "positive",
            "join", "buy", "purchase"
        ]

        negative_words = [
            "not interested", "no need", "reject", "decline",
            "wrong number", "not required", "negative", "don't call",
            "do not call"
        ]

        if any(word in interest_text for word in positive_words):
            score += 20
            reasons.append("Positive interest shown")

        if any(word in interest_text for word in negative_words):
            score -= 25
            reasons.append("Negative response found")

    # Timeline signal
    if timeline_col:
        timeline_text = str(row.get(timeline_col, "")).lower()

        if any(word in timeline_text for word in ["today", "urgent", "immediate", "now", "this week", "1 week"]):
            score += 25
            reasons.append("Immediate requirement")

        elif any(word in timeline_text for word in ["this month", "month", "soon", "15 days", "2 weeks"]):
            score += 15
            reasons.append("Requirement is coming soon")

        elif any(word in timeline_text for word in ["later", "after", "3 month", "6 month", "future"]):
            score += 5
            reasons.append("Future requirement")

    # Budget signal
    if budget_col:
        budget_value = safe_number(row.get(budget_col))

        all_budgets = df[budget_col].apply(safe_number)
        valid_budgets = all_budgets[all_budgets > 0]
        median_budget = valid_budgets.median() if len(valid_budgets) > 0 else 0

        if budget_value > 0 and median_budget > 0:
            if budget_value >= median_budget:
                score += 20
                reasons.append("Budget looks strong")
            else:
                score += 8
                reasons.append("Budget available but lower than average")
        else:
            budget_text = str(row.get(budget_col, "")).lower()

            if any(word in budget_text for word in ["high", "good", "approved", "ready", "yes"]):
                score += 20
                reasons.append("Budget seems ready")

            elif any(word in budget_text for word in ["low", "no", "not decided"]):
                score += 3
                reasons.append("Budget not clearly ready")

    # Calls signal
    if calls_col:
        calls = safe_number(row.get(calls_col))

        if calls >= 3:
            score += 15
            reasons.append("Multiple call interactions")
        elif calls >= 1:
            score += 8
            reasons.append("At least one call interaction")

    # Messages signal
    if messages_col:
        messages = safe_number(row.get(messages_col))

        if messages >= 5:
            score += 12
            reasons.append("Good message engagement")
        elif messages >= 1:
            score += 6
            reasons.append("Some message engagement")

    # Email engagement signal
    if email_engagement_col:
        email_value = row.get(email_engagement_col)

        if is_yes(email_value):
            score += 10
            reasons.append("Email engagement found")
        else:
            email_num = safe_number(email_value)

            if email_num >= 2:
                score += 10
                reasons.append("Email opened multiple times")
            elif email_num == 1:
                score += 5
                reasons.append("Email opened once")

    # Website visit signal
    if visit_col:
        visits = safe_number(row.get(visit_col))

        if visits >= 5:
            score += 15
            reasons.append("High website activity")
        elif visits >= 1:
            score += 8
            reasons.append("Website activity found")

    # Source signal
    if source_col:
        source_text = str(row.get(source_col, "")).lower()

        high_intent_sources = [
            "referral", "website", "google", "inbound", "form",
            "landing page", "organic", "direct"
        ]

        medium_intent_sources = [
            "facebook", "instagram", "linkedin", "youtube", "ad", "campaign"
        ]

        if any(src in source_text for src in high_intent_sources):
            score += 10
            reasons.append("High-intent lead source")

        elif any(src in source_text for src in medium_intent_sources):
            score += 5
            reasons.append("Marketing/social source")

    # Last activity signal
    if last_activity_col:
        days = safe_number(row.get(last_activity_col))

        if days > 0:
            if days <= 2:
                score += 15
                reasons.append("Very recent activity")
            elif days <= 7:
                score += 10
                reasons.append("Recent activity")
            elif days <= 30:
                score += 5
                reasons.append("Activity within last month")
            else:
                score -= 5
                reasons.append("Lead inactive for long time")

    score = max(0, min(score, 100))

    if score >= 70:
        prediction = "Hot"
    elif score >= 40:
        prediction = "Warm"
    else:
        prediction = "Cold"

    if score >= 85:
        confidence = 95
    elif score >= 70:
        confidence = 88
    elif score >= 55:
        confidence = 78
    elif score >= 40:
        confidence = 68
    elif score >= 25:
        confidence = 62
    else:
        confidence = 55

    if len(reasons) == 0:
        reasons.append("Limited lead signals available")

    return prediction, score, confidence, ", ".join(reasons[:4])


# ============================================================
# ML-Based Prediction
# ============================================================

def remove_sensitive_and_id_columns(df, target_col=None):
    drop_keywords = [
        "name",
        "phone",
        "mobile",
        "email",
        "address",
        "aadhaar",
        "pan",
        "password",
        "religion",
        "caste",
        "gender",
        "marital",
        "political",
        "disability",
        "health",
        "medical"
    ]

    drop_cols = []

    for col in df.columns:
        col_clean = clean_col(col)

        if target_col and col == target_col:
            drop_cols.append(col)
            continue

        for keyword in drop_keywords:
            if keyword in col_clean:
                drop_cols.append(col)
                break

    feature_df = df.drop(columns=list(set(drop_cols)), errors="ignore")

    return feature_df, list(set(drop_cols))


def supervised_ml_prediction(df, target_col):
    df_copy = df.copy()

    y = df_copy[target_col].apply(normalize_label)
    train_mask = y.notna()

    if train_mask.sum() < 10:
        return None, "ML model ke liye minimum 10 labelled rows required hain."

    if y[train_mask].nunique() < 2:
        return None, "ML model ke liye minimum 2 classes required hain."

    X, dropped_cols = remove_sensitive_and_id_columns(df_copy, target_col=target_col)

    if X.shape[1] == 0:
        return None, "Useful feature columns nahi mile."

    X_train = X.loc[train_mask]
    y_train = y.loc[train_mask]

    numeric_features = X_train.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    categorical_features = [col for col in X_train.columns if col not in numeric_features]

    transformers = []

    if numeric_features:
        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median"))
            ]
        )

        transformers.append(("num", numeric_transformer, numeric_features))

    if categorical_features:
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]
        )

        transformers.append(("cat", categorical_transformer, categorical_features))

    if not transformers:
        return None, "ML ke liye valid numeric ya categorical features nahi mile."

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )

    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    clf.fit(X_train, y_train)

    predictions = clf.predict(X)
    probabilities = clf.predict_proba(X)
    confidence = probabilities.max(axis=1) * 100

    result_df = df_copy.copy()
    result_df["Predicted_Lead_Type"] = predictions
    result_df["Confidence_%"] = confidence.round(2)

    rule_outputs = df_copy.apply(lambda row: calculate_rule_score(row, df_copy), axis=1)

    result_df["Lead_Score"] = [item[1] for item in rule_outputs]
    result_df["Reason"] = [item[3] for item in rule_outputs]

    message = "ML model used successfully."

    if dropped_cols:
        message += " Sensitive/ID columns ignored: " + ", ".join(dropped_cols)

    return result_df, message


def rule_based_prediction(df):
    result_df = df.copy()

    outputs = result_df.apply(lambda row: calculate_rule_score(row, result_df), axis=1)

    result_df["Predicted_Lead_Type"] = [item[0] for item in outputs]
    result_df["Lead_Score"] = [item[1] for item in outputs]
    result_df["Confidence_%"] = [item[2] for item in outputs]
    result_df["Reason"] = [item[3] for item in outputs]

    return result_df


def save_output_files(result_df, run_id):
    run_folder = os.path.join(OUTPUT_FOLDER, run_id)
    os.makedirs(run_folder, exist_ok=True)

    all_path = os.path.join(run_folder, "qualified_leads_result.csv")
    hot_path = os.path.join(run_folder, "hot_leads.csv")
    warm_path = os.path.join(run_folder, "warm_leads.csv")
    cold_path = os.path.join(run_folder, "cold_leads.csv")

    result_df.to_csv(all_path, index=False)
    result_df[result_df["Predicted_Lead_Type"] == "Hot"].to_csv(hot_path, index=False)
    result_df[result_df["Predicted_Lead_Type"] == "Warm"].to_csv(warm_path, index=False)
    result_df[result_df["Predicted_Lead_Type"] == "Cold"].to_csv(cold_path, index=False)

    return all_path, hot_path, warm_path, cold_path


# ============================================================
# Frontend HTML
# ============================================================

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Lead Qualification Agent</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <style>
        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            font-family: "Segoe UI", Arial, sans-serif;
            background:
                radial-gradient(circle at top left, rgba(37, 99, 235, 0.35), transparent 35%),
                radial-gradient(circle at top right, rgba(236, 72, 153, 0.25), transparent 30%),
                linear-gradient(135deg, #020617, #0f172a 45%, #111827);
            color: #e5e7eb;
            min-height: 100vh;
        }

        .page {
            width: 94%;
            max-width: 1350px;
            margin: auto;
            padding: 36px 0 55px;
        }

        .hero {
            position: relative;
            overflow: hidden;
            border-radius: 30px;
            padding: 38px;
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.22);
            box-shadow: 0 30px 80px rgba(0, 0, 0, 0.45);
            backdrop-filter: blur(18px);
        }

        .hero::before {
            content: "";
            position: absolute;
            width: 360px;
            height: 360px;
            right: -110px;
            top: -120px;
            background: radial-gradient(circle, rgba(59, 130, 246, 0.45), transparent 65%);
            filter: blur(4px);
        }

        .hero::after {
            content: "";
            position: absolute;
            width: 260px;
            height: 260px;
            left: -90px;
            bottom: -110px;
            background: radial-gradient(circle, rgba(244, 63, 94, 0.35), transparent 65%);
        }

        .hero-content {
            position: relative;
            z-index: 2;
            display: grid;
            grid-template-columns: 1.1fr 0.9fr;
            gap: 28px;
            align-items: center;
        }

        .badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 14px;
            border-radius: 999px;
            background: rgba(37, 99, 235, 0.16);
            border: 1px solid rgba(96, 165, 250, 0.35);
            color: #bfdbfe;
            font-size: 14px;
            font-weight: 700;
            margin-bottom: 18px;
        }

        h1 {
            margin: 0;
            font-size: clamp(38px, 5vw, 68px);
            line-height: 1.02;
            letter-spacing: -1.8px;
            color: #ffffff;
        }

        .gradient-text {
            background: linear-gradient(90deg, #60a5fa, #a78bfa, #fb7185);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .subtitle {
            margin-top: 18px;
            max-width: 720px;
            font-size: 18px;
            line-height: 1.7;
            color: #cbd5e1;
        }

        .quick-stats {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 14px;
            margin-top: 26px;
        }

        .mini-card {
            padding: 18px;
            border-radius: 20px;
            background: rgba(2, 6, 23, 0.58);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }

        .mini-card strong {
            display: block;
            color: #ffffff;
            font-size: 22px;
            margin-bottom: 5px;
        }

        .mini-card span {
            color: #94a3b8;
            font-size: 13px;
        }

        .upload-panel {
            position: relative;
            padding: 24px;
            border-radius: 26px;
            background: rgba(2, 6, 23, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.24);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.04);
        }

        .upload-title {
            margin: 0 0 8px;
            font-size: 22px;
            color: #ffffff;
        }

        .upload-subtitle {
            margin: 0 0 20px;
            color: #94a3b8;
            font-size: 14px;
            line-height: 1.5;
        }

        .drop-zone {
            border: 1.7px dashed rgba(96, 165, 250, 0.55);
            background:
                linear-gradient(135deg, rgba(37, 99, 235, 0.12), rgba(168, 85, 247, 0.08));
            border-radius: 22px;
            padding: 28px;
            text-align: center;
            transition: 0.25s ease;
            cursor: pointer;
            display: block;
        }

        .drop-zone:hover,
        .drop-zone.drag-over {
            border-color: #60a5fa;
            background: rgba(37, 99, 235, 0.2);
            transform: translateY(-2px);
        }

        .upload-icon {
            width: 68px;
            height: 68px;
            display: grid;
            place-items: center;
            margin: 0 auto 14px;
            border-radius: 22px;
            background: linear-gradient(135deg, #2563eb, #7c3aed);
            font-size: 32px;
            box-shadow: 0 18px 40px rgba(37, 99, 235, 0.35);
        }

        .drop-zone h3 {
            margin: 0;
            font-size: 20px;
            color: #ffffff;
        }

        .drop-zone p {
            margin: 9px 0 0;
            color: #94a3b8;
            font-size: 14px;
        }

        input[type="file"] {
            display: none;
        }

        .file-name {
            margin-top: 14px;
            padding: 12px 14px;
            border-radius: 14px;
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(148, 163, 184, 0.18);
            color: #cbd5e1;
            font-size: 14px;
            word-break: break-all;
        }

        .predict-btn {
            width: 100%;
            margin-top: 18px;
            border: 0;
            border-radius: 18px;
            padding: 16px 20px;
            cursor: pointer;
            color: white;
            font-size: 16px;
            font-weight: 800;
            letter-spacing: 0.2px;
            background: linear-gradient(135deg, #2563eb, #7c3aed, #db2777);
            box-shadow: 0 18px 36px rgba(37, 99, 235, 0.28);
            transition: 0.25s ease;
        }

        .predict-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 24px 44px rgba(124, 58, 237, 0.32);
        }

        .recommended {
            margin-top: 16px;
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }

        .chip {
            padding: 8px 11px;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(148, 163, 184, 0.18);
            color: #cbd5e1;
            font-size: 12px;
        }

        .message,
        .error {
            margin-top: 26px;
            padding: 18px 20px;
            border-radius: 18px;
            font-weight: 600;
        }

        .message {
            background: rgba(22, 101, 52, 0.22);
            border: 1px solid rgba(34, 197, 94, 0.38);
            color: #bbf7d0;
        }

        .error {
            background: rgba(127, 29, 29, 0.28);
            border: 1px solid rgba(248, 113, 113, 0.4);
            color: #fecaca;
        }

        .section {
            margin-top: 30px;
            padding: 28px;
            border-radius: 28px;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.28);
            backdrop-filter: blur(14px);
        }

        .section-head {
            display: flex;
            justify-content: space-between;
            gap: 20px;
            align-items: flex-end;
            margin-bottom: 18px;
        }

        .section-head h2 {
            margin: 0;
            font-size: 28px;
            color: #ffffff;
        }

        .section-head p {
            margin: 8px 0 0;
            color: #94a3b8;
            line-height: 1.5;
        }

        .result-cards {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 18px;
            margin-top: 26px;
        }

        .result-card {
            position: relative;
            overflow: hidden;
            padding: 24px;
            border-radius: 24px;
            background: rgba(2, 6, 23, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }

        .result-card::after {
            content: "";
            position: absolute;
            width: 120px;
            height: 120px;
            right: -45px;
            top: -45px;
            border-radius: 50%;
            opacity: 0.22;
        }

        .result-card.hot::after {
            background: #ef4444;
        }

        .result-card.warm::after {
            background: #f59e0b;
        }

        .result-card.cold::after {
            background: #38bdf8;
        }

        .result-card.total::after {
            background: #a78bfa;
        }

        .result-card .label {
            color: #94a3b8;
            font-size: 14px;
            font-weight: 700;
        }

        .result-card .number {
            margin-top: 8px;
            font-size: 42px;
            line-height: 1;
            font-weight: 900;
            color: #ffffff;
        }

        .result-card .hint {
            margin-top: 8px;
            color: #cbd5e1;
            font-size: 13px;
        }

        .download-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 14px;
            margin-top: 20px;
        }

        .download-btn {
            text-decoration: none;
            text-align: center;
            padding: 15px 14px;
            border-radius: 18px;
            color: #ffffff;
            font-weight: 800;
            background: rgba(37, 99, 235, 0.18);
            border: 1px solid rgba(96, 165, 250, 0.32);
            transition: 0.25s ease;
        }

        .download-btn:hover {
            transform: translateY(-2px);
            background: rgba(37, 99, 235, 0.32);
        }

        .download-btn.hot-d {
            border-color: rgba(248, 113, 113, 0.42);
        }

        .download-btn.warm-d {
            border-color: rgba(251, 191, 36, 0.42);
        }

        .download-btn.cold-d {
            border-color: rgba(56, 189, 248, 0.42);
        }

        .table-wrap {
            overflow-x: auto;
            border-radius: 22px;
            border: 1px solid rgba(148, 163, 184, 0.18);
        }

        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
            min-width: 950px;
        }

        th {
            position: sticky;
            top: 0;
            background: #111827;
            color: #ffffff;
            padding: 14px 12px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.2);
            text-align: left;
            white-space: nowrap;
        }

        td {
            padding: 13px 12px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
            color: #dbeafe;
            vertical-align: top;
        }

        tr:nth-child(even) {
            background: rgba(2, 6, 23, 0.35);
        }

        tr:hover {
            background: rgba(37, 99, 235, 0.12);
        }

        .info-grid {
            display: grid;
            grid-template-columns: 0.9fr 1.1fr;
            gap: 22px;
        }

        .steps {
            display: grid;
            gap: 14px;
        }

        .step {
            display: flex;
            gap: 14px;
            align-items: flex-start;
            padding: 16px;
            border-radius: 18px;
            background: rgba(2, 6, 23, 0.56);
            border: 1px solid rgba(148, 163, 184, 0.14);
        }

        .step-no {
            min-width: 34px;
            height: 34px;
            border-radius: 12px;
            display: grid;
            place-items: center;
            background: linear-gradient(135deg, #2563eb, #7c3aed);
            color: white;
            font-weight: 900;
        }

        .step strong {
            color: #ffffff;
        }

        .step p {
            margin: 4px 0 0;
            color: #94a3b8;
            line-height: 1.45;
            font-size: 14px;
        }

        .sample-box {
            background: #020617;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 22px;
            padding: 20px;
            overflow-x: auto;
        }

        pre {
            margin: 0;
            color: #bfdbfe;
            line-height: 1.55;
            font-size: 14px;
        }

        .footer-note {
            margin-top: 18px;
            color: #94a3b8;
            font-size: 13px;
            line-height: 1.6;
        }

        @media (max-width: 1000px) {
            .hero-content,
            .info-grid {
                grid-template-columns: 1fr;
            }

            .result-cards,
            .download-grid,
            .quick-stats {
                grid-template-columns: repeat(2, 1fr);
            }
        }

        @media (max-width: 620px) {
            .page {
                width: 95%;
                padding-top: 20px;
            }

            .hero,
            .section {
                padding: 22px;
                border-radius: 22px;
            }

            .result-cards,
            .download-grid,
            .quick-stats {
                grid-template-columns: 1fr;
            }

            h1 {
                font-size: 38px;
            }
        }
    </style>
</head>

<body>
    <div class="page">

        <div class="hero">
            <div class="hero-content">

                <div>
                    <div class="badge">⚡ AI Powered Lead Scoring System</div>

                    <h1>
                        Lead Qualification <span class="gradient-text">Agent</span>
                    </h1>

                    <p class="subtitle">
                        Upload your leads CSV and instantly classify every lead into
                        <b>Hot</b>, <b>Warm</b>, and <b>Cold</b> with smart score,
                        confidence percentage, and clear qualification reason.
                    </p>

                    <div class="quick-stats">
                        <div class="mini-card">
                            <strong>CSV</strong>
                            <span>Bulk lead upload</span>
                        </div>
                        <div class="mini-card">
                            <strong>AI + Rules</strong>
                            <span>Smart prediction logic</span>
                        </div>
                        <div class="mini-card">
                            <strong>Download</strong>
                            <span>Separate lead lists</span>
                        </div>
                    </div>
                </div>

                <div class="upload-panel">
                    <h2 class="upload-title">Upload Leads CSV</h2>
                    <p class="upload-subtitle">
                        Select a CSV file. The agent will analyze lead signals like budget,
                        timeline, calls, messages, source, interest and activity.
                    </p>

                    <form method="POST" enctype="multipart/form-data" id="uploadForm">
                        <label for="csv_file" class="drop-zone" id="dropZone">
                            <div class="upload-icon">📤</div>
                            <h3>Choose or Drop CSV File</h3>
                            <p>Only .csv file is supported</p>
                            <input type="file" id="csv_file" name="csv_file" accept=".csv" required>
                        </label>

                        <div class="file-name" id="fileName">No file selected yet</div>

                        <button class="predict-btn" type="submit" id="submitBtn">
                            🚀 Upload & Predict Leads
                        </button>
                    </form>

                    <div class="recommended">
                        <span class="chip">source</span>
                        <span class="chip">budget</span>
                        <span class="chip">timeline</span>
                        <span class="chip">calls</span>
                        <span class="chip">messages</span>
                        <span class="chip">website_visits</span>
                        <span class="chip">demo_booked</span>
                        <span class="chip">interest</span>
                        <span class="chip">last_activity_days</span>
                    </div>
                </div>

            </div>
        </div>

        {% if error %}
            <div class="error">❌ {{ error }}</div>
        {% endif %}

        {% if message %}
            <div class="message">✅ {{ message }}</div>
        {% endif %}

        {% if download_ready %}

            <div class="section">
                <div class="section-head">
                    <div>
                        <h2>Lead Qualification Summary</h2>
                        <p>Your uploaded leads are now segmented into Hot, Warm and Cold categories.</p>
                    </div>
                </div>

                <div class="result-cards">
                    <div class="result-card hot">
                        <div class="label">🔥 Hot Leads</div>
                        <div class="number">{{ hot_count }}</div>
                        <div class="hint">High priority leads</div>
                    </div>

                    <div class="result-card warm">
                        <div class="label">🌤 Warm Leads</div>
                        <div class="number">{{ warm_count }}</div>
                        <div class="hint">Follow-up required</div>
                    </div>

                    <div class="result-card cold">
                        <div class="label">❄ Cold Leads</div>
                        <div class="number">{{ cold_count }}</div>
                        <div class="hint">Low engagement leads</div>
                    </div>

                    <div class="result-card total">
                        <div class="label">📊 Total Leads</div>
                        <div class="number">{{ total_count }}</div>
                        <div class="hint">Processed successfully</div>
                    </div>
                </div>

                <div class="download-grid">
                    <a class="download-btn" href="/download/{{ run_id }}/all">⬇ All Results</a>
                    <a class="download-btn hot-d" href="/download/{{ run_id }}/hot">🔥 Hot Leads</a>
                    <a class="download-btn warm-d" href="/download/{{ run_id }}/warm">🌤 Warm Leads</a>
                    <a class="download-btn cold-d" href="/download/{{ run_id }}/cold">❄ Cold Leads</a>
                </div>
            </div>

            <div class="section">
                <div class="section-head">
                    <div>
                        <h2>Prediction Result Preview</h2>
                        <p>Showing first 100 rows only. Download full CSV from the buttons above.</p>
                    </div>
                </div>

                <div class="table-wrap">
                    {{ result_table | safe }}
                </div>
            </div>

        {% else %}

            <div class="section">
                <div class="info-grid">

                    <div>
                        <div class="section-head">
                            <div>
                                <h2>How It Works</h2>
                                <p>Simple 3-step process for lead qualification.</p>
                            </div>
                        </div>

                        <div class="steps">
                            <div class="step">
                                <div class="step-no">1</div>
                                <div>
                                    <strong>Upload CSV</strong>
                                    <p>Add your leads file with business signals like budget, source and interest.</p>
                                </div>
                            </div>

                            <div class="step">
                                <div class="step-no">2</div>
                                <div>
                                    <strong>Agent Analyzes Leads</strong>
                                    <p>System calculates lead score and predicts Hot, Warm or Cold category.</p>
                                </div>
                            </div>

                            <div class="step">
                                <div class="step-no">3</div>
                                <div>
                                    <strong>Download Segmented Leads</strong>
                                    <p>Get separate CSV files for Hot, Warm and Cold leads.</p>
                                </div>
                            </div>
                        </div>
                    </div>

                    <div>
                        <div class="section-head">
                            <div>
                                <h2>Sample CSV Format</h2>
                                <p>You can test your app with this sample structure.</p>
                            </div>
                        </div>

                        <div class="sample-box">
<pre>name,phone,email,source,budget,timeline,calls,messages,website_visits,demo_booked,interest,last_activity_days
Rahul,9876543210,rahul@gmail.com,Google,15000,Immediate,4,8,6,Yes,Interested and wants callback,1
Amit,9876543211,amit@gmail.com,Instagram,8000,This month,2,3,2,No,Asked for details,5
Suresh,9876543212,suresh@gmail.com,Facebook,0,Later,0,0,No,Not interested,40</pre>
                        </div>

                        <p class="footer-note">
                            Note: Prediction ke liye sensitive data use nahi hona chahiye.
                            Best accuracy ke liye budget, timeline, source, calls, messages,
                            demo booked, interest aur activity data add karo.
                        </p>
                    </div>

                </div>
            </div>

        {% endif %}

    </div>

    <script>
        const fileInput = document.getElementById("csv_file");
        const fileName = document.getElementById("fileName");
        const dropZone = document.getElementById("dropZone");
        const uploadForm = document.getElementById("uploadForm");
        const submitBtn = document.getElementById("submitBtn");

        fileInput.addEventListener("change", function () {
            if (this.files.length > 0) {
                fileName.textContent = "Selected file: " + this.files[0].name;
            } else {
                fileName.textContent = "No file selected yet";
            }
        });

        dropZone.addEventListener("dragover", function (e) {
            e.preventDefault();
            dropZone.classList.add("drag-over");
        });

        dropZone.addEventListener("dragleave", function () {
            dropZone.classList.remove("drag-over");
        });

        dropZone.addEventListener("drop", function (e) {
            e.preventDefault();
            dropZone.classList.remove("drag-over");

            if (e.dataTransfer.files.length > 0) {
                fileInput.files = e.dataTransfer.files;
                fileName.textContent = "Selected file: " + e.dataTransfer.files[0].name;
            }
        });

        uploadForm.addEventListener("submit", function () {
            submitBtn.textContent = "⏳ Processing Leads...";
            submitBtn.style.opacity = "0.85";
            submitBtn.disabled = true;
        });
    </script>
</body>
</html>
"""


# ============================================================
# Flask Routes
# ============================================================

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            file = request.files.get("csv_file")

            if file is None or file.filename == "":
                return render_template_string(
                    HTML_TEMPLATE,
                    error="Please upload a CSV file.",
                    message=None,
                    download_ready=False
                )

            original_filename = secure_filename(file.filename)

            if not original_filename.lower().endswith(".csv"):
                return render_template_string(
                    HTML_TEMPLATE,
                    error="Only CSV files are allowed.",
                    message=None,
                    download_ready=False
                )

            upload_id = str(uuid.uuid4())[:8]
            upload_filename = upload_id + "_" + original_filename
            upload_path = os.path.join(app.config["UPLOAD_FOLDER"], upload_filename)

            file.save(upload_path)

            df = pd.read_csv(upload_path)

            if df.empty:
                return render_template_string(
                    HTML_TEMPLATE,
                    error="CSV file empty hai. Please valid data upload karo.",
                    message=None,
                    download_ready=False
                )

            target_col = find_target_column(df)

            if target_col:
                result_df, message = supervised_ml_prediction(df, target_col)

                if result_df is None:
                    message = message + " Rule-based prediction used instead."
                    result_df = rule_based_prediction(df)
            else:
                result_df = rule_based_prediction(df)
                message = "No Hot/Warm/Cold label column found. Rule-based prediction used."

            run_id = str(uuid.uuid4())[:8]
            save_output_files(result_df, run_id)

            hot_count = int((result_df["Predicted_Lead_Type"] == "Hot").sum())
            warm_count = int((result_df["Predicted_Lead_Type"] == "Warm").sum())
            cold_count = int((result_df["Predicted_Lead_Type"] == "Cold").sum())
            total_count = int(len(result_df))

            result_table = result_df.head(100).to_html(
                classes="data-table",
                index=False,
                escape=True
            )

            return render_template_string(
                HTML_TEMPLATE,
                error=None,
                message=message,
                download_ready=True,
                run_id=run_id,
                result_table=result_table,
                hot_count=hot_count,
                warm_count=warm_count,
                cold_count=cold_count,
                total_count=total_count
            )

        except Exception as e:
            return render_template_string(
                HTML_TEMPLATE,
                error=f"Error while processing CSV: {str(e)}",
                message=None,
                download_ready=False
            )

    return render_template_string(
        HTML_TEMPLATE,
        error=None,
        message=None,
        download_ready=False
    )


@app.route("/download/<run_id>/<file_type>")
def download_file(run_id, file_type):
    file_map = {
        "all": "qualified_leads_result.csv",
        "hot": "hot_leads.csv",
        "warm": "warm_leads.csv",
        "cold": "cold_leads.csv"
    }

    if file_type not in file_map:
        return redirect(url_for("index"))

    file_name = file_map[file_type]
    file_path = os.path.join(app.config["OUTPUT_FOLDER"], run_id, file_name)

    if not os.path.exists(file_path):
        return redirect(url_for("index"))

    return send_file(
        file_path,
        as_attachment=True,
        download_name=file_name,
        mimetype="text/csv"
    )


if __name__ == "__main__":
    app.run(debug=True)
