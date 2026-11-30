import os
import pickle
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Review Sentiment Analyzer",
    page_icon="💬",
    layout="centered",
)

st.markdown(
    """
    <style>
        .main-header {
            text-align: center;
            padding: 1.2rem 1rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            color: #f8fafc;
            margin-bottom: 1.5rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.9rem;
        }
        .main-header p {
            margin: 0.4rem 0 0;
            color: #cbd5e1;
            font-size: 0.95rem;
        }
        .result-card {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            margin-top: 1rem;
            border: 1px solid #e2e8f0;
            background-color: #ffffff;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        }
        .badge-pos {
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            background-color: #dcfce7;
            color: #166534;
            font-weight: 700;
            font-size: 1rem;
        }
        .badge-neg {
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            background-color: #fee2e2;
            color: #991b1b;
            font-weight: 700;
            font-size: 1rem;
        }
        .badge-neu {
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            background-color: #e0f2fe;
            color: #075985;
            font-weight: 700;
            font-size: 1rem;
        }
    </style>
    <div class="main-header">
        <h1>💬 Review Sentiment Analyzer</h1>
        <p>Enter a customer or product review to predict sentiment and confidence score</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts(model_path: str = "sentiment.pkl", vec_path: str = "vectorizer.pkl"):
    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        return None, None
    with open(model_path, "rb") as f_model:
        model = pickle.load(f_model)
    with open(vec_path, "rb") as f_vec:
        vectorizer = pickle.load(f_vec)
    return model, vectorizer


def format_sentiment_label(raw_pred) -> str:
    if isinstance(raw_pred, (int, np.integer)):
        return "Positive" if raw_pred == 1 else "Negative"
    text = str(raw_pred).strip().lower()
    if text in {"1", "pos", "positive", "good"}:
        return "Positive"
    if text in {"0", "-1", "neg", "negative", "bad"}:
        return "Negative"
    return str(raw_pred).capitalize()


def compute_score(model, features) -> tuple[float, str]:
    # Case 1: Classifier supports predict_proba (e.g., LogisticRegression, MultinomialNB, RandomForest)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        score = float(np.max(probs)) * 100.0
        return score, "Confidence Probability"

    # Case 2: Margin-based classifier (e.g., LinearSVC / SVC without probability=True)
    if hasattr(model, "decision_function"):
        margin = float(np.ravel(model.decision_function(features))[0])
        # Map signed margin via sigmoid to [0%, 100%]
        prob_like = 1.0 / (1.0 + np.exp(-margin))
        score = max(prob_like, 1.0 - prob_like) * 100.0
        return score, "Decision Score (Sigmoid Scaled)"

    return 100.0, "Model Prediction"


model, vectorizer = load_artifacts()

if model is None or vectorizer is None:
    st.error(
        "Could not find `sentiment.pkl` and/or `vectorizer.pkl` in the current directory. "
        "Place both pickle files next to `app.py` and refresh."
    )
    st.stop()

review_text = st.text_area(
    "Write or paste a review below:",
    height=140,
    placeholder="Example: The battery life is amazing and the build quality feels very solid!",
)

col_btn1, col_btn2 = st.columns([1, 4])
with col_btn1:
    analyze_clicked = st.button("Analyze Sentiment", type="primary", use_container_width=True)

if analyze_clicked:
    cleaned = review_text.strip()
    if not cleaned:
        st.warning("Please enter a review before clicking **Analyze Sentiment**.")
    else:
        X_vec = vectorizer.transform([cleaned])
        raw_pred = model.predict(X_vec)[0]
        sentiment = format_sentiment_label(raw_pred)
        score, score_type = compute_score(model, X_vec)

        if sentiment == "Positive":
            badge_class = "badge-pos"
            bar_value = min(max(score / 100.0, 0.0), 1.0)
        elif sentiment == "Negative":
            badge_class = "badge-neg"
            bar_value = min(max(score / 100.0, 0.0), 1.0)
        else:
            badge_class = "badge-neu"
            bar_value = min(max(score / 100.0, 0.0), 1.0)

        st.markdown(
            f"""
            <div class="result-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <span class="{badge_class}">{sentiment}</span>
                    <span style="font-size:1.35rem; font-weight:700; color:#0f172a;">{score:.2f}%</span>
                </div>
                <p style="margin:0.75rem 0 0; color:#475569; font-size:0.9rem;">
                    <strong>Metric:</strong> {score_type}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(bar_value)
