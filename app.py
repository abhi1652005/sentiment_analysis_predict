import math
import os
import pickle
import streamlit as st

st.set_page_config(
    page_title="Review Sentiment Analyzer",
    page_icon="💬",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f766e 100%);
    }
    .block-container {
        background: rgba(255, 255, 255, 0.97);
        border-radius: 20px;
        padding: 2.2rem 2.4rem !important;
        margin-top: 2.5rem;
        box-shadow: 0 25px 60px rgba(0, 0, 0, 0.35);
    }
    .badge-top {
        display: inline-block;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #0d9488;
        background: #ccfbf1;
        padding: 5px 12px;
        border-radius: 999px;
        margin-bottom: 8px;
    }
    .result-box {
        padding: 18px 20px;
        border-radius: 14px;
        border: 1px solid #e2e8f0;
        background: #f8fafc;
        margin-top: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    def _load(base_name: str):
        for ext in (".pki", ".pkl"):
            path = os.path.join(base_dir, f"{base_name}{ext}")
            if os.path.exists(path):
                with open(path, "rb") as f:
                    return pickle.load(f)
        raise FileNotFoundError(
            f"Could not find '{base_name}.pki' or '{base_name}.pkl' in {base_dir}"
        )

    return _load("vectorizer"), _load("sentiment")


def format_sentiment_label(raw_pred) -> str:
    if isinstance(raw_pred, (int, float)):
        return "Positive" if int(raw_pred) == 1 else "Negative"
    text = str(raw_pred).strip().lower()
    if text in {"1", "pos", "positive", "true", "yes"}:
        return "Positive"
    if text in {"0", "neg", "negative", "false", "no"}:
        return "Negative"
    return str(raw_pred).strip().title()


def predict_review(review_text: str, vectorizer, model) -> dict:
    features = vectorizer.transform([review_text])
    raw_pred = model.predict(features)[0]
    sentiment = format_sentiment_label(raw_pred)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        classes = list(getattr(model, "classes_", []))
        if 1 in classes:
            pos_prob = float(probs[classes.index(1)])
        elif "positive" in [str(c).lower() for c in classes]:
            pos_prob = float(probs[[str(c).lower() for c in classes].index("positive")])
        else:
            pos_prob = float(max(probs))
        score_value = round(pos_prob, 4)
        bar_percent = min(max(pos_prob, 0.0), 1.0)
        score_label = "Positive Sentiment Score"
    elif hasattr(model, "decision_function"):
        raw_score = float(model.decision_function(features)[0])
        prob_like = 1.0 / (1.0 + math.exp(-max(min(raw_score, 50), -50)))
        score_value = round(raw_score, 4)
        bar_percent = min(max(prob_like, 0.0), 1.0)
        score_label = "Decision Score"
    else:
        score_value = 1.0 if sentiment == "Positive" else 0.0
        bar_percent = 1.0 if sentiment == "Positive" else 0.15
        score_label = "Confidence Score"

    return {
        "sentiment": sentiment,
        "score": f"{score_value:.4f}",
        "score_label": score_label,
        "bar_percent": bar_percent,
    }


st.markdown('<span class="badge-top">TF-IDF Sentiment Engine</span>', unsafe_allow_html=True)
st.title("Review Sentiment Analyzer")
st.write("Enter a customer or product review below to classify its sentiment and inspect the model score.")

if "review_input" not in st.session_state:
    st.session_state["review_input"] = ""

col1, col2 = st.columns(2)
with col1:
    if st.button("Sample Positive", use_container_width=True):
        st.session_state["review_input"] = (
            "Amazing product! Battery lasts all day and customer support was very helpful."
        )
with col2:
    if st.button("Sample Negative", use_container_width=True):
        st.session_state["review_input"] = (
            "Very disappointed. Stopped working after two days and return process was painful."
        )

review = st.text_area(
    "Your Review",
    key="review_input",
    height=140,
    placeholder="e.g., The build quality is solid and delivery was super fast. Totally worth it!",
)

if st.button("Analyze Sentiment", type="primary", use_container_width=True):
    if not review.strip():
        st.warning("Please enter a review before submitting.")
    else:
        try:
            vectorizer, model = load_artifacts()
            result = predict_review(review.strip(), vectorizer, model)
            is_pos = result["sentiment"] == "Positive"

            st.markdown('<div class="result-box">', unsafe_allow_html=True)
            res_col1, res_col2 = st.columns([2, 1])
            with res_col1:
                if is_pos:
                    st.success(f"👍 Sentiment: **{result['sentiment']}**")
                else:
                    st.error(f"👎 Sentiment: **{result['sentiment']}**")
            with res_col2:
                st.metric(label=result["score_label"], value=result["score"])

            st.progress(result["bar_percent"])
            st.caption(f'Reviewed text: "{review.strip()}"')
            st.markdown("</div>", unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Prediction error: {exc}")
