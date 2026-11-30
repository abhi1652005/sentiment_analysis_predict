import math
import os
import pickle
from flask import Flask, render_template_string, request

app = Flask(__name__)


def load_artifact(base_name: str):
    """Load .pki artifact with automatic .pkl fallback."""
    for ext in (".pki", ".pkl"):
        path = f"{base_name}{ext}"
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
    raise FileNotFoundError(
        f"Could not find '{base_name}.pki' or '{base_name}.pkl' in {os.getcwd()}"
    )


vectorizer = load_artifact("vectorizer")
model = load_artifact("sentiment")


def format_sentiment_label(raw_pred) -> str:
    """Convert raw model output into a clean human-readable label."""
    if isinstance(raw_pred, (int, float)):
        return "Positive" if int(raw_pred) == 1 else "Negative"
    text = str(raw_pred).strip().lower()
    if text in {"1", "pos", "positive", "true", "yes"}:
        return "Positive"
    if text in {"0", "neg", "negative", "false", "no"}:
        return "Negative"
    return str(raw_pred).strip().title()


def predict_review(review_text: str) -> dict:
    """Transform review text and return sentiment label, score, and bar percentage."""
    features = vectorizer.transform([review_text])
    raw_pred = model.predict(features)[0]
    sentiment = format_sentiment_label(raw_pred)

    score_value = None
    score_label = "Confidence Score"
    bar_percent = 50.0

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        # Use positive class probability if binary, otherwise max class probability
        classes = list(getattr(model, "classes_", []))
        if 1 in classes:
            pos_idx = classes.index(1)
            pos_prob = float(probs[pos_idx])
        elif "positive" in [str(c).lower() for c in classes]:
            pos_idx = [str(c).lower() for c in classes].index("positive")
            pos_prob = float(probs[pos_idx])
        else:
            pos_prob = float(max(probs))

        score_value = round(pos_prob, 4)
        bar_percent = round(pos_prob * 100, 1)
        score_label = "Positive Sentiment Score"

    elif hasattr(model, "decision_function"):
        raw_score = float(model.decision_function(features)[0])
        # Map margin to 0..1 via sigmoid for visual display while preserving raw score
        prob_like = 1.0 / (1.0 + math.exp(-max(min(raw_score, 50), -50)))
        score_value = round(raw_score, 4)
        bar_percent = round(prob_like * 100, 1)
        score_label = "Decision Score"

    else:
        score_value = 1.0 if sentiment == "Positive" else 0.0
        bar_percent = 100.0 if sentiment == "Positive" else 15.0

    return {
        "sentiment": sentiment,
        "score": f"{score_value:.4f}",
        "score_label": score_label,
        "bar_percent": bar_percent,
    }


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Review Sentiment Analyzer</title>
  <style>
    :root {
      --bg-gradient: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f766e 100%);
      --card-bg: rgba(255, 255, 255, 0.96);
      --text-main: #0f172a;
      --text-muted: #475569;
      --primary: #0d9488;
      --primary-hover: #0f766e;
      --pos-bg: #dcfce7;
      --pos-text: #166534;
      --pos-bar: #16a34a;
      --neg-bg: #fee2e2;
      --neg-text: #991b1b;
      --neg-bar: #dc2626;
      --border: #e2e8f0;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      min-height: 100vh;
      background: var(--bg-gradient);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
      color: var(--text-main);
    }

    .container {
      width: 100%;
      max-width: 680px;
      background: var(--card-bg);
      border-radius: 20px;
      padding: 36px;
      box-shadow: 0 25px 60px rgba(0, 0, 0, 0.35);
      animation: fadeUp 0.45s ease-out;
    }

    @keyframes fadeUp {
      from {
        opacity: 0;
        transform: translateY(14px);
      }
      to {
        opacity: 1;
        transform: translateY(0);
      }
    }

    .header {
      margin-bottom: 24px;
    }

    .badge-top {
      display: inline-block;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--primary);
      background: #ccfbf1;
      padding: 6px 12px;
      border-radius: 999px;
      margin-bottom: 12px;
    }

    h1 {
      font-size: 28px;
      font-weight: 800;
      letter-spacing: -0.02em;
      margin-bottom: 6px;
    }

    .subtitle {
      color: var(--text-muted);
      font-size: 15px;
      line-height: 1.5;
    }

    label {
      display: block;
      font-weight: 600;
      font-size: 14px;
      margin-bottom: 8px;
      color: var(--text-main);
    }

    textarea {
      width: 100%;
      min-height: 135px;
      padding: 14px 16px;
      border: 1.5px solid var(--border);
      border-radius: 14px;
      font-family: inherit;
      font-size: 15px;
      line-height: 1.55;
      resize: vertical;
      transition: border-color 0.2s, box-shadow 0.2s;
      background: #f8fafc;
    }

    textarea:focus {
      outline: none;
      background: #ffffff;
      border-color: var(--primary);
      box-shadow: 0 0 0 4px rgba(13, 148, 136, 0.15);
    }

    .actions {
      display: flex;
      gap: 12px;
      margin-top: 16px;
      flex-wrap: wrap;
    }

    button.btn-submit {
      flex: 1;
      min-width: 180px;
      background: var(--primary);
      color: #ffffff;
      border: none;
      padding: 14px 22px;
      border-radius: 12px;
      font-size: 15px;
      font-weight: 700;
      cursor: pointer;
      transition: transform 0.15s, background 0.2s, box-shadow 0.2s;
      box-shadow: 0 8px 20px rgba(13, 148, 136, 0.28);
    }

    button.btn-submit:hover {
      background: var(--primary-hover);
      transform: translateY(-1px);
    }

    button.btn-sample {
      background: #f1f5f9;
      color: var(--text-main);
      border: 1px solid var(--border);
      padding: 14px 16px;
      border-radius: 12px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.2s;
    }

    button.btn-sample:hover {
      background: #e2e8f0;
    }

    .result-card {
      margin-top: 28px;
      padding: 22px;
      border-radius: 16px;
      border: 1px solid var(--border);
      background: #f8fafc;
      animation: fadeUp 0.3s ease-out;
    }

    .result-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 14px;
      flex-wrap: wrap;
    }

    .sentiment-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 16px;
      border-radius: 999px;
      font-weight: 800;
      font-size: 15px;
    }

    .pill-positive {
      background: var(--pos-bg);
      color: var(--pos-text);
    }

    .pill-negative {
      background: var(--neg-bg);
      color: var(--neg-text);
    }

    .score-box {
      text-align: right;
    }

    .score-label {
      font-size: 12px;
      color: var(--text-muted);
      font-weight: 600;
    }

    .score-value {
      font-size: 22px;
      font-weight: 800;
      color: var(--text-main);
    }

    .meter-track {
      width: 100%;
      height: 12px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 8px;
    }

    .meter-fill {
      height: 100%;
      border-radius: 999px;
      transition: width 0.45s ease;
    }

    .fill-positive {
      background: var(--pos-bar);
    }

    .fill-negative {
      background: var(--neg-bar);
    }

    .review-preview {
      margin-top: 14px;
      font-size: 13px;
      color: var(--text-muted);
      border-left: 3px solid #cbd5e1;
      padding-left: 12px;
    }

    .error-box {
      margin-top: 20px;
      padding: 14px 16px;
      border-radius: 12px;
      background: var(--neg-bg);
      color: var(--neg-text);
      font-size: 14px;
      font-weight: 600;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <span class="badge-top">TF-IDF Sentiment Engine</span>
      <h1>Review Sentiment Analyzer</h1>
      <p class="subtitle">Enter a customer or product review below to classify its sentiment and inspect the model score.</p>
    </div>

    <form method="POST" action="/">
      <label for="review">Your Review</label>
      <textarea
        id="review"
        name="review"
        placeholder="e.g., The build quality is solid and delivery was super fast. Totally worth it!"
        required
      >{{ review or "" }}</textarea>

      <div class="actions">
        <button type="submit" class="btn-submit">Analyze Sentiment</button>
        <button type="button" class="btn-sample" onclick="setSample('Amazing product! Battery lasts all day and customer support was very helpful.')">
          Sample Positive
        </button>
        <button type="button" class="btn-sample" onclick="setSample('Very disappointed. Stopped working after two days and return process was painful.')">
          Sample Negative
        </button>
      </div>
    </form>

    {% if error %}
      <div class="error-box">{{ error }}</div>
    {% endif %}

    {% if result %}
      {% set is_pos = result.sentiment == "Positive" %}
      <div class="result-card">
        <div class="result-top">
          <span class="sentiment-pill {{ 'pill-positive' if is_pos else 'pill-negative' }}">
            {{ "&#128077;" if is_pos else "&#128078;" }}
            {{ result.sentiment }}
          </span>
          <div class="score-box">
            <div class="score-label">{{ result.score_label }}</div>
            <div class="score-value">{{ result.score }}</div>
          </div>
        </div>

        <div class="meter-track">
          <div
            class="meter-fill {{ 'fill-positive' if is_pos else 'fill-negative' }}"
            style="width: {{ result.bar_percent }}%;"
          ></div>
        </div>

        <div class="review-preview">
          <strong>Reviewed text:</strong> "{{ review }}"
        </div>
      </div>
    {% endif %}
  </div>

  <script>
    function setSample(text) {
      document.getElementById("review").value = text;
      document.getElementById("review").focus();
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    review = ""
    result = None
    error = None

    if request.method == "POST":
        review = request.form.get("review", "").strip()
        if not review:
            error = "Please enter a review before submitting."
        else:
            try:
                result = predict_review(review)
            except Exception as exc:
                error = f"Prediction error: {exc}"

    return render_template_string(
        HTML_TEMPLATE,
        review=review,
        result=result,
        error=error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
