import os
import pickle

from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model + vectorizer once at startup
with open(os.path.join(BASE_DIR, "sentiment.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

CLASSES = [str(c).lower() for c in model.classes_]


def analyze(text: str) -> dict:
    """Return sentiment label, confidence score and per-class probabilities."""
    X = vectorizer.transform([text])
    probs = model.predict_proba(X)[0]
    scores = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
    label = max(scores, key=scores.get)
    return {
        "sentiment": label,
        "confidence": round(scores[label] * 100, 2),
        "positive": round(scores.get("positive", 0) * 100, 2),
        "negative": round(scores.get("negative", 0) * 100, 2),
    }


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Review Sentiment Analyzer</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --pos: #16c784;
      --neg: #ef4444;
      --ink: #1f2937;
      --muted: #6b7280;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Poppins', system-ui, -apple-system, 'Segoe UI', sans-serif;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
      color: var(--ink);
      background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
      background-attachment: fixed;
    }
    .card {
      width: 100%;
      max-width: 680px;
      background: rgba(255, 255, 255, 0.97);
      border-radius: 24px;
      padding: 40px 36px;
      box-shadow: 0 25px 60px rgba(0, 0, 0, 0.3);
    }
    .header { text-align: center; margin-bottom: 28px; }
    .header .icon { font-size: 46px; }
    .header h1 {
      font-size: 28px;
      font-weight: 700;
      margin-top: 6px;
      background: linear-gradient(90deg, #4f46e5, #db2777);
      -webkit-background-clip: text;
      background-clip: text;
      color: transparent;
    }
    .header p { color: var(--muted); font-size: 14px; margin-top: 6px; }
    textarea {
      width: 100%;
      min-height: 150px;
      resize: vertical;
      padding: 16px 18px;
      font-family: inherit;
      font-size: 15px;
      color: var(--ink);
      border: 2px solid #e5e7eb;
      border-radius: 14px;
      outline: none;
      transition: border-color .2s, box-shadow .2s;
    }
    textarea:focus {
      border-color: #7c3aed;
      box-shadow: 0 0 0 4px rgba(124, 58, 237, 0.15);
    }
    .btn {
      width: 100%;
      margin-top: 16px;
      padding: 15px;
      font-family: inherit;
      font-size: 16px;
      font-weight: 600;
      color: #fff;
      border: none;
      border-radius: 14px;
      cursor: pointer;
      background: linear-gradient(90deg, #4f46e5, #7c3aed, #db2777);
      transition: transform .15s, box-shadow .2s;
    }
    .btn:hover { transform: translateY(-2px); box-shadow: 0 10px 24px rgba(124, 58, 237, .4); }
    .btn:active { transform: translateY(0); }
    .btn:disabled { opacity: .7; cursor: wait; }
    .error {
      margin-top: 18px;
      padding: 12px 16px;
      border-radius: 12px;
      background: #fef2f2;
      color: #b91c1c;
      font-size: 14px;
    }
    .result {
      margin-top: 28px;
      padding: 26px;
      border-radius: 18px;
      text-align: center;
      animation: pop .4s ease;
    }
    .result.positive { background: #ecfdf5; border: 2px solid var(--pos); }
    .result.negative { background: #fef2f2; border: 2px solid var(--neg); }
    @keyframes pop { from { opacity: 0; transform: translateY(10px) scale(.98); } to { opacity: 1; transform: none; } }
    .emoji { font-size: 64px; line-height: 1; }
    .label {
      margin-top: 10px;
      font-size: 26px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 1px;
    }
    .positive .label { color: #059669; }
    .negative .label { color: #dc2626; }
    .conf { margin-top: 4px; font-size: 15px; color: var(--muted); }
    .conf strong { color: var(--ink); font-size: 18px; }
    .bars { margin-top: 22px; text-align: left; }
    .bar-row { margin-bottom: 14px; }
    .bar-head {
      display: flex;
      justify-content: space-between;
      font-size: 13px;
      font-weight: 600;
      margin-bottom: 6px;
    }
    .track { height: 12px; background: #e5e7eb; border-radius: 99px; overflow: hidden; }
    .fill { height: 100%; width: 0; border-radius: 99px; transition: width 1s ease; }
    .fill.pos { background: linear-gradient(90deg, #34d399, var(--pos)); }
    .fill.neg { background: linear-gradient(90deg, #f87171, var(--neg)); }
    .quote {
      margin-top: 18px;
      padding: 12px 16px;
      background: rgba(255, 255, 255, .7);
      border-radius: 10px;
      font-size: 13px;
      font-style: italic;
      color: var(--muted);
      text-align: left;
      word-break: break-word;
    }
    footer { margin-top: 24px; text-align: center; font-size: 12px; color: #9ca3af; }
    @media (max-width: 480px) {
      .card { padding: 28px 20px; }
      .header h1 { font-size: 23px; }
    }
  </style>
</head>
<body>
  <div class="card">
    <div class="header">
      <div class="icon">💬</div>
      <h1>Review Sentiment Analyzer</h1>
      <p>Paste a review and find out if it's positive or negative.</p>
    </div>

    <form method="POST" action="/" id="form">
      <textarea name="review" placeholder="Type or paste your review here..." required>{{ review or '' }}</textarea>
      <button class="btn" type="submit" id="btn">Analyze Sentiment</button>
    </form>

    {% if error %}
      <div class="error">⚠️ {{ error }}</div>
    {% endif %}

    {% if result %}
      <div class="result {{ result.sentiment }}">
        <div class="emoji">{{ '😊' if result.sentiment == 'positive' else '😞' }}</div>
        <div class="label">{{ result.sentiment }}</div>
        <div class="conf">Confidence score: <strong>{{ result.confidence }}%</strong></div>

        <div class="bars">
          <div class="bar-row">
            <div class="bar-head"><span>👍 Positive</span><span>{{ result.positive }}%</span></div>
            <div class="track"><div class="fill pos" data-w="{{ result.positive }}"></div></div>
          </div>
          <div class="bar-row">
            <div class="bar-head"><span>👎 Negative</span><span>{{ result.negative }}%</span></div>
            <div class="track"><div class="fill neg" data-w="{{ result.negative }}"></div></div>
          </div>
        </div>

        <div class="quote">“{{ review[:300] }}{{ '…' if review|length > 300 else '' }}”</div>
      </div>
    {% endif %}

    <footer>Powered by TF-IDF + Multinomial Naive Bayes</footer>
  </div>

  <script>
    // Animate probability bars
    window.addEventListener('load', function () {
      document.querySelectorAll('.fill').forEach(function (el) {
        setTimeout(function () { el.style.width = el.dataset.w + '%'; }, 100);
      });
      var r = document.querySelector('.result');
      if (r) r.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
    document.getElementById('form').addEventListener('submit', function () {
      var b = document.getElementById('btn');
      b.disabled = true;
      b.textContent = 'Analyzing...';
    });
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    result, error, review = None, None, ""
    if request.method == "POST":
        review = request.form.get("review", "").strip()
        if not review:
            error = "Please enter a review first."
        elif len(review) > 5000:
            error = "Review is too long (max 5000 characters)."
        else:
            result = analyze(review)
    return render_template_string(HTML, result=result, error=error, review=review)


@app.route("/predict", methods=["POST"])
def predict_api():
    """JSON API: POST {"review": "text"} -> sentiment + scores."""
    data = request.get_json(silent=True) or {}
    review = (data.get("review") or "").strip()
    if not review:
        return jsonify({"error": "Field 'review' is required."}), 400
    return jsonify(analyze(review))


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
