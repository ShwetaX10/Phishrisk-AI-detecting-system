from flask import Flask, render_template, request
import joblib
import pandas as pd
from content_check import scan_page
from reputation import assess, adjust
from calibrate import calibrate
from rules import norm_url, rule_check, signals
from features import extract_features

app = Flask(__name__)

# Load the model once when the app starts
bundle = joblib.load('models/phishrisk_final_bundle_v12.joblib')

@app.route('/')
def home():
    return render_template('index.html', result=None, error=None, scan=False)

@app.route('/predict', methods=['POST'])
def predict():
    typed = request.form.get('url', '').strip()
    scan = request.form.get('scan') == '1'
    if not typed:
        return render_template('index.html', result=None, error="Please enter a URL", scan=scan)
    url = norm_url(typed)
    rule = rule_check(url)
    content_note = None
    if rule:
        prob = 0.95
        why = "Rule triggered: " + rule
    else:
        features = extract_features(url)
        row = pd.DataFrame([features])[bundle["feature_columns"]]
        raw = float(bundle["model"].predict_proba(row)[:, 1][0])
        prob = calibrate(raw)
        rep = assess(url)
        prob, rep_notes = adjust(prob, rep)
        if scan:
            page = scan_page(url)
            if not page["ok"]:
                content_note = "page scan skipped (" + page["note"] + ")"
            else:
                found = "; ".join(label for label, _ in page["signals"]) or "nothing suspicious found"
                content_note = f"{found} (content score {page['score']})"
                if page["note"]: content_note += " - " + page["note"]
                if rep["rank"] and not rep["shared_host"]:
                    content_note += " [not used: established site]"
                elif page["score"] >= 5: prob = max(prob, 0.90)
                elif page["score"] >= 3: prob = max(prob, 0.58)
        notes = signals(features) + rep_notes
        why = "Signals noticed: " + "; ".join(notes) if notes else "No obvious suspicious signals"
    pct = round(prob * 100, 2)
    prediction = "PHISHING" if pct >= 50 else "LEGITIMATE"
    level = "Low risk" if pct < 25 else ("Suspicious: check manually" if pct < 50 else "High risk")
    result = {"url": typed, "prediction": prediction, "probability": pct, "level": level, "why": why, "content": content_note}
    return render_template('index.html', result=result, error=None, scan=scan)
if __name__ == '__main__':
    from waitress import serve
    print("Starting server on http://127.0.0.1:5001")
    serve(app, host='127.0.0.1', port=5001)