# PhishRisk

Machine-learning URL phishing detector (college project, Sree Chitra Thirunal College of Engineering).

A Random Forest classifier on 17 lexical URL features, combined with:
- homograph and typosquat rules,
- Platt-calibrated probabilities,
- reputation signals (Tranco top-100k rank, domain age via RDAP),
- an optional page-content scan.

It runs as a Flask + Waitress web app on the local machine and returns a verdict,
a risk level and the reasons behind it.

## Files
- `app.py`, `features.py`, `rules.py`, `calibrate.py`: the web app and detection logic
- `reputation.py`: Tranco rank, domain age and score adjustment
- `content_check.py`: optional page scan (HTML only, scripts never run)
- `build_tranco.py`: builds the Tranco top-100k file used for rank lookup
- `calibration_cell_fresh_data.py`, `colab_eda_cell.py`, `colab_model_plots_cell.py`: Google Colab cells for calibration, EDA and plots
- `templates/`: HTML interface

## Run
    pip install flask waitress scikit-learn joblib numpy pandas
    python app.py

Then open http://127.0.0.1:5001
