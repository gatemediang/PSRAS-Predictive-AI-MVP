# Probation services risk assessment system(“JusticeAI Rehab & Risk MVP)
An AI-driven decision-support system that combines risk assessment models and personalised rehabilitation recommender systems to assist probation officers, judges, and rehabilitation teams.
This lightweight AI MVP estimates the probability of reoffending within 12 months to support personalised rehabilitation and risk assessment strategies. Built with scikit-learn/XGBoost pipelines and a Streamlit UI for rapid evaluation.

- Demo UI (local): http://localhost:8501
- Entry point: `app_streamlit.py`
- Training script: `train_model.py`
- Model artifacts: `models/`

## Features
- Predictive risk scoring with configurable decision threshold
- Transparent, per‑person explanations using SHAP
- Simple, interpretable feature engineering (e.g., release recency buckets)
- Handles class imbalance and selects an operating threshold to maximize F1
- Basic fairness signals (group‑wise FPR/FNR) for governance review

## Project structure
```
.
├─ app_streamlit.py        # Streamlit front end
├─ train_model.py          # End‑to‑end training and artifact generation
├─ requirements.txt        # Python dependencies
├─ models/                 # Saved pipelines, thresholds, SHAP outputs
│  ├─ final_pipeline.joblib
│  ├─ preprocessor.joblib
│  ├─ shap_explainer.joblib
│  ├─ threshold.json
│  └─ shap_summary.png
├─ utils/
│  └─ encoders.py          # Version‑safe OneHotEncoder helper
└─ README.md
```

## Tech stack
- Python, pandas, numpy, scipy
- scikit‑learn (Pipeline, ColumnTransformer, Logistic Regression, Random Forest)
- XGBoost (tabular performance, imbalance handling)
- SHAP (explainability) + matplotlib/seaborn (visuals)
- joblib (artifact persistence), Streamlit (UI)
- pytest (sanity tests)

## Getting started
1) Create/activate a virtual environment (optional but recommended)
2) Install dependencies
3) Train the model
4) Run the app

On Windows PowerShell:
```powershell
# from project root
& .\legvenv\Scripts\Activate.ps1  # if you already have a venv
pip install -r requirements.txt
python train_model.py
python -m streamlit run app_streamlit.py
```
Then open: http://localhost:8501

## How it works (short)
- Data is preprocessed (imputation, scaling, one‑hot encoding) and multiple models are trained (LogReg/RF/XGB).
- The best model by ROC AUC is selected; a recommended decision threshold is learned on validation data to maximize F1.
- Artifacts are saved in `models/`. The app loads the final pipeline, computes a probability, applies the threshold, and shows a SHAP waterfall plot explaining each decision.

## Deployment
- Streamlit Cloud: push this repo (with `app_streamlit.py` and `requirements.txt`) and deploy. Set the main file to `app_streamlit.py`.
- Azure (future‑ready): containerize or deploy to Azure App Service/Container Apps. Store artifacts in Blob Storage/Key Vault, enable Application Insights, and wire CI/CD.

## Tests
Run basic tests (if present):
```powershell
pytest -q
```

## License
MIT License. See below.

```
MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
