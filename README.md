# Smart Lender

Machine-learning-powered loan approval prediction — a Flask web app that scores
applicant creditworthiness in real time using a trained XGBoost classifier
(benchmarked against Decision Tree, Random Forest, and KNN).

## Project structure

```
smart_lender/
├── app.py                  # Flask backend (Epic 5)
├── train_model.py          # Full ML pipeline (Epics 2-4): EDA, preprocessing, training, evaluation
├── requirements.txt
├── Procfile                 # gunicorn entrypoint for IBM Cloud / Heroku-style deployment
├── runtime.txt
├── data/
│   ├── generate_dataset.py # Synthetic dataset generator (Epic 1)
│   └── loan_data.csv       # Applicant dataset
├── models/                  # Saved model artifacts (created by train_model.py)
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   ├── target_encoder.pkl
│   ├── feature_cols.pkl
│   ├── numeric_cols.pkl
│   └── metadata.json
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── eda/                 # Generated charts (univariate, bivariate, multivariate, comparison)
└── templates/
    ├── base.html
    ├── index.html           # Application form + live prediction
    ├── result.html          # Server-rendered verdict (non-JS fallback)
    ├── dashboard.html        # "Ledger Book" of recent predictions
    └── about.html            # Architecture, epics, ER entities, tech stack
```

## Setup

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Re)train the models — this regenerates everything in /models and /static/eda
python train_model.py

# 4. Run the app
python app.py
```

Then open **http://localhost:5000** in your browser.

To regenerate the dataset itself first (optional — a dataset is already included):

```bash
cd data
python generate_dataset.py
```

## How it works

1. **Data Collection & Architecture** — `data/generate_dataset.py` produces a
   realistic applicant dataset (`loan_data.csv`) mirroring the classic
   Gender/Married/Education/Income/Credit-History/Property-Area schema.
2. **Visualization & Analysis** — `train_model.py` runs univariate, bivariate,
   and multivariate analysis, saving charts to `static/eda/`.
3. **Pre-processing** — missing-value handling, label encoding, SMOTE class
   balancing, feature scaling, and an 80/20 train/test split.
4. **Model Building** — Decision Tree, Random Forest, KNN, and XGBoost are all
   trained and evaluated; XGBoost is saved as the production model.
5. **Application** — `app.py` loads the saved model/scaler/encoders and serves
   a Flask web app with a live prediction form, a results view, a prediction
   ledger/dashboard, and an "About" page documenting the architecture.

## API

| Route            | Method | Description                                   |
|-------------------|--------|------------------------------------------------|
| `/`               | GET    | Home page with the application form            |
| `/predict`        | POST   | Accepts JSON or form data, returns a prediction |
| `/dashboard`      | GET    | Recent predictions (session-based, in-memory)  |
| `/about`          | GET    | Architecture, epics, ER entities, tech stack   |
| `/api/health`     | GET    | Health check                                    |
| `/api/metadata`   | GET    | Model metadata / comparison metrics            |

Example `/predict` request body:

```json
{
  "applicant_name": "Jordan Reyes",
  "gender": "Male",
  "married": "Yes",
  "dependents": "1",
  "education": "Graduate",
  "self_employed": "No",
  "applicant_income": 5800,
  "coapplicant_income": 1500,
  "loan_amount": 150,
  "loan_term": 360,
  "credit_history": 1,
  "property_area": "Semiurban"
}
```

## Deployment

The `Procfile` and `runtime.txt` are set up for IBM Cloud Foundry / Heroku-style
buildpacks. For IBM Cloud specifically:

```bash
ibmcloud cf push smart-lender -b python_buildpack
```

Make sure `models/` (the trained artifacts) are included in your deployment —
they are committed to the repository so no training step is required at
deploy time.

## Disclaimer

This is a demonstration project. Predictions are model estimates for
educational purposes and do not constitute a real lending decision.
