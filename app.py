from math import isfinite
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

from features import add_features # noqa: F401  (the saved models need this file to load)


MODELS = joblib.load(Path(__file__).parent / "models" / "loan_models.joblib")

app = Flask(__name__)

THRESHOLD = 0.5  # probability needed to say "likely approved"

# Dropdown choices as (value sent to Python, text shown on the page)
OPTIONS = {
    "Dependents": ["0", "1", "2", "3+"],
    "Education": ["Graduate", "Not Graduate"],
    "Self_Employed": ["No", "Yes"],
    "Property_Area": ["Urban", "Semiurban", "Rural"],
    "Loan_Amount_Term": ["360", "300", "240", "180", "120", "84", "60", "36", "12"],
    "Credit_History": ["1", "0"],   # 1 = Good, 0 = Poor
    "Model": list(MODELS),
}

# Values shown when the page first opens
DEFAULTS = {
    "Dependents": "1", "Education": "Graduate",
    "Self_Employed": "No", "Property_Area": "Rural",
    "ApplicantIncome": "4583", "CoapplicantIncome": "1508", "LoanAmount": "128",
    "Loan_Amount_Term": "360", "Credit_History": "1", "Model": next(iter(MODELS)),
}

NUMBERS = {"ApplicantIncome": "Applicant income",
    "CoapplicantIncome": "Co-applicant income",
    "LoanAmount": "Loan amount",
}


def validate(form):
    """Return (clean row as a dict, None) or (None, error message)."""
    clean = {}

    for field, choices in OPTIONS.items():
        if form.get(field) not in choices:
            return None, f"Invalid choice for {field.replace('_', ' ')}."
        clean[field] = form[field]

    for field, label in NUMBERS.items():
        try:
            number = float(form.get(field, "").strip())
        except ValueError:
            return None, f"{label} must be a number."
        if not isfinite(number):                      # blocks nan, inf, -inf
            return None, f"{label} must be a real number."
        if number < 0:
            return None, f"{label} cannot be negative."
        clean[field] = number

    if clean["LoanAmount"] == 0:
        return None, "Loan amount must be greater than zero."
    if clean["ApplicantIncome"] + clean["CoapplicantIncome"] == 0:
        return None, "At least one income must be greater than zero."

    clean["Loan_Amount_Term"] = float(clean["Loan_Amount_Term"])
    clean["Credit_History"] = float(clean["Credit_History"])
    return clean, None



@app.route("/", methods=["GET", "POST"])
@app.route("/predict", methods=["GET", "POST"])
def index():
    form = dict(DEFAULTS)
    result = error = None

    if request.method == "POST":
        form = request.form.to_dict()          # keep what the user typed
        clean, error = validate(form)
        if clean:
            model_name = clean.pop("Model")
            probability = MODELS[model_name].predict_proba(pd.DataFrame([clean]))[0][1]
            result = {
                "approved": bool(probability >= THRESHOLD),
                "percent": round(float(probability) * 100),
                "model": model_name,
            }

    status = 400 if error else 200
    return render_template("index.html", form=form, options=OPTIONS, result=result, error=error), status


if __name__ == "__main__":
    app.run(debug=True)