from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


import features  

THRESHOLD = 0.5  # probability needed to say "likely approved"

st.set_page_config(page_title="Loan Approval Predictor")


@st.cache_resource
def load_models():
    return joblib.load(Path(__file__).parent / "models" / "loan_models.joblib")


models = load_models()

st.title("🏦 Loan Approval Predictor")
st.write("Enter the applicant's details to estimate whether the loan will be approved.")

st.subheader("Applicant")
col1, col2 = st.columns(2)
dependents = col1.selectbox("Dependents", ["0", "1", "2", "3+"], index=1)
education = col2.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = col1.selectbox("Self employed", ["No", "Yes"])
property_area = col2.selectbox("Property area", ["Rural", "Semiurban", "Urban"])

st.subheader("Loan")
col3, col4 = st.columns(2)
applicant_income = col3.number_input("Applicant income (monthly)", min_value=0.0, value=4583.0)
coapplicant_income = col4.number_input("Co-applicant income (monthly)", min_value=0.0, value=1508.0)
loan_amount = col3.number_input("Loan amount (in thousands)", min_value=0.0, value=128.0)
loan_term = col4.selectbox("Loan term (months)", [360, 480, 300, 240, 180, 120, 84, 60, 36, 12])
credit_history = col3.selectbox("Credit history", [1, 0],
                                format_func=lambda x: "Good (1)" if x == 1 else "Poor (0)")
model_name = col4.selectbox("Model", list(models))

probability = None
if st.button("Predict", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "Property_Area": property_area,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": float(loan_term),
        "Credit_History": float(credit_history),
    }])

    probability = models[model_name].predict_proba(row)[0][1]
    percentage = round(probability * 100)

    st.subheader("Prediction Result")
    st.metric("Approval Probability", f"{percentage}%")

    # Dynamic colour bar
    bar_color = "#16A34A" if probability >= THRESHOLD else "#DC2626"

    components.html(
        f"""
        <div style="
            width: 100%;
            background-color: #e5e7eb;
            border-radius: 20px;
            height: 18px;
            overflow: hidden;
        ">
            <div style="
                width: {percentage}%;
                background-color: {bar_color};
                height: 18px;
                border-radius: 20px;
            "></div>
        </div>
        """,
        height=25
    )

    if probability >= THRESHOLD:
        st.success(f"Likely Approved ({model_name})")
    else:
        st.error(f"Likely Not Approved ({model_name})")


st.divider()

st.header("📖 Understanding Your Loan Prediction")

with st.expander("1. What Does This Web App Do?"):
    st.write(
        "This web application predicts the likelihood of a loan being approved "
        "based on the applicant's financial and personal information. "
        "The application processes the entered information " 
        "using Machine Learning models and provides a prediction indicating " 
        "whether the loan is likely to be Approved or Not Approved by displaying the Approval Probability."
        "The application uses Logistic Regression and Decision Tree algorithms " 
        "to demonstrate how machine learning can be applied to loan approval prediction. "
    )

with st.expander("2. What is Approval Probability?"):
    st.write(
        "Approval probability represents the likelihood of loan approval "
        "predicted by the machine learning model. For example, 85% means "
        "the model estimates an 85% probability of approval."
    )

with st.expander("3. Why is Credit History Important?"):
    st.write(
        "Credit history indicates the applicant's previous repayment "
        "behaviour. A good credit history generally contributes positively "
        "to loan eligibility predictions."
    )

with st.expander("4. How does Applicant Income affect the result?"):
    st.write(
        "Applicant income and co-applicant income help the model estimate "
        "the applicant's financial capacity to repay the loan."
    )

with st.expander("5. What is Logistic Regression?"):
    st.write(
        "Logistic Regression is a supervised machine learning algorithm "
        "used for classification. It estimates the probability of loan "
        "approval based on the input features."
    )

with st.expander("6. What is Decision Tree?"):
    st.write(
        "Decision Tree is a supervised machine learning algorithm that "
        "uses a tree-like structure of decisions to classify loan "
        "applications as likely approved or not approved."
    )

with st.expander("7. Is this an actual bank decision?"):
    st.write(
        "No. This project is developed for educational purposes. "
        "The prediction is based on a trained machine learning model "
        "and does not guarantee actual bank loan approval."
    )