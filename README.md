# Loan Approval Predictor

A machine learning web app that estimates whether a loan application will be approved. It compares two models (logistic regression and a decision tree) and shows the approval probability for any applicant you enter. Built with Python, scikit-learn and Streamlit.

Screenshot of app:-
<img width="777" height="887" alt="image" src="https://github.com/user-attachments/assets/c95bdf28-89ea-475a-9875-da98252505a2" />

What it does

Enter an applicant's details (income, loan amount, term, credit history, and so on), choose a model, and press Predict. The app returns:
whether the loan is likely approved or rejected
the approval probability for the chosen model

Dataset

Loan Prediction Problem Dataset(https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) from Kaggle.

614 loan applications, 13 columns (gender, marital status, dependents, education, income, loan amount, loan term, credit history, property area, and the loan status)
About 69% of applications were approved, so the classes are moderately imbalanced
Several columns contain missing values, which are handled inside the pipeline
The dataset is included in the data/ folder

Approach

Exploration and cleaning: checked missing values, class balance, and how approval relates to credit history and income.
Feature engineering: created TotalIncome (applicant plus co-applicant) and LoanToIncome (loan amount divided by total income).
Preprocessing in a scikit-learn Pipeline: numeric columns are filled with the median and scaled; categorical columns are filled with the most common value and one-hot encoded. All of it is learned from the training data only, which avoids data leakage, and the same pipeline runs at prediction time so the app accepts raw input.
Models:
Logistic regression (with class weights)
Decision tree (depth chosen )
Evaluation: stratified 80/20 train/test split. Because wrongly approving a bad loan is costlier than wrongly rejecting a good one, I looked at recall for rejected loans, not only accuracy.

Project structure
loan-approval-predictor/

├── data/                         # dataset
├── models/
│   └── loan_models.joblib        # saved pipelines (logistic regression + decision tree)
├── Loan Approval Predictor.ipynb # exploration, cleaning, model training and evaluation
├── features.py                   # TotalIncome and LoanToIncome feature creation
├── app1.py                        # Streamlit web app
└── README.md

Tech stack

Python, pandas, NumPy, scikit-learn, joblib, Streamlit, Jupyter Notebook, Git.

Limitations and future work

Small dataset (614 rows), so results are noisy and should not be over-interpreted.
Missing values are filled with simple rules; a better approach could model them.
The threshold is 0.5 by default; it could be tuned to a cost-based target.
Possible next steps: try random forest or gradient boosting, add explanations for each prediction, and compare results with cross-validation across more settings.

Author

Trisha Mallick

Github:https://github.com/trisha273

Linkedin:https://www.linkedin.com/in/trisha-mallick-316784304/
