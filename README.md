# Loan Approval Predictor

- A machine learning web app that estimates whether a loan application will be approved
- Compares two models: logistic regression and a decision tree
- Shows the approval probability for any applicant you enter
- Built with Python, scikit-learn and Streamlit

## Screenshot

<img width="777" height="887" alt="Loan Approval Predictor app screenshot" src="https://github.com/user-attachments/assets/c95bdf28-89ea-475a-9875-da98252505a2" />

## Why This Project

- Banks review thousands of loan applications, and each wrong decision costs money
- Approving a loan that defaults is expensive
- Rejecting a good customer loses business
- Shows how a model can give a quick, data-based first estimate
- Shows how to judge a model fairly when the data is imbalanced

## What It Does

- Takes an applicant's details (income, loan amount, term, credit history, and so on)
- Lets you choose a model and press **Predict**
- Returns whether the loan is likely to be approved or rejected
- Returns the approval probability for the chosen model

## Dataset

- [Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) from Kaggle
- 614 loan applications with 13 columns, including gender, marital status, dependents, education, income, loan amount, loan term, credit history, property area and loan status
- About 69% of applications were approved, so the classes are moderately imbalanced
- Several columns contain missing values, which are handled inside the pipeline
- Included in the `data/` folder

## Approach

- **Exploration and cleaning:** checked missing values, class balance, and how approval relates to credit history and income
- **Feature engineering:**
  - `TotalIncome`: applicant income plus co-applicant income
  - `LoanToIncome`: loan amount divided by total income
- **Preprocessing (scikit-learn Pipeline):**
  - Numeric columns are filled with the median and scaled
  - Categorical columns are filled with the most common value and one-hot encoded
  - Everything is learned from the training data only, which avoids data leakage
  - The same pipeline runs at prediction time, so the app accepts raw input
- **Models:** logistic regression and decision tree
- **Evaluation:**
  - Stratified 80/20 train/test split
  - Looked at recall for rejected loans, not only accuracy, because wrongly approving a bad loan is costlier than wrongly rejecting a good one

## Results

- Evaluated on a held-out test set of 123 applicants (20% of the data)

| Model | Accuracy | Recall (rejected) | Recall (approved) |
|---|---|---|---|
| Logistic regression | 0.86 | 0.58 (22 of 38) | 0.99 (84 of 85) |
| Decision tree | 0.85 | 0.61 (23 of 38) | 0.95 (81 of 85) |

## Fairness and Responsible Use

- Gender and marital status are used as inputs because they are in the dataset
- In a real lending system these raise fairness and legal concerns, and should be removed
- Loan decisions can reflect unfair patterns in historical data
- This is a learning exercise and must not be used to make real lending decisions

## Project Structure

```
loan-approval-predictor/
├── data/                          # dataset
├── models/
│   └── loan_models.joblib         # saved pipelines (logistic regression + decision tree)
├── Loan Approval Predictor.ipynb  # exploration, cleaning, training and evaluation
├── features.py                    # TotalIncome and LoanToIncome feature creation
├── app1.py                        # Streamlit web app
└── README.md
```

## Tech Stack

- Python, pandas, NumPy
- scikit-learn, joblib
- Streamlit
- Jupyter Notebook, Git

## Challenges and What I Learned

- **Imbalanced classes:** accuracy alone hid how many rejected cases the model approved, so I compared recall for each class
- **Missing values and data leakage:** moving all cleaning into a Pipeline kept test data separate from training and let the app accept raw form input
- **Notebook to app:** saving the full pipeline, not only the model, was the key to connecting the two

## Limitations and Future Work

- The dataset is small (614 rows), so results are noisy and should not be over-interpreted
- Missing values are filled with simple rules; a better approach could model them
- The threshold is 0.5 by default and could be tuned to a cost-based target
- Next steps:
  - Try random forest or gradient boosting
  - Add explanations for each prediction
  - Compare results with cross-validation across more settings

## Author

- **Trisha Mallick**
- [GitHub](https://github.com/trisha273)
- [LinkedIn](https://www.linkedin.com/in/trisha-mallick-316784304/)
