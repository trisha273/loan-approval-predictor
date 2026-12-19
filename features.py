import numpy as np

#feature engineering
def add_features(df):
    df = df.copy()
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["LoanToIncome"] = df["LoanAmount"] / df["TotalIncome"].replace(0, np.nan)
    return df