# train_diabetes.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

CSV_PATH = "diabetes.csv"  # put the CSV here
MODEL_PATH = "diabetes_model.pkl"

def load_and_clean(path):
    df = pd.read_csv(path)
    # Columns where zeros mean “missing” in this dataset:
    zero_as_nan = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
    for c in zero_as_nan:
        df[c] = df[c].replace(0, np.nan)
    return df

def main():
    df = load_and_clean(CSV_PATH)
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    num_cols = X.columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols)
    ])

    clf = Pipeline([
        ("pre", pre),
        ("lr", LogisticRegression(max_iter=1000))
    ])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    clf.fit(X_tr, y_tr)
    y_prob = clf.predict_proba(X_te)[:,1]
    y_pred = (y_prob >= 0.5).astype(int)

    print("AUC:", roc_auc_score(y_te, y_prob))
    print("Confusion matrix:\n", confusion_matrix(y_te, y_pred))
    print("Report:\n", classification_report(y_te, y_pred, digits=3))

    joblib.dump({"model": clf, "feature_names": num_cols}, MODEL_PATH)
    print(f"Saved model → {MODEL_PATH}")

if __name__ == "__main__":
    main()
