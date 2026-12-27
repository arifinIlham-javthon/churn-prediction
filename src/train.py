from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

# -- 1. LOAD DATA --
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(DATA_PATH)

# Bersihkan TotalCharge
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Drop customerID
df = df.drop(columns=["customerID"])

# Encode target
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

# -- 2. PISAH FITUR & TARGET --
X = df.drop(columns=["Churn"])
y = df["Churn"]

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
categorical_features = [c for c in X.columns if c not in numeric_features]

# -- 3. PREPROCESSOR --
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# -- 4. SPLIT DATA --
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -- 5. MODEL: LOGISTIC REGRESSION --
logreg_pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])
logreg_pipe.fit(X_train, y_train)
y_pred_log = logreg_pipe.predict(X_test)

print("=== LOGISTIC REGRESSION ===")
print(classification_report(y_test, y_pred_log))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_log))

# -- 6. MODEL: SVM (RBF) --
svm_pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", SVC(kernel="rbf", class_weight="balanced"))
])
svm_pipe.fit(X_train, y_train)
y_pred_svm = svm_pipe.predict(X_test)

print("\n=== SVM (RBF) ===")
print(classification_report(y_test, y_pred_svm))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_svm))

# -- 7. CROSS-VALIDATION (RECALL kelas 1) --
scores_log = cross_val_score(logreg_pipe, X_train, y_train, cv=5, scoring="recall")
scores_svm = cross_val_score(svm_pipe, X_train, y_train, cv=5, scoring="recall")

print("\n=== CROSS-VALIDATION (Recall) ===")
print("LogReg recall tiap fold:", scores_log)
print("LogReg rata-rata recall:", scores_log.mean())
print("SVM recall tiap fold:", scores_svm)
print("SVM rata-rata recall:", scores_svm.mean())


import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_log, ax=ax)
ax.set_title("Confusion Matrix - Logistic Regression")
plt.savefig(BASE_DIR / "assets" / "confusion_matrix_logreg.png", bbox_inches="tight")
plt.close()

fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_svm, ax=ax)
ax.set_title("Confusion Matrix - SVM (RBF)")
plt.savefig(BASE_DIR / "assets" / "confusion_matrix_svm.png", bbox_inches="tight")
plt.close()