import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, RocCurveDisplay
)

# STEP 1: LOAD THE DATA

COLUMNS = [
    "checking_account_status", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings_account", "employment_since", "installment_rate_pct",
    "personal_status_sex", "other_debtors_guarantors", "residence_since",
    "property", "age", "other_installment_plans", "housing",
    "num_existing_credits", "job", "num_dependents", "telephone",
    "foreign_worker", "target"
]

df = pd.read_csv("german_credit.csv", header=None, names=COLUMNS)

df["target"] = df["target"].map({1: 0, 2: 1})

# STEP 2: CLEAN / TRANSLATE CODED CATEGORICAL VALUES

checking_map = {"A11": "< 0 DM", "A12": "0-200 DM", "A13": ">= 200 DM", "A14": "no checking account"}
credit_history_map = {
    "A30": "no credits taken", "A31": "all credits paid duly",
    "A32": "existing credits paid duly", "A33": "delay in past payments",
    "A34": "critical account/other credits"
}
savings_map = {
    "A61": "< 100 DM", "A62": "100-500 DM", "A63": "500-1000 DM",
    "A64": ">= 1000 DM", "A65": "unknown/none"
}
employment_map = {
    "A71": "unemployed", "A72": "< 1 year", "A73": "1-4 years",
    "A74": "4-7 years", "A75": ">= 7 years"
}
housing_map = {"A151": "rent", "A152": "own", "A153": "for free"}

df["checking_account_status"] = df["checking_account_status"].map(checking_map)
df["credit_history"] = df["credit_history"].map(credit_history_map)
df["savings_account"] = df["savings_account"].map(savings_map)
df["employment_since"] = df["employment_since"].map(employment_map)
df["housing"] = df["housing"].map(housing_map)

print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Target balance:\n", df["target"].value_counts(normalize=True))


# STEP 3: FEATURE ENGINEERING (create smarter derived columns)

df["credit_amount_per_month"] = df["credit_amount"] / df["duration_months"]
df["age_group"] = pd.cut(df["age"], bins=[0, 25, 35, 45, 55, 100],
                          labels=["<=25", "26-35", "36-45", "46-55", "55+"])
df["long_duration_flag"] = (df["duration_months"] > 24).astype(int)
df["high_installment_flag"] = (df["installment_rate_pct"] >= 4).astype(int)
df["no_checking_account"] = (df["checking_account_status"] == "no checking account").astype(int)


# STEP 4: ENCODING (turn categorical text into numeric columns)

target = df["target"]
features = df.drop(columns=["target"])

categorical_cols = features.select_dtypes(include=["object", "category"]).columns.tolist()
numeric_cols = features.select_dtypes(include=[np.number]).columns.tolist()

features_encoded = pd.get_dummies(features, columns=categorical_cols, drop_first=True)


# STEP 5 & 6: SCALING + TRAIN/TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    features_encoded, target, test_size=0.2, random_state=42, stratify=target
)

scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")


# STEP 7: TRAIN MODELS

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42),
}

results = []
fig, ax = plt.subplots(figsize=(7, 6))

for name, model in models.items():
    # Logistic Regression needs scaled data; tree models don't require it
    Xtr = X_train_scaled if name == "Logistic Regression" else X_train
    Xte = X_test_scaled if name == "Logistic Regression" else X_test

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    
    # STEP 8: EVALUATE
    
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    results.append({
        "Model": name, "Precision": round(precision, 3), "Recall": round(recall, 3),
        "F1-Score": round(f1, 3), "ROC-AUC": round(roc_auc, 3)
    })

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["Good Credit", "Bad Credit"]))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    RocCurveDisplay.from_predictions(y_test, y_proba, name=name, ax=ax)

ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
ax.set_title("ROC Curves - Credit Scoring Models")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=120)
plt.show()

results_df = pd.DataFrame(results)
print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))


# STEP 9: FEATURE IMPORTANCE (Random Forest)

rf_model = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=X_train.columns).sort_values(ascending=False).head(15)

plt.figure(figsize=(8, 6))
importances[::-1].plot(kind="barh", color="steelblue")
plt.title("Top 15 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.show()

print("\nTop 10 most important features:\n", importances.head(10))