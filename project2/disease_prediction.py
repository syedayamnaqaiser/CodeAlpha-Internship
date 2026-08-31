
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
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree_function", "age", "outcome"
]

df = pd.read_csv("diabetes.csv", header=None, names=COLUMNS)

print("Shape:", df.shape)
print("Outcome balance:\n", df["outcome"].value_counts(normalize=True))


# STEP 2: FIX DISGUISED MISSING VALUES

cols_with_fake_zeros = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]

print("\nZero counts (before fixing) in medically-impossible columns:")
print((df[cols_with_fake_zeros] == 0).sum())

for col in cols_with_fake_zeros:
    median_value = df.loc[df[col] != 0, col].median()  # median computed excluding the fake zeros
    df[col] = df[col].replace(0, median_value)

print("\nZero counts (after fixing):")
print((df[cols_with_fake_zeros] == 0).sum())


# STEP 3: FEATURE ENGINEERING

df["bmi_category"] = pd.cut(df["bmi"], bins=[0, 18.5, 25, 30, 100],
                             labels=["underweight", "normal", "overweight", "obese"])
df["age_group"] = pd.cut(df["age"], bins=[0, 30, 45, 60, 100],
                          labels=["<=30", "31-45", "46-60", "60+"])
df["high_glucose_flag"] = (df["glucose"] > 140).astype(int)  # 140+ is a common prediabetes/diabetes threshold
df["glucose_bmi_interaction"] = df["glucose"] * df["bmi"] / 1000  # combined risk signal


# STEP 4: ENCODING

target = df["outcome"]
features = df.drop(columns=["outcome"])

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
    print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    RocCurveDisplay.from_predictions(y_test, y_proba, name=name, ax=ax)

ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
ax.set_title("ROC Curves - Diabetes Prediction Models")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curves_diabetes.png", dpi=120)
plt.show()

results_df = pd.DataFrame(results)
print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))


# STEP 9: FEATURE IMPORTANCE (Random Forest)

rf_model = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=X_train.columns).sort_values(ascending=False).head(15)

plt.figure(figsize=(8, 6))
importances[::-1].plot(kind="barh", color="steelblue")
plt.title("Top 15 Feature Importances (Random Forest) - Diabetes Prediction")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance_diabetes.png", dpi=120)
plt.show()

print("\nTop 10 most important features:\n", importances.head(10))