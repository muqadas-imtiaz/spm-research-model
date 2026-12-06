
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from xgboost import XGBClassifier


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("Loading final sprint dataset...")

df = pd.read_csv("data/sprint_dataset_final.csv")

df["Start_Date"] = pd.to_datetime(df["Start_Date"], errors="coerce")
df = df.dropna(subset=["Start_Date", "Delay"])

print("Dataset loaded successfully.")
print("Total records:", len(df))


# ==========================================
# 2. SELECT FEATURES AND TARGET
# ==========================================

features = [
    "Sprint_Duration_Days",
    "Issue_Count",
    "Bug_Count",
    "Story_Count",
    "Task_Count",
    "High_Priority_Count",
    "Issues_With_Story_Points",
    "Total_Story_Points",
    "Story_Point_Coverage"
]

target = "Delay"

X = df[features].copy()
y = df[target].astype(int)

# Ensure all features are numeric
X = X.apply(pd.to_numeric, errors="coerce")

print("\nSelected features:")
for feature in features:
    print("-", feature)

print("\nTarget distribution:")
print(y.value_counts().sort_index())

print("\nTarget percentages:")
print((y.value_counts(normalize=True).sort_index() * 100).round(2))


# ==========================================
# 3. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

print("\nPerforming chronological 80/20 split...")

df = df.sort_values("Start_Date").reset_index(drop=True)

X = df[features].apply(pd.to_numeric, errors="coerce")
y = df[target].astype(int)

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print(
    "Training date range:",
    df["Start_Date"].iloc[0],
    "to",
    df["Start_Date"].iloc[split_index - 1]
)

print(
    "Testing date range:",
    df["Start_Date"].iloc[split_index],
    "to",
    df["Start_Date"].iloc[-1]
)

print("\nTraining target distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting target distribution:")
print(y_test.value_counts().sort_index())

if y_train.nunique() < 2 or y_test.nunique() < 2:
    raise ValueError(
        "Both training and testing datasets must contain both target classes."
    )


# ==========================================
# 4. DEFINE MACHINE LEARNING MODELS
# ==========================================

print("\nPreparing machine learning models...")

# Logistic Regression
logistic_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=42
    ))
])

# Random Forest
random_forest_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

# XGBoost
negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

xgboost_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=negative_count / positive_count,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    ))
])

models = {
    "Logistic Regression": logistic_model,
    "Random Forest": random_forest_model,
    "XGBoost": xgboost_model
}


# ==========================================
# 5. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
prediction_data = pd.DataFrame({
    "Actual_Delay": y_test.reset_index(drop=True)
})

print("\n========== MODEL TRAINING ==========")

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    prediction_data[f"{name}_Prediction"] = predictions
    prediction_data[f"{name}_Probability"] = probabilities

    print(f"\n{name} results:")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nConfusion Matrix:")
    print(cm)

    print("TN:", tn, "| FP:", fp, "| FN:", fn, "| TP:", tp)


# ==========================================
# 6. MAJORITY-CLASS BASELINE
# ==========================================

print("\n========== MAJORITY BASELINE ==========")

majority_class = int(y_train.mode().iloc[0])

baseline_predictions = np.full(
    len(y_test), majority_class
)

baseline_accuracy = accuracy_score(
    y_test, baseline_predictions
)

baseline_precision = precision_score(
    y_test, baseline_predictions, zero_division=0
)

baseline_recall = recall_score(
    y_test, baseline_predictions, zero_division=0
)

baseline_f1 = f1_score(
    y_test, baseline_predictions, zero_division=0
)

baseline_cm = confusion_matrix(
    y_test, baseline_predictions, labels=[0, 1]
)

tn, fp, fn, tp = baseline_cm.ravel()

results.append({
    "Model": "Majority Baseline",
    "Accuracy": baseline_accuracy,
    "Precision": baseline_precision,
    "Recall": baseline_recall,
    "F1_Score": baseline_f1,
    "ROC_AUC": np.nan,
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp
})

print("Majority class predicted:", majority_class)
print("Accuracy:", round(baseline_accuracy, 4))
print("Precision:", round(baseline_precision, 4))
print("Recall:", round(baseline_recall, 4))
print("F1-score:", round(baseline_f1, 4))
print("Confusion Matrix:")
print(baseline_cm)


# ==========================================
# 7. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/model_comparison_results.csv",
    index=False
)

prediction_data.to_csv(
    "results/model_test_predictions.csv",
    index=False
)

print("\n========== FINAL MODEL COMPARISON ==========")

print(
    results_df.round(4).to_string(index=False)
)

print("\nFiles saved successfully:")
print("1. results/model_comparison_results.csv")
print("2. results/model_test_predictions.csv")

print("\nModel training and evaluation completed!")
