
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix
)

from xgboost import XGBClassifier


# ==========================================
# 1. LOAD DATA
# ==========================================

print("Loading dataset...")

df = pd.read_csv("data/sprint_dataset_final.csv")

df["Start_Date"] = pd.to_datetime(
    df["Start_Date"], errors="coerce"
)

df = df.dropna(
    subset=["Start_Date", "Delay"]
)

df = df.sort_values(
    "Start_Date"
).reset_index(drop=True)


# ==========================================
# 2. DEFINE FEATURES
# ==========================================

all_features = [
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

reduced_features = [
    feature for feature in all_features
    if feature != "Sprint_Duration_Days"
]

y = df["Delay"].astype(int)

split_index = int(len(df) * 0.80)

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training records:", split_index)
print("Testing records:", len(df) - split_index)


# ==========================================
# 3. FUNCTION TO TRAIN AND EVALUATE
# ==========================================

def evaluate_model(features, model_name):

    X = df[features].apply(
        pd.to_numeric, errors="coerce"
    )

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    model = XGBClassifier(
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
    )

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp)

    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1_Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            y_test, probabilities
        ),
        "PR_AUC": average_precision_score(
            y_test, probabilities
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "Specificity": specificity,
        "MCC": matthews_corrcoef(
            y_test, predictions
        )
    }


# ==========================================
# 4. RUN BOTH EXPERIMENTS
# ==========================================

print("\n========== FEATURE ABLATION ==========")

result_all = evaluate_model(
    all_features,
    "XGBoost - All Features"
)

result_without_duration = evaluate_model(
    reduced_features,
    "XGBoost - Without Sprint Duration"
)

results = pd.DataFrame([
    result_all,
    result_without_duration
])

print("\n========== ABLATION RESULTS ==========")

print(
    results.round(4).to_string(index=False)
)

results.to_csv(
    "results/feature_ablation_results.csv",
    index=False
)

print("\nSaved: results/feature_ablation_results.csv")
print("\nFeature ablation experiment completed.")
