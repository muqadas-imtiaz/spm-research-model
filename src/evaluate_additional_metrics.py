
import pandas as pd
import numpy as np

from sklearn.metrics import (
    balanced_accuracy_score,
    matthews_corrcoef,
    average_precision_score,
    confusion_matrix
)

# Load existing test predictions
df = pd.read_csv("results/model_test_predictions.csv")

y_true = df["Actual_Delay"]

models = {
    "Logistic Regression": (
        "Logistic Regression_Prediction",
        "Logistic Regression_Probability"
    ),
    "Random Forest": (
        "Random Forest_Prediction",
        "Random Forest_Probability"
    ),
    "XGBoost": (
        "XGBoost_Prediction",
        "XGBoost_Probability"
    )
}

results = []

for name, (prediction_col, probability_col) in models.items():

    y_pred = df[prediction_col]
    y_prob = df[probability_col]

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    balanced_accuracy = balanced_accuracy_score(
        y_true, y_pred
    )

    mcc = matthews_corrcoef(y_true, y_pred)

    pr_auc = average_precision_score(
        y_true, y_prob
    )

    results.append({
        "Model": name,
        "Balanced_Accuracy": balanced_accuracy,
        "Specificity": specificity,
        "MCC": mcc,
        "PR_AUC": pr_auc
    })


# Majority-class baseline
majority_prediction = np.ones(len(y_true), dtype=int)

tn, fp, fn, tp = confusion_matrix(
    y_true, majority_prediction, labels=[0, 1]
).ravel()

specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

results.append({
    "Model": "Majority Baseline",
    "Balanced_Accuracy": balanced_accuracy_score(
        y_true, majority_prediction
    ),
    "Specificity": specificity,
    "MCC": matthews_corrcoef(
        y_true, majority_prediction
    ),
    "PR_AUC": np.nan
})


results_df = pd.DataFrame(results)

print("\n========== ADDITIONAL EVALUATION METRICS ==========\n")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "results/additional_evaluation_metrics.csv",
    index=False
)

print("\nSaved: results/additional_evaluation_metrics.csv")
