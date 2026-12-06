
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier


# ==========================================
# 1. LOAD DATA
# ==========================================

print("Loading dataset...")

df = pd.read_csv("data/sprint_dataset_final.csv")

df["Start_Date"] = pd.to_datetime(
    df["Start_Date"], errors="coerce"
)

df = df.dropna(subset=["Start_Date", "Delay"])
df = df.sort_values("Start_Date").reset_index(drop=True)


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

X = df[features].apply(pd.to_numeric, errors="coerce")
y = df["Delay"].astype(int)


# ==========================================
# 3. SAME CHRONOLOGICAL SPLIT
# ==========================================

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 4. IMPUTE MISSING VALUES
# ==========================================

print("\nHandling missing values...")

imputer = SimpleImputer(strategy="median")

X_train_imputed = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=features,
    index=X_train.index
)

X_test_imputed = pd.DataFrame(
    imputer.transform(X_test),
    columns=features,
    index=X_test.index
)


# ==========================================
# 5. TRAIN XGBOOST
# ==========================================

print("\nTraining XGBoost model...")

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

model.fit(X_train_imputed, y_train)

print("XGBoost training completed.")


# ==========================================
# 6. CALCULATE SHAP VALUES
# ==========================================

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test_imputed)

# Support different SHAP output formats
if isinstance(shap_values, list):
    shap_values = shap_values[1]

if len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, 1]

print("SHAP values calculated successfully.")


# ==========================================
# 7. GENERATE SUMMARY PLOT
# ==========================================

print("\nGenerating SHAP summary plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    X_test_imputed,
    show=False
)

plt.tight_layout()
plt.savefig(
    "results/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 8. GENERATE FEATURE IMPORTANCE PLOT
# ==========================================

mean_shap = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": features,
    "Mean_Absolute_SHAP": mean_shap
})

importance_df = importance_df.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

importance_df.to_csv(
    "results/shap_feature_importance.csv",
    index=False
)

print("\n========== SHAP FEATURE IMPORTANCE ==========")
print(importance_df.round(5).to_string(index=False))

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Mean_Absolute_SHAP"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Features")
plt.title("XGBoost SHAP Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "results/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 9. SAVE COMPLETE SHAP VALUES
# ==========================================

shap_df = pd.DataFrame(
    shap_values,
    columns=features
)

shap_df.to_csv(
    "results/shap_test_values.csv",
    index=False
)

print("\nSHAP analysis completed successfully.")

print("\nGenerated files:")
print("1. results/shap_summary.png")
print("2. results/shap_feature_importance.png")
print("3. results/shap_feature_importance.csv")
print("4. results/shap_test_values.csv")
