
import pandas as pd

print("Loading datasets...")

issues = pd.read_csv(
    "data/raw/all_issues.tsv",
    sep="\t",
    low_memory=False
)

sprints = pd.read_csv("data/raw/sprints.csv")

changes = pd.read_csv(
    "data/raw/changelog.tsv",
    sep="\t",
    low_memory=False
)

# =====================================================
# 1. CONVERT DATA TYPES
# =====================================================

print("Converting dates and numeric values...")

for col in ["Creation_Date", "Estimation_Date"]:
    issues[col] = pd.to_datetime(
        issues[col], errors="coerce"
    )

for col in ["Start_Date", "End_Date", "Complete_Date"]:
    sprints[col] = pd.to_datetime(
        sprints[col], errors="coerce"
    )

changes["Creation_Date"] = pd.to_datetime(
    changes["Creation_Date"], errors="coerce"
)

issues["Story_Point"] = pd.to_numeric(
    issues["Story_Point"], errors="coerce"
)

# =====================================================
# 2. SELECT CLOSED SPRINTS WITH VALID DATES
# =====================================================

sprints = sprints[
    (sprints["Sprint_State"] == "CLOSED") &
    sprints["Start_Date"].notna() &
    sprints["End_Date"].notna() &
    sprints["Complete_Date"].notna()
].copy()

# Target: late sprint closure
sprints["Delay"] = (
    sprints["Complete_Date"] > sprints["End_Date"]
).astype(int)

# Planned sprint duration
sprints["Sprint_Duration_Days"] = (
    sprints["End_Date"] - sprints["Start_Date"]
).dt.total_seconds() / 86400

print("\nClosed sprints with valid dates:", len(sprints))

# =====================================================
# 3. FILTER SPRINT DURATION
# =====================================================

before_duration_filter = len(sprints)

sprints = sprints[
    (sprints["Sprint_Duration_Days"] >= 3) &
    (sprints["Sprint_Duration_Days"] <= 30)
].copy()

print("\n========== SPRINT DURATION FILTER ==========")
print("Before filtering:", before_duration_filter)
print("After filtering:", len(sprints))
print("Excluded:", before_duration_filter - len(sprints))

# =====================================================
# 4. SELECT SPRINT-ASSIGNED ISSUES
# =====================================================

issues = issues.dropna(
    subset=["Sprint_ID"]
).copy()

issues["Sprint_ID"] = issues["Sprint_ID"].astype(int)

data = issues.merge(
    sprints[["Sprint_ID", "Start_Date"]],
    on="Sprint_ID",
    how="inner"
)

# Only issues created on or before sprint start
data = data[
    data["Creation_Date"].notna() &
    (data["Creation_Date"] <= data["Start_Date"])
].copy()

print("\nIssues created by sprint start:", len(data))

# =====================================================
# 5. RECONSTRUCT STORY POINTS AT SPRINT START
# =====================================================

print("\nReconstructing historical story points...")

history = changes[
    changes["Field"].astype(str).str.strip().str.lower()
    == "story points"
].copy()

history = history.dropna(
    subset=["Issue_ID", "Creation_Date"]
)

history["Issue_ID"] = pd.to_numeric(
    history["Issue_ID"], errors="coerce"
)

history = history.dropna(
    subset=["Issue_ID"]
)

history["Issue_ID"] = history["Issue_ID"].astype(int)

history["To_Value"] = pd.to_numeric(
    history["To_String"], errors="coerce"
)

history_groups = {
    issue_id: group.sort_values("Creation_Date")
    for issue_id, group in history.groupby("Issue_ID")
}


def valid_point(value):
    if pd.isna(value):
        return False

    return 0 <= value <= 100


def get_start_point(row):

    issue_id = int(row["ID"])

    group = history_groups.get(issue_id)

    # Case 1: Historical records exist
    if group is not None:

        before = group[
            group["Creation_Date"] <= row["Start_Date"]
        ]

        # Use the latest historical value before sprint start
        if len(before) > 0:

            value = before.iloc[-1]["To_Value"]

            if valid_point(value):
                return value, "historical_before_start"

            return None, "invalid_historical_value"

        # History exists, but all changes occurred after start
        return None, "post_start_history_only"

    # Case 2: No history exists.
    # Use current estimate only if it was recorded by sprint start.
    if (
        pd.notna(row["Estimation_Date"]) and
        row["Estimation_Date"] <= row["Start_Date"]
    ):

        value = row["Story_Point"]

        if valid_point(value):
            return value, "estimated_before_start_no_history"

        if pd.notna(value):
            return None, "invalid_current_estimate"

    return None, "not_reconstructable"


point_results = data.apply(
    get_start_point,
    axis=1
)

point_results = pd.DataFrame(
    point_results.tolist(),
    index=data.index,
    columns=["Start_Story_Point", "Point_Source"]
)

data[["Start_Story_Point", "Point_Source"]] = point_results

data["Start_Story_Point"] = pd.to_numeric(
    data["Start_Story_Point"],
    errors="coerce"
)

print("\n========== STORY POINT SOURCE COUNTS ==========")
print(data["Point_Source"].value_counts())

print("\nValid reconstructed story points:",
      data["Start_Story_Point"].notna().sum())

# =====================================================
# 6. CREATE ISSUE-LEVEL FEATURES
# =====================================================

data["Has_Story_Point"] = (
    data["Start_Story_Point"].notna()
).astype(int)

data["Is_Bug"] = (
    data["Type"].astype(str).str.lower() == "bug"
).astype(int)

data["Is_Story"] = (
    data["Type"].astype(str).str.lower() == "story"
).astype(int)

data["Is_Task"] = (
    data["Type"].astype(str).str.lower() == "task"
).astype(int)

data["Is_High_Priority"] = (
    data["Priority"].astype(str).str.lower()
    .isin(["high", "highest", "critical", "blocker"])
).astype(int)

# =====================================================
# 7. AGGREGATE FEATURES PER SPRINT
# =====================================================

print("\nAggregating sprint-level features...")

features = data.groupby("Sprint_ID").agg(

    Issue_Count=("ID", "count"),

    Bug_Count=("Is_Bug", "sum"),

    Story_Count=("Is_Story", "sum"),

    Task_Count=("Is_Task", "sum"),

    High_Priority_Count=("Is_High_Priority", "sum"),

    Issues_With_Story_Points=("Has_Story_Point", "sum"),

    # Keep missing when a sprint has no valid point estimates
    Total_Story_Points=(
        "Start_Story_Point",
        lambda x: x.sum(min_count=1)
    ),

    Average_Story_Points=(
        "Start_Story_Point",
        "mean"
    )

).reset_index()

# =====================================================
# 8. MERGE FEATURES WITH SPRINT LABELS
# =====================================================

dataset = sprints.merge(
    features,
    on="Sprint_ID",
    how="inner",
    validate="one_to_one"
)

dataset["Story_Point_Coverage"] = (
    dataset["Issues_With_Story_Points"] /
    dataset["Issue_Count"]
)

# =====================================================
# 9. SAVE FINAL DATASET
# =====================================================

dataset.to_csv(
    "data/sprint_dataset_final.csv",
    index=False
)

# =====================================================
# 10. DATASET SUMMARY
# =====================================================

print("\n========== FINAL DATASET SUMMARY ==========")

print("Total sprints:", len(dataset))
print("Total columns:", len(dataset.columns))

print("\nDelay distribution:")
print(dataset["Delay"].value_counts())

print("\nDelay percentages:")
print(
    (dataset["Delay"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nFeature summary:")

print(
    dataset[
        [
            "Sprint_Duration_Days",
            "Issue_Count",
            "Bug_Count",
            "Story_Count",
            "Task_Count",
            "Issues_With_Story_Points",
            "Total_Story_Points",
            "Average_Story_Points",
            "Story_Point_Coverage"
        ]
    ].describe().round(2)
)

print("\nMissing values:")
print(dataset.isna().sum())

print("\nStory point values above 100 or below 0: 0")
print("Saved: data/sprint_dataset_final.csv")
print("\nFinal dataset construction completed.")
