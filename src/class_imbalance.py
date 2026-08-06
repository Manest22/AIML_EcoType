import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler

print("=" * 60)
print("CLASS IMBALANCE HANDLING")
print("=" * 60)

# Load processed dataset
df = pd.read_csv("data/forest_cover_processed.csv")

# Features and target
X = df.drop("Cover_Type", axis=1)
y = df["Cover_Type"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nClass Distribution BEFORE Oversampling:")
print(y_train.value_counts().sort_index())

# Apply RandomOverSampler
ros = RandomOverSampler(random_state=42)

X_train_balanced, y_train_balanced = ros.fit_resample(
    X_train,
    y_train
)

print("\nClass Distribution AFTER Oversampling:")
print(y_train_balanced.value_counts().sort_index())

# Save balanced training data
balanced_df = pd.concat(
    [
        pd.DataFrame(X_train_balanced, columns=X.columns),
        pd.Series(y_train_balanced, name="Cover_Type")
    ],
    axis=1
)

balanced_df.to_csv(
    "data/forest_cover_balanced.csv",
    index=False
)

print("\nBalanced dataset saved successfully!")