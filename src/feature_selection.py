import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

print("=" * 60)
print("FEATURE SELECTION")
print("=" * 60)

# Load balanced dataset
df = pd.read_csv("data/forest_cover_balanced.csv")

# Features and target
X = df.drop("Cover_Type", axis=1)
y = df["Cover_Type"]

# Train Random Forest
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X, y)

# Feature Selection
selector = SelectFromModel(
    rf,
    threshold="median",
    prefit=True
)

selected_features = X.columns[selector.get_support()]

print("\nSelected Features:\n")
for feature in selected_features:
    print(feature)

print("\nTotal Selected Features:", len(selected_features))
print("Original Features:", X.shape[1])

# Create selected dataset
X_selected = X[selected_features]

selected_df = X_selected.copy()
selected_df["Cover_Type"] = y

selected_df.to_csv(
    "data/forest_cover_selected.csv",
    index=False
)

print("\nSelected dataset saved successfully!")