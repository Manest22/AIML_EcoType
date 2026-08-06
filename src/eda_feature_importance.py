import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

print("=" * 60)
print("EDA - FEATURE IMPORTANCE")
print("=" * 60)

# Load processed dataset
df = pd.read_csv("data/forest_cover_processed.csv")

# Features and Target
X = df.drop("Cover_Type", axis=1)
y = df["Cover_Type"]

# Train a baseline Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

# Feature Importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features\n")
print(importance.head(15))

# Plot
plt.figure(figsize=(10,6))

plt.barh(
    importance["Feature"][:15][::-1],
    importance["Importance"][:15][::-1]
)

plt.title("Top 15 Feature Importances")
plt.xlabel("Importance")

plt.tight_layout()

plt.savefig(
    "outputs/feature_importance.png",
    dpi=300
)

plt.show()

print("\nFeature Importance graph saved successfully!")