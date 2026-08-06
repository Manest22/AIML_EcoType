import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Load cleaned dataset
df = pd.read_csv("data/forest_cover_cleaned.csv")

print("=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

# -----------------------------
# Separate Features and Target
# -----------------------------
X = df.drop("Cover_Type", axis=1)
y = df["Cover_Type"]

print("\nFeature Shape:", X.shape)
print("Target Shape :", y.shape)

# -----------------------------
# Check Categorical Columns
# -----------------------------
categorical_columns = [
    "Wilderness_Area1",
    "Wilderness_Area2",
    "Wilderness_Area3",
    "Wilderness_Area4"
] + [f"Soil_Type{i}" for i in range(1, 41)]

print("\nCategorical Columns:", len(categorical_columns))

# -----------------------------
# Encode Target Variable
# -----------------------------
label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print("\nTarget Classes:")
print(label_encoder.classes_)

# Save encoder
joblib.dump(label_encoder, "models/label_encoder.pkl")

print("\nLabel Encoder saved successfully!")

# -----------------------------
# Save processed dataset
# -----------------------------
processed_df = X.copy()
processed_df["Cover_Type"] = y_encoded

processed_df.to_csv("data/forest_cover_processed.csv", index=False)

print("\nProcessed dataset saved successfully!")