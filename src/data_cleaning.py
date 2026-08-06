import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/forest_cover_cleaned.csv")

# Select only continuous numerical features
numerical_columns = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points"
]

print("=" * 60)
print("OUTLIER DETECTION USING IQR")
print("=" * 60)

for col in numerical_columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    print(f"{col}: {len(outliers)} outliers")
print("\n" + "=" * 60)
print("SKEWNESS")
print("=" * 60)
print(df[numerical_columns].skew())