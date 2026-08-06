import pandas as pd

# Load the dataset
df = pd.read_csv("data/covtype.data", header=None)
df.columns = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
    "Wilderness_Area1",
    "Wilderness_Area2",
    "Wilderness_Area3",
    "Wilderness_Area4",
    *[f"Soil_Type{i}" for i in range(1, 41)],
    "Cover_Type"
]
print("\nColumn Names:")
print(df.columns.tolist())

print("=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(df.shape)
print("\n" + "=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
df.info()

print("\n" + "=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)
print(df.describe())

print("\n" + "=" * 60)
print("TARGET VARIABLE DISTRIBUTION")
print("=" * 60)
print(df.iloc[:, -1].value_counts())
print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

print("\n" + "=" * 60)
print("DUPLICATE ROWS")
print("=" * 60)
print("Duplicate Rows:", df.duplicated().sum())

print("\n" + "=" * 60)
print("DATA TYPES")
print("=" * 60)
print(df.dtypes)

# Save cleaned dataset
df.to_csv("data/forest_cover_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")