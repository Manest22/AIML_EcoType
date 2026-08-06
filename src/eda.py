import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load processed dataset
df = pd.read_csv("data/forest_cover_processed.csv")

print("=" * 60)
print("EDA - CORRELATION HEATMAP")
print("=" * 60)

# Select numerical features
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

# Correlation matrix
corr = df[numerical_columns].corr()

# Plot heatmap
plt.figure(figsize=(12, 8))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap of Numerical Features")

plt.tight_layout()

# Save figure
plt.savefig("outputs/correlation_heatmap.png")

# Show figure
plt.show()

print("\nCorrelation heatmap saved successfully!")