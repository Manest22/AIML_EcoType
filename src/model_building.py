import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

print("="*60)
print("MODEL BUILDING")
print("="*60)

# Load selected dataset
df = pd.read_csv("data/forest_cover_selected.csv")
df = df.sample(n=100000, random_state=42)
X = df.drop("Cover_Type", axis=1)
y = df["Cover_Type"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(),
    "XGBoost": XGBClassifier(
        random_state=42,
        eval_metric="mlogloss"
    )
}

results = []

for name, model in models.items():
    print("\n" + "="*60)
    print(name)
    print("="*60)

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    print(f"Accuracy : {acc:.4f}")
    print(classification_report(y_test, pred))

    results.append([name, acc])

results = pd.DataFrame(results, columns=["Model", "Accuracy"])

print("\n")
print("="*60)
print("MODEL COMPARISON")
print("="*60)

print(results.sort_values(by="Accuracy", ascending=False))

results.to_csv("outputs/model_results.csv", index=False)

print("\nResults saved successfully!")