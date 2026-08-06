# 🌲 EcoType: Forest Cover Type Prediction Using Machine Learning

## 📌 Project Overview
**EcoType** is a Machine Learning project that predicts forest cover types using geographical and cartographic features. The project covers data loading, cleaning, feature engineering, EDA, class imbalance handling, feature selection, model building, hyperparameter tuning, model saving, and Streamlit deployment.

## 🎯 Objective
Build a classification model to predict one of **7 forest cover types** from geographical and cartographic features.

## 📊 Dataset
| Property | Details |
|---|---:|
| Original Records | 581,012 |
| Original Features | 54 |
| Target | `Cover_Type` |
| Classes | 7 |
| Selected Features | 27 |

## 🔄 Workflow
1. Data Loading
2. Data Understanding
3. Data Cleaning & Transformation
4. Feature Engineering
5. Exploratory Data Analysis
6. Class Imbalance Handling
7. Feature Selection
8. Model Building
9. Hyperparameter Tuning
10. Model Saving
11. Streamlit Deployment

## 1. Data Loading & Understanding
The original Forest CoverType dataset was loaded using Pandas. Dataset shape:

```text
(581012, 55)
```

No missing values and no duplicate rows were found.

## 2. Data Cleaning & Transformation
Original numerical column names were replaced with meaningful names such as `Elevation`, `Aspect`, `Slope`, distance features, hillshade features, wilderness areas, soil types, and `Cover_Type`.

## 3. Feature Engineering
The processed data contained 54 input features and 1 target. The target classes were:

```text
[1 2 3 4 5 6 7]
```

The label encoder was saved for use during prediction.

## 4. Exploratory Data Analysis
The following EDA activities were completed:

- Class Distribution
- Histograms
- Boxplots
- Correlation Heatmap
- Baseline Random Forest Feature Importance

Generated outputs:

```text
outputs/class_distribution.png
outputs/histograms.png
outputs/boxplots.png
outputs/correlation_heatmap.png
outputs/feature_importance.png
```

Important baseline features included **Elevation**, **Horizontal_Distance_To_Roadways**, **Horizontal_Distance_To_Fire_Points**, **Horizontal_Distance_To_Hydrology**, **Vertical_Distance_To_Hydrology**, and **Aspect**.

## 5. Class Imbalance Handling
The target classes were highly imbalanced. **RandomOverSampler** was used to balance the training data.

The balanced dataset was saved as:

```text
data/forest_cover_balanced.csv
```

## 6. Feature Selection
Random Forest feature importance was used to select 27 features from the original 54.

Selected features:

```text
Elevation
Aspect
Slope
Horizontal_Distance_To_Hydrology
Vertical_Distance_To_Hydrology
Horizontal_Distance_To_Roadways
Hillshade_9am
Hillshade_Noon
Hillshade_3pm
Horizontal_Distance_To_Fire_Points
Wilderness_Area1
Wilderness_Area3
Wilderness_Area4
Soil_Type2
Soil_Type3
Soil_Type4
Soil_Type10
Soil_Type12
Soil_Type13
Soil_Type17
Soil_Type22
Soil_Type23
Soil_Type30
Soil_Type32
Soil_Type38
Soil_Type39
Soil_Type40
```

Saved dataset:

```text
data/forest_cover_selected.csv
```

## 7. Model Building
Five classification algorithms were compared:

1. Random Forest
2. K-Nearest Neighbors (KNN)
3. XGBoost
4. Decision Tree
5. Logistic Regression

A reproducible sample of 100,000 records was used for baseline model comparison. An 80/20 stratified train-test split was used.

### Model Comparison

| Model | Accuracy |
|---|---:|
| Random Forest | **94.33%** |
| KNN | **91.83%** |
| XGBoost | **91.27%** |
| Decision Tree | **90.37%** |
| Logistic Regression | **61.17%** |

Results were saved to:

```text
outputs/model_results.csv
```

## 8. Hyperparameter Tuning
Random Forest was selected for tuning because it achieved the best baseline accuracy.

**RandomizedSearchCV** was used with 3-fold cross-validation and `random_state=42`.

### Best Parameters

```text
n_estimators = 100
max_depth = 30
max_features = sqrt
min_samples_split = 5
min_samples_leaf = 1
```

### Tuned Accuracy

```text
93.97%
```

## 9. Model Saving
The tuned model was saved as:

```text
models/best_model.pkl
```

The label encoder was saved as:

```text
models/label_encoder.pkl
```

## 10. Streamlit Application
The project includes an interactive Streamlit application.

Run:

```bash
streamlit run app/app.py
```

### Application Pages

- 🏠 **Home** — project and dataset overview
- 🌲 **Forest Cover Prediction** — accepts the 27 selected features and produces a prediction
- 📊 **EDA** — displays the generated visualizations
- 🤖 **Model Performance** — compares models and shows tuned Random Forest details
- ℹ️ **About** — project and technology information

The prediction page has been tested successfully with real inputs.

## 🛠 Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## 📁 Project Structure

```text
EcoType/
├── app/
│   └── app.py
├── data/
│   ├── covtype.data
│   ├── forest_cover_cleaned.csv
│   ├── forest_cover_processed.csv
│   ├── forest_cover_balanced.csv
│   └── forest_cover_selected.csv
├── models/
│   ├── best_model.pkl
│   └── label_encoder.pkl
├── outputs/
│   ├── class_distribution.png
│   ├── histograms.png
│   ├── boxplots.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   └── model_results.csv
├── src/
│   ├── data_loading.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── class_imbalance.py
│   ├── feature_selection.py
│   ├── eda.py
│   ├── eda_feature_importance.py
│   ├── model_building.py
│   └── hyperparameter_tuning.py
├── README.md
└── requirements.txt
```

## ⚙️ Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

Recommended `requirements.txt`:

```text
streamlit
pandas
numpy
scikit-learn
matplotlib
seaborn
joblib
xgboost
imbalanced-learn
Pillow
```

## 🔬 Reproducibility
`random_state=42` was used for dataset sampling, train-test splitting, Random Forest, Decision Tree, XGBoost, and RandomizedSearchCV. The train-test split is stratified, and hyperparameter tuning uses 3-fold cross-validation.

## 📌 Final Results

**Best baseline model:** Random Forest — **94.33%**

**Final tuned model:** Random Forest — **93.97%**

**Saved model:** `models/best_model.pkl`

**Streamlit prediction:** Successfully tested.

## 🎓 Conclusion
EcoType demonstrates an end-to-end Machine Learning workflow for Forest Cover Type classification, from data preprocessing and EDA through model comparison, hyperparameter tuning, model saving, and interactive Streamlit deployment.

## 👨‍💻 Project
**EcoType – Forest Cover Type Prediction Using Machine Learning**

Developed as part of the **GUVI HCL Machine Learning Project**.

© 2026 EcoType
