import streamlit as st
import pandas as pd
import joblib
from PIL import Image
import os

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="EcoType",
    page_icon="🌲",
    layout="wide"
)

# ----------------------------
# Load Model
# ----------------------------
@st.cache_resource
def load_model():
    model = joblib.load("models/best_model.pkl")
    encoder = joblib.load("models/label_encoder.pkl")
    return model, encoder

model, label_encoder = load_model()

# ----------------------------
# Sidebar
# ----------------------------
st.sidebar.title("🌲 EcoType")

menu = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🌲 Forest Cover Prediction",
        "📊 EDA",
        "🤖 Model Performance",
        "ℹ️ About"
    ]
)

# ----------------------------
# HOME PAGE
# ----------------------------
if menu == "🏠 Home":

    st.title("🌲 EcoType")
    st.subheader("Forest Cover Type Prediction Using Machine Learning")

    st.markdown("---")

    st.write("""
This application predicts the Forest Cover Type
using a Machine Learning model trained on the
UCI Forest CoverType dataset.

The project follows a complete Machine Learning pipeline:
- Data Understanding
- Data Cleaning
- Feature Engineering
- Exploratory Data Analysis
- Class Imbalance Handling
- Feature Selection
- Model Building
- Hyperparameter Tuning
- Streamlit Deployment
""")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.info("### Dataset Information")
        st.write("Samples : 581,012")
        st.write("Selected Features : 27")
        st.write("Target Classes : 7")

    with col2:
        st.success("### Best Model")
        st.write("Random Forest Classifier")
        st.write("Accuracy : 93.97%")
        st.write("Hyperparameter Tuned")

    st.markdown("---")

    st.subheader("Machine Learning Workflow")

    st.write("""
1. Data Loading

2. Data Cleaning

3. Feature Engineering

4. Exploratory Data Analysis

5. Class Imbalance Handling

6. Feature Selection

7. Model Building

8. Hyperparameter Tuning

9. Prediction using Streamlit
""")

    st.markdown("---")

    st.success("Use the sidebar to navigate through the application.")
# ---------------------------------------------------------
# FOREST COVER PREDICTION
# ---------------------------------------------------------
elif menu == "🌲 Forest Cover Prediction":

    st.title("🌲 Forest Cover Prediction")

    st.write("Enter the feature values and click Predict.")

    st.markdown("### Numerical Features")

    col1, col2 = st.columns(2)

    with col1:
        Elevation = st.number_input("Elevation", value=3000)
        Aspect = st.number_input("Aspect", value=100)
        Slope = st.number_input("Slope", value=10)
        Horizontal_Distance_To_Hydrology = st.number_input(
            "Horizontal Distance To Hydrology",
            value=250
        )
        Vertical_Distance_To_Hydrology = st.number_input(
            "Vertical Distance To Hydrology",
            value=20
        )

    with col2:
        Horizontal_Distance_To_Roadways = st.number_input(
            "Horizontal Distance To Roadways",
            value=1200
        )

        Hillshade_9am = st.number_input(
            "Hillshade 9am",
            value=220
        )

        Hillshade_Noon = st.number_input(
            "Hillshade Noon",
            value=230
        )

        Hillshade_3pm = st.number_input(
            "Hillshade 3pm",
            value=140
        )

        Horizontal_Distance_To_Fire_Points = st.number_input(
            "Horizontal Distance To Fire Points",
            value=1500
        )

    st.markdown("---")
    st.markdown("### Wilderness Area")

    Wilderness_Area1 = st.checkbox("Wilderness Area 1")
    Wilderness_Area3 = st.checkbox("Wilderness Area 3")
    Wilderness_Area4 = st.checkbox("Wilderness Area 4")

    st.markdown("---")
    st.markdown("### Soil Type")

    soil_columns = st.columns(2)

    with soil_columns[0]:
        Soil_Type2 = st.checkbox("Soil Type 2")
        Soil_Type3 = st.checkbox("Soil Type 3")
        Soil_Type4 = st.checkbox("Soil Type 4")
        Soil_Type10 = st.checkbox("Soil Type 10")
        Soil_Type12 = st.checkbox("Soil Type 12")
        Soil_Type13 = st.checkbox("Soil Type 13")
        Soil_Type17 = st.checkbox("Soil Type 17")

    with soil_columns[1]:
        Soil_Type22 = st.checkbox("Soil Type 22")
        Soil_Type23 = st.checkbox("Soil Type 23")
        Soil_Type30 = st.checkbox("Soil Type 30")
        Soil_Type32 = st.checkbox("Soil Type 32")
        Soil_Type38 = st.checkbox("Soil Type 38")
        Soil_Type39 = st.checkbox("Soil Type 39")
        Soil_Type40 = st.checkbox("Soil Type 40")

    st.markdown("---")

    if st.button("🔍 Predict Forest Cover Type"):

        input_data = pd.DataFrame([[
            Elevation,
            Aspect,
            Slope,
            Horizontal_Distance_To_Hydrology,
            Vertical_Distance_To_Hydrology,
            Horizontal_Distance_To_Roadways,
            Hillshade_9am,
            Hillshade_Noon,
            Hillshade_3pm,
            Horizontal_Distance_To_Fire_Points,

            int(Wilderness_Area1),
            int(Wilderness_Area3),
            int(Wilderness_Area4),

            int(Soil_Type2),
            int(Soil_Type3),
            int(Soil_Type4),
            int(Soil_Type10),
            int(Soil_Type12),
            int(Soil_Type13),
            int(Soil_Type17),
            int(Soil_Type22),
            int(Soil_Type23),
            int(Soil_Type30),
            int(Soil_Type32),
            int(Soil_Type38),
            int(Soil_Type39),
            int(Soil_Type40)
        ]], columns=[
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
            "Wilderness_Area3",
            "Wilderness_Area4",
            "Soil_Type2",
            "Soil_Type3",
            "Soil_Type4",
            "Soil_Type10",
            "Soil_Type12",
            "Soil_Type13",
            "Soil_Type17",
            "Soil_Type22",
            "Soil_Type23",
            "Soil_Type30",
            "Soil_Type32",
            "Soil_Type38",
            "Soil_Type39",
            "Soil_Type40"
        ])

        prediction = model.predict(input_data)

        predicted_class = label_encoder.inverse_transform(prediction)

        st.success(
            f"🌲 Predicted Forest Cover Type: {predicted_class[0]}"
        )
# ---------------------------------------------------------
# EDA PAGE
# ---------------------------------------------------------
elif menu == "📊 EDA":

    st.title("📊 Exploratory Data Analysis")

    st.write("Visualizations generated during Exploratory Data Analysis.")

    eda_images = [
        ("Class Distribution", "outputs/class_distribution.png"),
        ("Histograms", "outputs/histograms.png"),
        ("Boxplots", "outputs/boxplots.png"),
        ("Correlation Heatmap", "outputs/correlation_heatmap.png"),
        ("Feature Importance", "outputs/feature_importance.png")
    ]

    for title, path in eda_images:

        st.subheader(title)

        if os.path.exists(path):
            image = Image.open(path)
            st.image(image, use_container_width=True)
        else:
            st.warning(f"{path} not found.")

        st.markdown("---")


# ---------------------------------------------------------
# MODEL PERFORMANCE PAGE
# ---------------------------------------------------------
elif menu == "🤖 Model Performance":

    st.title("🤖 Model Performance")

    model_results = pd.DataFrame({
        "Model": [
            "Random Forest",
            "KNN",
            "XGBoost",
            "Decision Tree",
            "Logistic Regression"
        ],
        "Accuracy": [
            0.9433,
            0.9183,
            0.9127,
            0.9037,
            0.6117
        ]
    })

    st.subheader("Model Comparison")

    st.dataframe(
        model_results.style.highlight_max(
            subset=["Accuracy"],
            color="lightgreen"
        ),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("🏆 Best Model")

    st.success("Random Forest Classifier")

    st.metric(
        label="Accuracy",
        value="93.97%"
    )

    st.markdown("---")

    st.subheader("Best Hyperparameters")

    parameter_df = pd.DataFrame({
        "Parameter": [
            "n_estimators",
            "max_depth",
            "max_features",
            "min_samples_split",
            "min_samples_leaf"
        ],
        "Value": [
            100,
            30,
            "sqrt",
            5,
            1
        ]
    })
    parameter_df["Value"] = parameter_df["Value"].astype(str)
    st.dataframe(parameter_df, use_container_width=True)

    st.markdown("---")

    st.subheader("Project Summary")

    st.write("""
- Best Algorithm : Random Forest

- Hyperparameter Tuning : RandomizedSearchCV

- Final Accuracy : 93.97%

- Dataset : UCI Forest CoverType

- Features Used : 27

- Target Classes : 7
""")
# ---------------------------------------------------------
# ABOUT PAGE
# ---------------------------------------------------------
elif menu == "ℹ️ About":

    st.title("ℹ️ About EcoType")

    st.markdown("""
## 🌲 EcoType

Forest Cover Type Prediction Using Machine Learning
""")

    st.markdown("---")

    st.subheader("📌 Project Description")

    st.write("""
EcoType is a Machine Learning application that predicts
the Forest Cover Type based on geographical and cartographic
features.

The application was developed using the complete Machine
Learning workflow including data preprocessing, feature
engineering, model building, hyperparameter tuning and
deployment using Streamlit.
""")

    st.markdown("---")

    st.subheader("📂 Dataset")

    st.write("""
Dataset Name : UCI Forest CoverType Dataset

Total Samples : 581,012

Selected Features : 27

Target Classes : 7
""")

    st.markdown("---")

    st.subheader("🛠 Technologies Used")

    technology_df = pd.DataFrame({
        "Technology": [
            "Python",
            "Pandas",
            "NumPy",
            "Scikit-Learn",
            "Random Forest",
            "XGBoost",
            "Matplotlib",
            "Seaborn",
            "Joblib",
            "Streamlit"
        ]
    })

    st.table(technology_df)

    st.markdown("---")

    st.subheader("📈 Machine Learning Pipeline")

    st.write("""
✅ Data Loading

✅ Data Understanding

✅ Data Cleaning & Transformation

✅ Feature Engineering

✅ Exploratory Data Analysis

✅ Class Imbalance Handling

✅ Feature Selection

✅ Model Building

✅ Hyperparameter Tuning

✅ Streamlit Deployment
""")

    st.markdown("---")

    st.subheader("🏆 Best Model")

    st.success("""
Random Forest Classifier

Accuracy : 93.97%

Hyperparameter Tuned
""")

    st.markdown("---")

    st.subheader("👨‍💻 Developer")

    st.info("""
Project Name:
EcoType - Forest Cover Type Prediction Using Machine Learning

Developed as part of the GUVI HCL Machine Learning Project.
""")

    st.markdown("---")

    st.caption("© 2026 EcoType | Forest Cover Prediction System")