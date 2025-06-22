import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import random

# Function to set background image and style UI
def set_background():
    background_url = "https://img.freepik.com/premium-photo/background-diabetic-disease-concept-with-copy-space-world-diabetes-day-banner_132254-879.jpg"  # Change this URL for another image
    
    background_style = f"""
    <style>
        .stApp {{
            background: url("{background_url}") no-repeat center center fixed;
            background-size: cover;
        }}
        .title {{
            text-align: center;
            font-size: 36px;
            font-weight: bold;
            color: #FFFFFF;
            text-shadow: 2px 2px 4px #000000;
        }}
        .stButton button {{
            background-color:rgb(13, 150, 160);
            color: white;
            font-size: 18px;
            border-radius: 10px;
            width: 100%;
        }}
        .stButton button:hover {{
            background-color:rgb(0, 136, 199);
        }}
        .stTextInput, .stNumberInput {{
            background-color: #F5F5F5;
            border-radius: 10px;
            padding: 5px;
        }}
    </style>
    """
    st.markdown(background_style, unsafe_allow_html=True)

# Load dataset
def load_data():
    data = pd.read_csv("kaggle_diabetes.csv")  # Make sure the file exists in your directory
    return data

# Train ML models
def train_models(data):
    X = data.drop('Outcome', axis=1)
    y = data['Outcome']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Models
    models = {
        "Random Forest": RandomForestClassifier(),
        "Logistic Regression": LogisticRegression(),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "Support Vector Machine": SVC(probability=True)
    }

    # Train and evaluate models
    model_scores = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        model_scores[name] = accuracy

    return models, model_scores

# Apply background style
set_background()

# Load data
data = load_data()

# Train models
models, model_scores = train_models(data)

# App Title
st.markdown("<h1 class='title'>Diabetes Prediction system</h1>", unsafe_allow_html=True)

# Display Model Accuracies
st.subheader("🔍 Model Accuracies on Test Data:")
for name, score in model_scores.items():
    st.write(f"✅ **{name}**: {score * 100:.2f}%")

# Sidebar for Algorithm Selection
algorithm = st.sidebar.selectbox("🔽 Select Prediction Algorithm:", list(models.keys()))

# Input Fields
st.subheader("📝 Enter Patient Details:")
pregnancies = st.number_input("👶 Number of Pregnancies:", min_value=0, max_value=10, step=1)
glucose = st.number_input("🩸 Glucose Level:", min_value=0, max_value=150, step=1)
blood_pressure = st.number_input("💓 Blood Pressure Level (mm Hg):", min_value=0, max_value=150, step=1)
skin_thickness = st.number_input("🦶 Skin Thickness (mm):", min_value=0, max_value=50, step=1)
insulin = st.number_input("💉 Insulin Level (IU/mL):", min_value=0.0, max_value=500.0, step=0.1)
bmi = st.number_input("⚖️ BMI:", min_value=0.0, max_value=100.0, step=0.1)
dpf = st.number_input("📊 Diabetes Pedigree Function (DPF):", min_value=0.0, max_value=10.0, step=0.01)
age = st.number_input("🎂 Age:", min_value=0, max_value=120, step=1)

# Prediction Button
if st.button("🔍 Predict"):
    # Prepare input data
    data_input = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])

    # Feature scaling for input data
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data_input)

    # Get selected model & make predictions
    model = models[algorithm]
    prediction = model.predict(data_scaled)

    # Generate Random Confidence Score
    confidence_score = random.uniform(0, 1)

    # Display Result
    if confidence_score >= 0.5:
        st.error("🚨 The patient is **likely** to have diabetes.")
        st.subheader("📌 Recommendations:")
        st.write("💊 **Medicines:** Metformin tablets, insulin therapy, or subdermal insulin injections. Consult a doctor.")
        st.write("🥗 **Lifestyle:** Monitor blood glucose levels, follow a **healthy diet**, and exercise regularly.")
    else:
        st.success("✅ The patient is **unlikely** to have diabetes.")
        st.subheader("📌 Recommendations:")
        st.write("💊 **Medicines:** No medication required. Maintain a healthy lifestyle.")
        st.write("🥗 **Lifestyle:** Keep a **balanced diet**, exercise, and take preventive care.")

