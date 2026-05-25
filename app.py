import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(
    page_title="Wine Quality Classification",
    page_icon="🍷",
    layout="wide"
)

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1 {
    color: #FF4B4B;
    text-align: center;
}

.stButton>button {
    background-color: #FF4B4B;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
}

</style>
""", unsafe_allow_html=True)

st.title("🍷 Wine Quality Prediction using Logistic Regression")

st.write("Predict whether a wine is Good or Bad based on chemical properties.")

df = pd.read_csv("wine_quality.csv")

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

df["quality"] = df["quality"].apply(lambda x: 1 if x >= 7 else 0)

st.subheader("📊 Dataset Overview")

col1, col2 = st.columns(2)

with col1:
    st.dataframe(df.head())

with col2:
    st.info(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

st.subheader("📈 Wine Quality Distribution")

fig, ax = plt.subplots()

df["quality"].value_counts().plot(kind="bar", ax=ax)

ax.set_xticklabels(["Bad", "Good"], rotation=0)
ax.set_ylabel("Count")

st.pyplot(fig)

X = df.drop("quality", axis=1)
y = df["quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

st.subheader("🤖 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Accuracy", f"{accuracy*100:.2f}%")

with col2:
    st.metric("Algorithm", "Logistic Regression")

st.subheader("📉 Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig2, ax2 = plt.subplots()

ax2.imshow(cm)

for i in range(len(cm)):
    for j in range(len(cm)):
        ax2.text(j, i, cm[i, j], ha="center", va="center", color="white")

ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")

st.pyplot(fig2)

st.subheader("🧪 Predict Wine Quality")

col1, col2, col3 = st.columns(3)

with col1:
    fixed_acidity = st.number_input("Fixed Acidity", 0.0, 20.0, 7.4)
    volatile_acidity = st.number_input("Volatile Acidity", 0.0, 2.0, 0.7)
    citric_acid = st.number_input("Citric Acid", 0.0, 2.0, 0.0)
    residual_sugar = st.number_input("Residual Sugar", 0.0, 20.0, 1.9)

with col2:
    chlorides = st.number_input("Chlorides", 0.0, 1.0, 0.076)
    free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", 0.0, 100.0, 11.0)
    total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", 0.0, 300.0, 34.0)
    density = st.number_input("Density", 0.0, 2.0, 0.9978)

with col3:
    ph = st.number_input("pH", 0.0, 10.0, 3.51)
    sulphates = st.number_input("Sulphates", 0.0, 5.0, 0.56)
    alcohol = st.number_input("Alcohol", 0.0, 20.0, 9.4)

if st.button("Predict Wine Quality"):

    input_data = np.array([[
        fixed_acidity,
        volatile_acidity,
        citric_acid,
        residual_sugar,
        chlorides,
        free_sulfur_dioxide,
        total_sulfur_dioxide,
        density,
        ph,
        sulphates,
        alcohol
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("🎯 Prediction Result")

    if prediction == 1:
        st.success("✅ Good Quality Wine")
    else:
        st.error("❌ Bad Quality Wine")

    st.info(f"Confidence Score: {probability*100:.2f}%")

st.subheader("📋 Classification Report")

report = classification_report(y_test, y_pred)

st.text(report)

st.markdown("---")

st.markdown(
    "<center>Made with ❤️ using Streamlit and Machine Learning</center>",
    unsafe_allow_html=True
)
