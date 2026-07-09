import streamlit as st
import joblib

# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
    page_title="AI Spam Email Detector",
    page_icon="📧",
    layout="centered"
)

# -------------------------
# Load Model
# -------------------------
model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# -------------------------
# Sidebar
# -------------------------
st.sidebar.title("📌 Project Details")

st.sidebar.write("### 🤖 Model")
st.sidebar.success("Multinomial Naive Bayes")

st.sidebar.write("### 🔤 Text Vectorizer")
st.sidebar.info("TF-IDF")

st.sidebar.write("### 📊 Accuracy")
st.sidebar.success("96.23%")

st.sidebar.write("### 👨‍💻 Developer")
st.sidebar.write("Nilanjan Saha")

# -------------------------
# Main Title
# -------------------------
st.title("📧 AI Spam Email Detector")

st.markdown(
    "This application uses **Machine Learning (Naive Bayes + TF-IDF)** "
    "to classify messages as **Spam** or **Ham**."
)

# -------------------------
# Input
# -------------------------
user_input = st.text_area(
    "✉️ Enter your message",
    height=150,
    placeholder="Example: Congratulations! You have won ₹50,000."
)

# -------------------------
# Prediction
# -------------------------
if st.button("🔍 Predict"):

    if user_input.strip() == "":
        st.warning("⚠ Please enter a message.")

    else:

        transformed = vectorizer.transform([user_input])

        prediction = model.predict(transformed)

        probability = model.predict_proba(transformed)

        spam_probability = probability[0][1] * 100
        ham_probability = probability[0][0] * 100

        st.divider()

        if prediction[0] == 1:

            st.error("🚨 Potential Spam Message")

            st.progress(int(spam_probability))

            st.write(f"### Confidence : {spam_probability:.2f}%")

        else:

            st.success("✅ Legitimate (Ham) Message")

            st.progress(int(ham_probability))

            st.write(f"### Confidence : {ham_probability:.2f}%")