import streamlit as st
import joblib
import re

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

st.title("Fake News Detection using NLP")
st.write("Enter a news headline or article text to check whether it is likely Real or Fake.")

user_input = st.text_area("Enter news text here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probability = model.predict_proba(vectorized)[0]

        if prediction == 1:
            st.success("Prediction: REAL News")
        else:
            st.error("Prediction: FAKE News")

        st.write("Confidence:")
        st.write(f"Fake: {probability[0]*100:.2f}%")
        st.write(f"Real: {probability[1]*100:.2f}%")