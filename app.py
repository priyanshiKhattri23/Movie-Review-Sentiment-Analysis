import streamlit as st
import pickle

model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("sentiment_vectorizer.pkl", "rb"))

st.title("🎬 Movie Review Sentiment Analysis")

review = st.text_area("Enter Movie Review")

if st.button("Predict"):
    review_vec = vectorizer.transform([review])
    prediction = model.predict(review_vec)

    if prediction[0] == 1:
        st.success("😊 Positive Review")
    else:
        st.error("😞 Negative Review")