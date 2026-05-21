import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="AI Sentiment Analyzer", page_icon="🤖")

st.title("🤖 Simple AI Sentiment Analyzer")
st.write("Enter a sentence and the AI model will predict its sentiment.")

@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis")

model = load_model()

user_text = st.text_area("Enter your text here:")

if st.button("Analyze"):
    if user_text.strip():
        result = model(user_text)[0]
        st.subheader("Prediction Result")
        st.write(f"Sentiment: {result['label']}")
        st.write(f"Confidence Score: {result['score']:.2f}")
    else:
        st.warning("Please enter some text.")
