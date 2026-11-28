"""Simple web demo. Run with:  streamlit run app.py"""

import streamlit as st

from src.predict import MODEL_PATH, predict

st.set_page_config(page_title="Movie Review Sentiment", page_icon="🎬")
st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Type a movie review and the model will predict whether it is positive or negative.")

if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()


@st.cache_resource
def get_model():
    import joblib
    return joblib.load(MODEL_PATH)


text = st.text_area("Your review", "The story was gripping and the acting was superb!", height=140)

if st.button("Analyze", type="primary") and text.strip():
    result = predict(get_model(), [text])[0]
    if result["sentiment"] == "positive":
        st.success(f"😊 Positive  ·  confidence {result['confidence']:.0%}")
    else:
        st.error(f"😞 Negative  ·  confidence {result['confidence']:.0%}")
    st.progress(result["confidence"])
