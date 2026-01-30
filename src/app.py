import streamlit as st
import joblib
import os
import sys

# Add src to python path to import preprocess
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.preprocess import clean_text

# Load model and vectorizer
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('nb_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        st.error("Model files not found. Please train the model first.")
        return None, None

def main():
    st.title("📱 SMS Spam Detector")
    st.write("Enter an SMS message to check if it's Spam or Ham (Legitimate).")

    model, vectorizer = load_assets()
    
    if model and vectorizer:
        user_input = st.text_area("Message:", height=100)
        
        if st.button("Check Message"):
            if user_input.strip():
                # Preprocess
                cleaned_text = clean_text(user_input)
                
                # Vectorize
                vec_text = vectorizer.transform([cleaned_text])
                
                # Predict
                prediction = model.predict(vec_text)[0]
                proba = model.predict_proba(vec_text)[0]
                
                if prediction == 1:
                    st.error(f"🚨 This looks like SPAM! (Confidence: {proba[1]:.2%})")
                else:
                    st.success(f"✅ This looks like a legitimate message (HAM). (Confidence: {proba[0]:.2%})")
            else:
                st.warning("Please enter a message.")

if __name__ == "__main__":
    main()
