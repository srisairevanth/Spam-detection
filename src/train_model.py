import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib 
import sys
import os

# Add src to python path to import preprocess
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.preprocess import preprocess_pipeline

DATA_PATH = "data/SMSSpamCollection"
MODEL_PATH = "model.pkl" # We'll save the pipeline if needed, or just models.

def train_and_evaluate():
    print("Loading and preprocessing data...")
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data not found at {DATA_PATH}")
        return

    df = preprocess_pipeline(DATA_PATH)
    
    X = df['cleaned_message']
    y = df['label_num']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature Extraction (TF-IDF)
    print("Vectorizing data...")
    tfidf = TfidfVectorizer(max_features=3000) # Limit features reasonably
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    # 1. Naive Bayes
    print("\n--- Training Naive Bayes ---")
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    nb_pred = nb_model.predict(X_test_tfidf)
    
    print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))
    print("Classification Report:\n", classification_report(y_test, nb_pred))
    
    # 2. Logistic Regression
    print("\n--- Training Logistic Regression ---")
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train_tfidf, y_train)
    lr_pred = lr_model.predict(X_test_tfidf)
    
    print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))
    print("Classification Report:\n", classification_report(y_test, lr_pred))

    # Save best model (let's pick NB for spam as it's traditionally good, or LR if better.
    # Usually NB is great for text. Let's save the vectorizer and NB model for the app.)
    print("\nSaving model and vectorizer...")
    joblib.dump(nb_model, 'nb_model.pkl')
    joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
    print("Saved 'nb_model.pkl' and 'tfidf_vectorizer.pkl'")

if __name__ == "__main__":
    train_and_evaluate()
