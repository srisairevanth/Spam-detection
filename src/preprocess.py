import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Ensure nltk resources are downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def load_data(filepath):
    """
    Load the SMS Spam Collection dataset.
    """
    df = pd.read_csv(filepath, sep='\t', header=None, names=['label', 'message'])
    return df

def clean_text(text):
    """
    Preprocess the text:
    1. Lowercase
    2. Remove punctuation
    3. Tokenize
    4. Remove stopwords
    5. Stemming (optional, but often helpful for spam)
    """
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove punctuation
    text = "".join([char for char in text if char not in string.punctuation])
    
    # 3. Tokenize (split by whitespace is simple and effective for this, 
    #    but we can use nltk.word_tokenize if we want more robust handling. 
    #    Let's stick to simple split + nltk stopwords for speed and standard practice)
    words = text.split()
    
    # 4. Remove Stopwords & 5. Stemming
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    
    filtered_words = [stemmer.stem(word) for word in words if word not in stop_words]
    
    return " ".join(filtered_words)

def preprocess_pipeline(filepath):
    """
    Full pipeline to load and preprocess data.
    """
    df = load_data(filepath)
    df['cleaned_message'] = df['message'].apply(clean_text)
    
    # Map labels to binary: ham=0, spam=1
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
    
    return df

if __name__ == "__main__":
    # Test the pipeline
    data_path = "../data/SMSSpamCollection"
    try:
        df = preprocess_pipeline(data_path)
        print("Data loaded successfully.")
        print(df.head())
    except FileNotFoundError:
        print(f"File not found at {data_path}. Please check the path.")
