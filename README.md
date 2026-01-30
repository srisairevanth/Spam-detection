# SMS Spam Detection System

Technical assignment for the AI/ML Engineer Intern role at Ardentix.

## Project Overview
This project builds a text classification system to distinguish between spam and legitimate (ham) SMS messages. It uses the [UCI SMS Spam Collection Dataset](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection).

## Approach
1.  **Preprocessing**: 
    - Text is lowercased and punctuation removed.
    - Tokenization and Stopwords removal using NLTK.
    - Stemming using PorterStemmer to reduce words to their root form.
2.  **Feature Extraction**: 
    - **TF-IDF (Term Frequency-Inverse Document Frequency)** is used to convert text data into numerical vectors, limiting to the top 3000 features.
3.  **Modeling**:
    - **Multinomial Naive Bayes**: Chosen for its effectiveness in text classification tasks.
    - **Logistic Regression**: Trained for comparison.
4.  **Evaluation**:
    - Models are evaluated on Accuracy, Precision, Recall, and F1-Score.

## Results
The Multinomial Naive Bayes model achieved an accuracy of approximately **97%** on the test set. It effectively identifies spam messages with high precision.

## Project Structure
```
sms-spam-detection/
├── data/               # Contains the dataset
├── src/
│   ├── preprocess.py   # Data cleaning and pipeline functions
│   ├── train_model.py  # Script to train and evaluate models
│   └── app.py          # Streamlit web application
├── requirements.txt    # Project dependencies
└── README.md
```

## Setup Instructions

### 1. Clone the repository
```bash
git clone <repository_url>
cd sms-spam-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download Data
The dataset will be automatically downloaded when running the training pipeline if not present, or you can run:
```bash
python download_data.py
```

### 4. Train the Model
```bash
python src/train_model.py
```
This will train the models, print evaluation metrics, and save `nb_model.pkl` and `tfidf_vectorizer.pkl`.

### 5. Run the Application
To use the interactive web interface:
```bash
streamlit run src/app.py
```
Then open your browser at `http://localhost:8501`.

## Future Improvements
- Experiment with Deep Learning models (LSTM/BERT) for potentially better context understanding.
- Handle class imbalance more aggressively (though class weights/sampling).
- Deploy to a cloud platform.
