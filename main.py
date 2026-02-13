import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import time
import os

# Ensure NLTK data is downloaded
nltk.download('stopwords')

def clean_text(text):
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    # 1. Lowercase
    text = text.lower()
    # 2. Remove HTML tags
    text = re.sub(r'<br\s*/?>', ' ', text)
    # 3. Keep only letters
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # 4. Remove extra whitespaces
    text = text.strip()
    # 5. Tokenization + Stemming + Stopword Removal
    tokens = text.split()
    tokens = [ps.stem(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

def main():
    dataset_path = 'IMDB Dataset.csv'
    
    if os.path.exists(dataset_path):
        print(f"Loading dataset from {dataset_path}...")
        df = pd.read_csv(dataset_path)
    else:
        print("Dataset not found! Creating a small sample dataset for demonstration...")
        data = {
            'review': [
                'I absolutely loved this movie! The acting was superb.',
                'A complete waste of time. The plot was non-existent.',
                'Great cinematography but the script was weak.',
                'One of the best films I have seen this year.',
                'I hated every second of this film. It was boring.',
                'An okay movie. Nothing special but not bad either.',
                'Truly a masterpiece of modern cinema.',
                'The worst movie I have ever seen. Don\'t watch it.',
                'Highly recommended for fans of the genre.',
                'A disappointing sequel to a great original.'
            ] * 50, # Create 500 samples for basic testing
            'sentiment': ['positive', 'negative', 'negative', 'positive', 'negative', 'neutral', 'positive', 'negative', 'positive', 'negative'] * 50
        }
        df = pd.DataFrame(data)
        # Filter out neutral for binary classification demo if any
        df = df[df['sentiment'].isin(['positive', 'negative'])]
        df.to_csv(dataset_path, index=False)
        print(f"Sample dataset created and saved to {dataset_path}")

    # Encoding
    df['sentiment_encoded'] = df['sentiment'].apply(lambda x: 1 if x == 'positive' else 0)

    # Preprocessing
    print("Pre-processing reviews...")
    df['cleaned_review'] = df['review'].apply(clean_text)

    # Split
    X = df['cleaned_review']
    y = df['sentiment_encoded']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Vectorize
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # Models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(max_iter=1000)
    }

    results = []
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        acc = accuracy_score(y_test, y_pred)
        results.append({"Model": name, "Accuracy": acc})
        print(f"{name} Accuracy: {acc:.4f}")

    print("\nComparison Results:")
    print(pd.DataFrame(results))

if __name__ == "__main__":
    main()
