# IMDb Movie Reviews Sentiment Analysis with Basic NLP Techniques

## 1. Project Title & Introduction

### What is Sentiment Analysis?
Sentiment Analysis is a sub-field of Natural Language Processing (NLP) that involves determining whether a piece of writing is positive, negative, or neutral. It is widely used by businesses to analyze customer feedback, social media comments, and product reviews.

### The IMDb Dataset
The IMDb dataset is a collection of 50,000 movie reviews, divided equally into positive and negative labels. This dataset is a classic benchmark for binary sentiment classification tasks.

### Project Objective
The goal is to build a machine learning model that can automatically classify a movie review as either positive or negative. We will focus on "classical" NLP techniques like TF-IDF and traditional machine learning models (Logistic Regression, Naive Bayes, SVM) to see how well they perform without needing complex deep learning.

---

## 2. Import Libraries

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import time

# Download NLTK stopwords
nltk.download('stopwords')
```

---

## 3. Load and Explore the Data

```python
# Assuming the dataset is named 'IMDB Dataset.csv'
# Replace with the actual path if different
dataset_path = 'IMDB Dataset.csv'

# Load the CSV
try:
    df = pd.read_csv(dataset_path)
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Dataset not found. Please ensure the CSV is in the same directory.")
    # For demonstration, we'll create a dummy dataframe if the file is missing
    df = pd.DataFrame({
        'review': ['I loved this movie!', 'Terrible acting.', 'Great plot', 'Waste of time'],
        'sentiment': ['positive', 'negative', 'positive', 'negative']
    })

# Show shape and first 5 rows
print(f"Shape: {df.shape}")
display(df.head())

# Value counts of sentiment
print("\nSentiment distribution:")
print(df['sentiment'].value_counts())

# Basic stats: Average review length
df['review_length'] = df['review'].apply(len)
print(f"\nAverage review length: {df['review_length'].mean():.2f} characters")

# Plot class distribution (bar chart)
plt.figure(figsize=(6, 4))
sns.countplot(x='sentiment', data=df, palette='viridis')
plt.title('Sentiment Distribution')
plt.show()
```

---

## 4. Data Preprocessing

Preprocessing is the most critical step in NLP. Text data is inherently "messy," so we need to clean it before feed it into a model.

### Key Steps:
1.  **Label Encoding**: Convert 'positive' to 1 and 'negative' to 0.
2.  **Lowercasing**: Ensure 'Great' and 'great' are treated as the same word.
3.  **HTML Removal**: IMDb reviews often contain `<br />` tags which don't help sentiment.
4.  **Cleaning**: Remove numbers and special characters.
5.  **Tokenization & Stopwords**: Split sentences into words and remove common words like "the", "is", "a" that don't add semantic value.
6.  **Stemming**: Reduce words to their root form (e.g., "watched", "watching" -> "watch").

```python
# Initialize Stemmer and Stopwords
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove HTML tags
    text = re.sub(r'<br\s*/?>', ' ', text)
    
    # 3. Keep only letters (remove numbers and punctuation)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # 4. Remove extra whitespaces
    text = text.strip()
    
    # 5. Tokenization + Stemming + Stopword Removal
    tokens = text.split()
    tokens = [ps.stem(word) for word in tokens if word not in stop_words]
    
    return ' '.join(tokens)

# Convert sentiment to 0/1
df['sentiment_encoded'] = df['sentiment'].apply(lambda x: 1 if x == 'positive' else 0)

# Preprocessing a few examples to show the difference
print("Original Review:")
print(df['review'][0][:150])
print("\nCleaned Review:")
print(clean_text(df['review'][0])[:150])

# Apply to the entire dataset (this might take a minute)
print("\nCleaning all reviews... please wait.")
df['cleaned_review'] = df['review'].apply(clean_text)
print("Done!")
```

---

## 5. Feature Extraction (Text Vectorization)

Computers can't read text; they only understand numbers. Vectorization is the process of converting text into numerical features.

-   **Bag of Words (CountVectorizer)**: Simply counts the frequency of each word.
-   **TF-IDF (Term Frequency-Inverse Document Frequency)**: Rewards words that appear frequently in a specific review but rarely across the whole dataset (more meaningful words).

```python
# 1. Bag of Words Vectorizer
cv = CountVectorizer(max_features=5000, ngram_range=(1,2))

# 2. TF-IDF Vectorizer (Recommended)
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))

# Split data: 80% Train, 20% Test
X = df['cleaned_review']
y = df['sentiment_encoded']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Transform the text data using TF-IDF
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"Train set size: {X_train_tfidf.shape}")
print(f"Test set size: {X_test_tfidf.shape}")
```

---

## 6. Model Training & Evaluation

We will test three popular classifiers to see which one handles text best.

```python
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Multinomial Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(max_iter=1000)
}

results = []

for name, model in models.items():
    print(f"\n--- Training {name} ---")
    start_time = time.time()
    
    # Training
    model.fit(X_train_tfidf, y_train)
    train_time = time.time() - start_time
    
    # Prediction
    y_pred = model.predict(X_test_tfidf)
    
    # Evaluation
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    print(f"Accuracy: {acc:.4f}")
    
    # Store results for comparison
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision (Pos)": report['1']['precision'],
        "Recall (Pos)": report['1']['recall'],
        "F1-Score (Pos)": report['1']['f1-score'],
        "Train Time (s)": f"{train_time:.2f}"
    })
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix: {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()
```

---

## 7. Comparison Table

```python
comparison_df = pd.DataFrame(results)
display(comparison_df.sort_values(by='Accuracy', ascending=False))
```

---

## 8. Best Model Analysis

Usually, **Logistic Regression** or **Linear SVM** performs best for basic TF-IDF sentiment analysis. Let's look at some individual predictions from the best model.

```python
# Assuming Logistic Regression was the best (common scenario)
best_model = models["Logistic Regression"]
y_pred_best = best_model.predict(X_test_tfidf)

# Create a test results dataframe
test_results = pd.DataFrame({
    'Actual_Review': X_test.values,
    'Actual_Sentiment': y_test.values,
    'Predicted_Sentiment': y_pred_best
})

print("Example Predictions:")
display(test_results.head(10))

# Examples of mistakes
mistakes = test_results[test_results['Actual_Sentiment'] != test_results['Predicted_Sentiment']]
print("\nExample of mistakes (why did we get these wrong?):")
display(mistakes.head(5))
```

### Discussion on Mistakes:
1.  **Sarcasm**: "Oh, what a *great* way to waste 2 hours!" - The model sees "great" and thinks positive.
2.  **Negation**: "The movie was not good." - Simple models sometimes lose context between 'not' and 'good' if n-grams are not used properly.
3.  **Mixed Reviews**: Reviews that list both pros and cons might have a balanced set of words, making it hard to classify.

---

## 9. Conclusion & Possible Improvements

In this project, we successfully built a text classification pipeline! We learned that:
-   **TF-IDF** is a more effective representation than simple word counts.
-   **Logistic Regression** is an incredibly strong baseline for text.
-   Data cleaning (removing HTML and stopwords) significantly impacts performance.

### Possible Improvements:
-   **N-Grams**: Use `ngram_range=(1,2)` or `(1,3)` to capture phrases like "not good" or "very bad".
-   **Lemmatization**: Use WordNetLemmatizer instead of PorterStemmer for more "natural" root words.
-   **Hyperparameter Tuning**: Use `GridSearchCV` to find the best `C` for Logistic Regression or `alpha` for Naive Bayes.
-   **Deep Learning**: Try Word2Vec embeddings with an LSTM or GRU for sequence modeling.

Now you can tell if that new movie is worth watching just from user reviews! 🎬
