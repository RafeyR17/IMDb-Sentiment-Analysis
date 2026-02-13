import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
import os

# Page configuration
st.set_page_config(page_title="IMDb Sentiment Analyzer", page_icon="🎬", layout="wide")

# Custom CSS for a premium look
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stButton>button {
        background: linear-gradient(45deg, #FF4B2B, #FF416C);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 4px 15px rgba(255, 75, 43, 0.4);
    }
    .result-card {
        padding: 20px;
        border-radius: 10px;
        background-color: #1e2130;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Ensure NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Text cleaning function
@st.cache_data
def clean_text(text):
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'<br\s*/?>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.strip()
    tokens = text.split()
    tokens = [ps.stem(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Load data and train models (cached)
@st.cache_resource
def get_trained_models():
    dataset_path = 'IMDB Dataset.csv'
    if not os.path.exists(dataset_path):
        # Create sample data if file missing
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
            ] * 50,
            'sentiment': ['positive', 'negative', 'negative', 'positive', 'negative', 'neutral', 'positive', 'negative', 'positive', 'negative'] * 50
        }
        df = pd.DataFrame(data)
        df = df[df['sentiment'].isin(['positive', 'negative'])]
    else:
        df = pd.read_csv(dataset_path)
    
    df['sentiment_encoded'] = df['sentiment'].apply(lambda x: 1 if x == 'positive' else 0)
    df['cleaned_review'] = df['review'].apply(clean_text)
    
    X = df['cleaned_review']
    y = df['sentiment_encoded']
    
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X_tfidf = tfidf.fit_transform(X)
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000).fit(X_tfidf, y),
        "Multinomial Naive Bayes": MultinomialNB().fit(X_tfidf, y),
        "Linear SVM": LinearSVC(max_iter=1000).fit(X_tfidf, y)
    }
    return tfidf, models

# UI Layout
st.title("🎬 IMDb Sentiment Analyzer")
st.markdown("---")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Analyze your own review")
    user_input = st.text_area("Enter a movie review:", placeholder="Type something like 'This movie was fantastic!'", height=150)
    analyze_btn = st.button("Analyze Sentiment")

with col2:
    st.subheader("Project Info")
    st.info("""
    This app uses **TF-IDF Vectorization** and three different machine learning models to classify sentiments.
    
    **Models used:**
    - Logistic Regression 📈
    - Naive Bayes 📊
    - Linear SVM 🛡️
    """)

if analyze_btn and user_input:
    tfidf, models = get_trained_models()
    cleaned = clean_text(user_input)
    vec = tfidf.transform([cleaned])
    
    st.markdown("### Prediction Results")
    res_cols = st.columns(3)
    
    for i, (name, model) in enumerate(models.items()):
        pred = model.predict(vec)[0]
        sentiment = "Positive ✨" if pred == 1 else "Negative 💀"
        color = "#28a745" if pred == 1 else "#dc3545"
        
        with res_cols[i]:
            st.markdown(f"""
            <div class="result-card">
                <h4 style="margin-top:0;">{name}</h4>
                <p style="font-size: 20px; color: {color}; font-weight: bold;">{sentiment}</p>
            </div>
            """, unsafe_allow_html=True)

elif analyze_btn:
    st.warning("Please enter a review first!")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit and Scikit-Learn")
