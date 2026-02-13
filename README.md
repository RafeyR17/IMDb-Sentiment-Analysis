# IMDb Movie Review Sentiment Analyzer 🎬

An interactive web application and machine learning pipeline for performing binary sentiment classification on movie reviews using classical Natural Language Processing (NLP) techniques.

## Features

- **Interactive UI**: A sleek Streamlit-based web interface for real-time sentiment prediction.
- **Multiple Models**: Compare results from three different classifiers:
  - Logistic Regression
  - Multinomial Naive Bayes
  - Linear Support Vector Machine (SVM)
- **NLP Pipeline**: Full text preprocessing including lowercasing, HTML removal, stemming, and stopword filtering.
- **TF-IDF Vectorization**: Uses Term Frequency-Inverse Document Frequency to extract meaningful features from text.

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- `pip` (Python package installer)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/RafeyR17/IMDb-Sentiment-Analysis.git
   cd IMDb-Sentiment-Analysis
   ```

2. **Set up a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage

### Running the Web App
To launch the interactive Streamlit dashboard:
```bash
streamlit run app.py
```

### Running the Analysis Script
To run the one-off training and evaluation script:
```bash
python main.py
```

## 📊 Technical Overview

This project focuses on "classical" machine learning approaches for sentiment analysis:
1. **Preprocessing**: Text is cleaned using `NLTK` (Natural Language Toolkit) to remove noise and reduce words to their stems.
2. **Vectorization**: `TfidfVectorizer` converts the text into numerical features, capturing both unigrams and bigrams.
3. **Classification**: `scikit-learn` is used to train and evaluate performance across multiple linear models.

## 📄 License
This project is open-source and available under the MIT License.
