# 🎬 Movie Review Sentiment Analysis (NLP)

A complete Natural Language Processing project that classifies movie reviews as **positive** or **negative**.
It covers the full classic NLP pipeline: text cleaning, negation handling, TF-IDF feature extraction,
training and comparing three machine learning models, evaluation with plots, a command-line predictor
and a small web demo.

```
"The acting was superb and the story was gripping!"   →  😊 POSITIVE
"I didn't like it. The plot was boring."              →  😞 NEGATIVE
```

---

## ✨ Features

- **Custom text preprocessing** (no heavy NLP libraries needed): lowercasing, HTML and URL removal,
  contraction expansion, stopword removal and **negation handling** (`"not good"` → `not_good`)
- **TF-IDF** features with unigrams and bigrams
- **Three models compared**: Multinomial Naive Bayes, Logistic Regression, Linear SVM
- **Evaluation**: accuracy, F1 score, 5-fold cross-validation, classification report, confusion matrix
- **Explainability**: plot of the words that push a review most towards positive or negative
- **Two datasets**: a small bundled sample (runs in seconds) and the full **IMDB 50,000 reviews** dataset
- **CLI predictor** and a **Streamlit web app**
- **Unit tests** with pytest

---

## 📁 Project Structure

```
Nlp/
├── data/
│   └── sample_reviews.csv     # 80 labelled reviews for a quick demo
├── src/
│   ├── preprocess.py          # text cleaning + negation handling
│   ├── data_loader.py         # loads sample data / downloads IMDB dataset
│   ├── train.py               # trains & compares models, saves best one + plots
│   └── predict.py             # predict sentiment of new text
├── tests/                     # pytest unit tests
├── models/                    # trained model is saved here
├── results/                   # metrics.json and plots
├── app.py                     # Streamlit web demo
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone and install

```bash
git clone https://github.com/DivaQueen-dev/Nlp.git
cd Nlp
pip install -r requirements.txt
```

### 2. Train

Quick run on the small bundled dataset (a few seconds):

```bash
python -m src.train
```

Full run on the IMDB dataset (downloads ~80 MB the first time, takes a few minutes):

```bash
python -m src.train --data imdb
```

This prints the scores of each model, saves the best one to `models/sentiment_model.joblib`
and writes plots and metrics to `results/`.

### 3. Predict

```bash
python -m src.predict "This movie was absolutely wonderful!"
# prints the label and confidence, e.g.  😊 POSITIVE (confidence ...)

python -m src.predict          # interactive mode
```

### 4. Web demo (optional)

```bash
streamlit run app.py
```

### 5. Run tests

```bash
python -m pytest -v
```

---

## 🧠 How It Works

### 1. Preprocessing (`src/preprocess.py`)

| Step | Example |
|------|---------|
| Original | `I didn't like this movie at all.<br /><br />The acting was NOT good!` |
| Lowercase, remove HTML | `i didn't like this movie at all. the acting was not good!` |
| Expand contractions | `i did not like this movie at all. the acting was not good!` |
| Remove stopwords + negation handling | **`not_like acting not_good`** |

**Why negation handling matters:** a plain bag-of-words model sees `"not good"` as containing the word
`good`, which is positive. By joining the negation to the next words (`not_good`), the model learns
that this phrase is negative. Negation stops at punctuation, so in `"Not bad. The acting was great"`
the word `great` stays positive.

### 2. Feature extraction: TF-IDF

Each review becomes a vector where every word (and every 2-word phrase) gets a weight:

- **TF** (term frequency): how often the word appears in this review
- **IDF** (inverse document frequency): words that appear in almost every review (like "story") get a
  low weight, and distinctive words (like "masterpiece") get a high weight

### 3. Models

| Model | Idea |
|-------|------|
| **Multinomial Naive Bayes** | Probabilistic model using Bayes' theorem; fast and a strong baseline for text |
| **Logistic Regression** | Learns one weight per word; the weighted sum gives the probability of a positive review |
| **Linear SVM** | Finds the boundary that separates positive and negative reviews with the widest margin |

All three are trained with the same TF-IDF pipeline, compared on a held-out test set (20%) and with
5-fold cross-validation. The model with the best F1 score is saved.

---

## 📊 Results

> The plots below are created by `python -m src.train`. Run it with `--data imdb`
> to get the full-dataset results, then commit the updated `results/` folder.

The 80-review sample dataset is only for quickly checking that everything works, so its scores are
low (around 60 to 75%) and it can get simple reviews wrong. Train on IMDB for a model you can rely on. On the full IMDB dataset, TF-IDF with a linear model usually
reaches about **88 to 90% accuracy**.

| Model comparison | Confusion matrix |
|:---:|:---:|
| ![Model comparison](results/model_comparison.png) | ![Confusion matrix](results/confusion_matrix.png) |

**Most influential words learned by the model:**

![Top words](results/top_words.png)

---

## 🔮 Future Improvements

- Fine-tune a transformer model (e.g. DistilBERT) and compare with the classic models
- Add word embeddings (Word2Vec / GloVe) with an LSTM
- Multi-class sentiment (1 to 5 stars)
- Aspect-based sentiment (acting, story, music separately)

---

## 📚 Dataset

- **Sample data**: 80 short reviews written for this project (40 positive, 40 negative)
- **IMDB**: [Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) by
  Maas et al. (2011), 50,000 reviews with balanced positive and negative labels

## 🛠️ Tech Stack

Python · scikit-learn · pandas · NumPy · Matplotlib · Streamlit · pytest

## 📄 License

MIT
