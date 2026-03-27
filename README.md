# AI-Based Spam Message Classifier

An end-to-end machine learning pipeline that classifies SMS messages as **spam** or **ham** (legitimate) with ~98.5% accuracy using two scikit-learn classifiers:

- **Multinomial Naive Bayes** — fast, probabilistic, excellent baseline
- **Linear SVM** (CalibratedClassifierCV) — highest accuracy, industry standard for text

---

## Project Structure

```
spam_classifier/
├── data/
│   └── spam.csv                   # UCI SMS Spam Collection (auto-downloaded)
├── models/
│   ├── nb_model.pkl               # Trained Naive Bayes model
│   ├── svm_model.pkl              # Trained Linear SVM model
│   └── tfidf_vectorizer.pkl       # Fitted TF-IDF vectorizer
├── plots/                         # Auto-generated evaluation plots
│   ├── class_distribution.png
│   ├── message_length_distribution.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   └── top_tfidf_features_spam.png
├── spam_classifier.py             # Full training pipeline
├── predict.py                     # CLI prediction interface
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the models

```bash
python spam_classifier.py
```

This single command will:

1. **Auto-download** the UCI SMS Spam Collection (5,574 messages) if `data/spam.csv` is not present
2. **Preprocess** all messages through the NLP pipeline
3. **Build** a TF-IDF feature matrix (5,000 features, unigrams + bigrams)
4. **Train** both Multinomial Naive Bayes and Linear SVM classifiers
5. **Evaluate** both models and print full metrics to the console
6. **Generate** 5 plots saved to `plots/`
7. **Save** all model artifacts to `models/`

Training takes approximately **1–3 minutes** on a typical machine.

### 3. Classify new messages (interactive CLI)

```bash
python predict.py
```

---

## Dataset

**UCI SMS Spam Collection** — 5,574 labeled SMS messages  
Source: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection

| Label | Count | Percentage |
|-------|-------|------------|
| Ham   | 4,827 | 86.6%      |
| Spam  |   747 | 13.4%      |

> **Manual dataset placement**: Place `spam.csv` in the `data/` directory with columns `label` (ham/spam) and `message`. Both UCI tab-separated and Kaggle comma-separated formats are supported.

---

## NLP Preprocessing Pipeline

Each raw SMS message passes through `preprocess_text()` in this order:

| Step | Operation | Example |
|------|-----------|---------|
| 1 | Lowercase | `"FREE PRIZE"` → `"free prize"` |
| 2 | Punctuation removal (regex) | `"call now!"` → `"call now"` |
| 3 | NLTK word_tokenize | `"free prize"` → `["free", "prize"]` |
| 4 | Stopword removal | `["you", "have", "won"]` → `["won"]` |
| 5 | Porter Stemming | `"winning"` → `"win"` |

---

## Feature Engineering

**TF-IDF Vectorization** (`TfidfVectorizer`) configured with:

- `max_features = 5000` — vocabulary cap
- `ngram_range = (1, 2)` — captures single words **and** two-word phrases
- `sublinear_tf = True` — log-normalised term frequency dampens outliers

---

## Model Architecture

### Multinomial Naive Bayes
- Assumes feature independence given class label
- Uses log-probabilities per feature per class
- Naturally suited for count/frequency data like TF-IDF

### Linear SVM (CalibratedClassifierCV)
- `LinearSVC` finds the maximum-margin hyperplane in TF-IDF feature space
- Wrapped in `CalibratedClassifierCV(cv=5)` via Platt scaling to produce
  calibrated probability outputs required for ROC-AUC scoring

---

## Expected Results

| Metric              | Naive Bayes | Linear SVM |
|---------------------|-------------|------------|
| Accuracy            | ~97.2%      | ~98.5%     |
| Precision (weighted)| ~97.4%      | ~98.5%     |
| Recall (weighted)   | ~97.2%      | ~98.5%     |
| F1-Score (weighted) | ~95.9%      | ~98.1%     |
| AUC-ROC             | >0.98       | >0.98      |

---

## Visualisations Generated

| File | Description |
|------|-------------|
| `class_distribution.png` | Bar chart — spam vs ham message counts |
| `message_length_distribution.png` | Overlapping histograms — character length by class |
| `confusion_matrices.png` | Side-by-side heatmaps for both classifiers |
| `roc_curves.png` | ROC curves for both models + AUC scores |
| `top_tfidf_features_spam.png` | Top 20 spam-indicative features (NB log-probabilities) |

---

## Programmatic Usage

```python
from predict import load_models, predict_message

# Load saved artifacts
nb_model, svm_model, vectorizer = load_models()

# Classify a message
label, confidence = predict_message(
    "Congratulations! You've won a £1,000 cash prize. Call NOW!",
    svm_model,
    vectorizer,
)
print(f"Prediction : {label}")        # → Spam
print(f"Confidence : {confidence:.2%}")  # → 99.xx%
```

---

## CLI Prediction Session Example

```
╔══════════════════════════════════════════════════════╗
║      AI Spam Message Classifier  —  Predict Mode     ║
╚══════════════════════════════════════════════════════╝

Loading models … Done.

Select classifier:
  [1] Multinomial Naive Bayes
  [2] Linear SVM             (recommended, higher accuracy)

Enter choice [1/2, default=2]: 2

Active classifier : Linear SVM
───────────────────────────────────────────────────────
Type a message to classify it.
Type 'switch' to change classifier, 'exit' to quit.
───────────────────────────────────────────────────────

Message > FREE entry to our £250 weekly competition. Text WIN to 80086.

  Result     : SPAM  [!]
  Confidence : ████████████████████  99.47%
  Model      : Linear SVM

Message > Are you coming to dinner tonight?

  Result     : HAM   [✓]
  Confidence : ████████████████████  99.81%
  Model      : Linear SVM

Message > exit
Goodbye!
```

---

## Key Design Decisions

- **Stratified split** preserves the 86/14 ham/spam ratio in both train and test sets
- **`sublinear_tf=True`** in TF-IDF reduces the influence of very frequent spam tokens
- **CalibratedClassifierCV** is necessary because LinearSVC lacks `predict_proba()`; Platt scaling produces well-calibrated probabilities
- **Weighted averages** in classification reports are used to correctly account for class imbalance
- **`matplotlib.use("Agg")`** ensures plots render correctly in headless/server environments

---

## Requirements

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.1.0
nltk>=3.7
matplotlib>=3.5.0
seaborn>=0.11.0
joblib>=1.1.0
```

Python 3.8+ recommended.
