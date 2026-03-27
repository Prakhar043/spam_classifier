"""
spam_classifier.py
==================
End-to-end AI-based SMS Spam Classifier pipeline.

Steps:
  1. Auto-download / load the UCI SMS Spam Collection dataset
  2. Exploratory visualisations (class distribution, message length)
  3. NLP text preprocessing (lower → strip punctuation → tokenise →
     remove stopwords → Porter stemming)
  4. TF-IDF feature engineering  (max 5 000 features, unigrams + bigrams)
  5. Stratified 80/20 train-test split
  6. Train Multinomial Naive Bayes
  7. Train Linear SVM wrapped in CalibratedClassifierCV
  8. Evaluate both models (accuracy, classification report, AUC-ROC)
  9. Generate evaluation plots (confusion matrices, ROC curves, top features)
 10. Save models and vectorizer with joblib
 11. Print a side-by-side comparison summary table
"""

import os
import re
import sys
import warnings
import zipfile
import urllib.request

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for all envs)
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# 0.  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR  = os.path.join(BASE_DIR, "plots")
DATA_PATH  = os.path.join(DATA_DIR, "spam.csv")

RANDOM_STATE = 42
TEST_SIZE    = 0.20
MAX_FEATURES = 5000
NGRAM_RANGE  = (1, 2)

# UCI SMS Spam Collection download URL
DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00228/smsspamcollection.zip"
)

# Ensure all required directories exist
for _dir in [DATA_DIR, MODELS_DIR, PLOTS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 1.  NLTK RESOURCE DOWNLOADS
# ═══════════════════════════════════════════════════════════════════════════════
print("Downloading NLTK resources ...")
for _pkg in ["stopwords", "punkt", "punkt_tab"]:
    nltk.download(_pkg, quiet=True)

# Module-level preprocessing objects (shared with predict.py via import)
_stemmer    = PorterStemmer()
_stop_words = set(stopwords.words("english"))

# ═══════════════════════════════════════════════════════════════════════════════
# 2.  DATASET LOADING & AUTO-DOWNLOAD
# ═══════════════════════════════════════════════════════════════════════════════

def _download_dataset() -> None:
    """
    Download the UCI SMS Spam Collection zip, extract the raw file,
    convert it to spam.csv, and clean up the temporary zip.
    """
    print("  Dataset not found - downloading from UCI ML Repository ...")
    zip_path = os.path.join(DATA_DIR, "_sms_tmp.zip")

    try:
        urllib.request.urlretrieve(DATASET_URL, zip_path)
    except Exception as exc:
        print(f"\n[ERROR] Download failed: {exc}")
        print("  Please manually download the dataset from:")
        print("  https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection")
        print(f"  and save it as '{DATA_PATH}' with columns: label, message")
        sys.exit(1)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

    # The archive contains a tab-separated file named 'SMSSpamCollection'
    raw_path = os.path.join(DATA_DIR, "SMSSpamCollection")
    if not os.path.exists(raw_path):
        # Fallback: pick the first non-zip extracted file
        for name in os.listdir(DATA_DIR):
            if not name.endswith(".zip") and not name.endswith(".csv"):
                raw_path = os.path.join(DATA_DIR, name)
                break

    df = pd.read_csv(
        raw_path, sep="\t", header=None,
        names=["label", "message"], encoding="latin-1",
    )
    df.to_csv(DATA_PATH, index=False)

    # Clean up temporary files
    os.remove(zip_path)
    if os.path.exists(os.path.join(DATA_DIR, "SMSSpamCollection")):
        os.remove(os.path.join(DATA_DIR, "SMSSpamCollection"))
    if os.path.exists(os.path.join(DATA_DIR, "readme")):
        os.remove(os.path.join(DATA_DIR, "readme"))

    print(f"  Dataset saved -> {DATA_PATH}")


def load_dataset() -> pd.DataFrame:
    """
    Load spam.csv into a DataFrame.
    Auto-downloads the file from UCI if it is not present.

    Returns:
        df with columns: label (ham/spam), message, label_enc (0/1), msg_length
    """
    if not os.path.exists(DATA_PATH):
        _download_dataset()

    # Handle both standard (label/message) and Kaggle (v1/v2/…) formats
    try:
        df = pd.read_csv(DATA_PATH, encoding="latin-1")
        if "v1" in df.columns:                        # Kaggle export
            df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
        elif list(df.columns[:2]) != ["label", "message"]:
            df = df.iloc[:, :2]
            df.columns = ["label", "message"]
    except Exception:
        df = pd.read_csv(
            DATA_PATH, sep="\t", header=None,
            names=["label", "message"], encoding="latin-1",
        )

    df.dropna(subset=["label", "message"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Encode labels: spam → 1, ham → 0
    df["label_enc"] = df["label"].map({"spam": 1, "ham": 0}).astype(int)

    # Feature used in EDA visualisation
    df["msg_length"] = df["message"].apply(len)

    print(f"\n{'='*52}")
    print(f"  Dataset loaded : {len(df):,} messages")
    print(f"  Ham  (0)       : {(df['label_enc'] == 0).sum():,}")
    print(f"  Spam (1)       : {(df['label_enc'] == 1).sum():,}")
    print(f"{'='*52}\n")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  TEXT PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_text(text: str) -> str:
    """
    Clean a raw SMS message through the full NLP pipeline:

    1. Lowercase the entire string.
    2. Remove punctuation / non-alphanumeric characters with regex.
    3. Tokenise with NLTK word_tokenize.
    4. Remove English stopwords.
    5. Apply Porter stemming to surviving alphabetic tokens.

    Args:
        text: Raw SMS string.

    Returns:
        Single space-joined string of stemmed tokens.
    """
    # Step 1 – Lowercase
    text = text.lower()

    # Step 2 – Strip punctuation (keep alphanumeric + spaces)
    text = re.sub(r"[^\w\s]", "", text)

    # Step 3 – Tokenise
    tokens = word_tokenize(text)

    # Step 4 & 5 – Stopword removal + Porter stemming (alphabetic tokens only)
    tokens = [
        _stemmer.stem(tok)
        for tok in tokens
        if tok.isalpha() and tok not in _stop_words
    ]

    return " ".join(tokens)


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  VISUALISATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def _save(fig: plt.Figure, filename: str) -> None:
    """Save figure to the plots directory and close it."""
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {path}")


def plot_class_distribution(df: pd.DataFrame) -> None:
    """
    Visualisation 1: Bar chart showing the count of ham vs spam messages.
    Highlights the class imbalance present in the dataset.
    """
    counts = df["label"].value_counts()           # ham first (alphabetical)
    colors = ["steelblue", "tomato"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", width=0.5)

    # Annotate bar heights
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 40,
            f"{val:,}",
            ha="center", va="bottom", fontweight="bold", fontsize=11,
        )

    ax.set_title("Class Distribution: Ham vs Spam", fontsize=14, fontweight="bold")
    ax.set_xlabel("Label", fontsize=12)
    ax.set_ylabel("Message Count", fontsize=12)
    ax.set_ylim(0, counts.values.max() * 1.15)
    ax.spines[["top", "right"]].set_visible(False)

    _save(fig, "class_distribution.png")


def plot_message_length_distribution(df: pd.DataFrame) -> None:
    """
    Visualisation 2: Overlapping histogram of character length for ham vs spam.
    Spam messages tend to be longer (more promotional content).
    """
    fig, ax = plt.subplots(figsize=(9, 4))

    df.loc[df["label"] == "ham", "msg_length"].plot(
        kind="hist", bins=60, alpha=0.65, color="steelblue", label="Ham", ax=ax,
    )
    df.loc[df["label"] == "spam", "msg_length"].plot(
        kind="hist", bins=60, alpha=0.65, color="tomato", label="Spam", ax=ax,
    )

    ax.set_title("Message Length Distribution: Ham vs Spam", fontsize=14, fontweight="bold")
    ax.set_xlabel("Message Length (characters)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.legend(fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)

    _save(fig, "message_length_distribution.png")


def plot_confusion_matrices(
    y_test: np.ndarray,
    nb_pred: np.ndarray,
    svm_pred: np.ndarray,
) -> None:
    """
    Visualisation 3: Side-by-side seaborn heatmaps for the confusion matrices
    of both classifiers (Naive Bayes left, Linear SVM right).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Confusion Matrices", fontsize=15, fontweight="bold", y=1.01)

    for ax, preds, title in zip(
        axes,
        [nb_pred, svm_pred],
        ["Multinomial Naive Bayes", "Linear SVM"],
    ):
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Ham", "Spam"],
            yticklabels=["Ham", "Spam"],
            linewidths=0.5,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)

    plt.tight_layout()
    _save(fig, "confusion_matrices.png")


def plot_roc_curves(
    y_test: np.ndarray,
    nb_proba: np.ndarray,
    svm_proba: np.ndarray,
) -> None:
    """
    Visualisation 4: ROC curves for both classifiers on the same axes.
    Each curve is annotated with its AUC score.
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    for proba, label, color in [
        (nb_proba,  "Multinomial Naive Bayes", "steelblue"),
        (svm_proba, "Linear SVM",              "tomato"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, proba[:, 1])
        auc = roc_auc_score(y_test, proba[:, 1])
        ax.plot(fpr, tpr, color=color, lw=2.5,
                label=f"{label}  (AUC = {auc:.4f})")

    # Random classifier baseline
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")

    ax.set_title("ROC Curves – Spam Classification", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.legend(loc="lower right", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)

    _save(fig, "roc_curves.png")


def plot_top_tfidf_features(
    nb_model: MultinomialNB,
    vectorizer: TfidfVectorizer,
    n: int = 20,
) -> None:
    """
    Visualisation 5: Horizontal bar chart of the top-N TF-IDF features
    for the spam class, ranked by Naive Bayes log-probability.
    Higher log-probability → more associated with spam.
    """
    feature_names = np.array(vectorizer.get_feature_names_out())

    # feature_log_prob_[1] = log-probabilities for the spam class
    spam_log_probs = nb_model.feature_log_prob_[1]
    top_idx = np.argsort(spam_log_probs)[-n:][::-1]   # descending order

    top_features  = feature_names[top_idx]
    top_log_probs = spam_log_probs[top_idx]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.Reds(np.linspace(0.4, 0.9, n))[::-1]
    bars = ax.barh(top_features[::-1], top_log_probs[::-1], color=colors)

    ax.set_title(
        f"Top {n} TF-IDF Features for Spam Class\n(Naive Bayes Log-Probabilities)",
        fontsize=13, fontweight="bold",
    )
    ax.set_xlabel("Log Probability", fontsize=12)
    ax.set_ylabel("Feature (token / bigram)", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)

    _save(fig, "top_tfidf_features_spam.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:

    # ── 5.1  Load dataset ───────────────────────────────────────────────────
    df = load_dataset()

    # ── 5.2  EDA visualisations ─────────────────────────────────────────────
    print("Generating EDA plots ...")
    plot_class_distribution(df)
    plot_message_length_distribution(df)

    # ── 5.3  Preprocess all messages ────────────────────────────────────────
    print("\nPreprocessing messages (NLP pipeline) ...")
    df["clean_message"] = df["message"].apply(preprocess_text)
    print(f"  Preprocessing complete. Sample:")
    print(f"    Original : {df['message'].iloc[0]}")
    print(f"    Cleaned  : {df['clean_message'].iloc[0]}\n")

    # ── 5.4  TF-IDF feature engineering ────────────────────────────────────
    print("Building TF-IDF feature matrix ...")
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,       # unigrams + bigrams
        sublinear_tf=True,             # apply log(1+tf) scaling
    )
    X = vectorizer.fit_transform(df["clean_message"])
    y = df["label_enc"].values
    print(f"  Feature matrix shape : {X.shape}  (messages × TF-IDF features)")

    # ── 5.5  Stratified train / test split ─────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,                    # preserve spam/ham ratio
    )
    print(f"  Train : {X_train.shape[0]:,} messages")
    print(f"  Test  : {X_test.shape[0]:,} messages\n")

    # ── 5.6  Train Multinomial Naive Bayes ──────────────────────────────────
    print("Training Multinomial Naive Bayes ...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    print("  Done.")

    # ── 5.7  Train Linear SVM (with probability calibration) ────────────────
    print("Training Linear SVM with CalibratedClassifierCV ...")
    _svm_base = LinearSVC(
        random_state=RANDOM_STATE,
        max_iter=2000,
        C=1.0,                         # regularisation strength
    )
    # CalibratedClassifierCV adds predict_proba() needed for ROC-AUC
    svm_model = CalibratedClassifierCV(_svm_base, cv=5)
    svm_model.fit(X_train, y_train)
    print("  Done.\n")

    # ── 5.8  Generate predictions and probabilities ─────────────────────────
    nb_pred   = nb_model.predict(X_test)
    nb_proba  = nb_model.predict_proba(X_test)    # shape (n, 2)

    svm_pred  = svm_model.predict(X_test)
    svm_proba = svm_model.predict_proba(X_test)   # shape (n, 2)

    # ── 5.9  Evaluation metrics ─────────────────────────────────────────────
    nb_acc  = accuracy_score(y_test, nb_pred)
    svm_acc = accuracy_score(y_test, svm_pred)
    nb_auc  = roc_auc_score(y_test, nb_proba[:, 1])
    svm_auc = roc_auc_score(y_test, svm_proba[:, 1])

    nb_report  = classification_report(y_test, nb_pred,
                                       target_names=["Ham", "Spam"],
                                       output_dict=True)
    svm_report = classification_report(y_test, svm_pred,
                                       target_names=["Ham", "Spam"],
                                       output_dict=True)

    print("=" * 60)
    print("  MULTINOMIAL NAIVE BAYES - EVALUATION")
    print("=" * 60)
    print(f"  Accuracy  : {nb_acc:.4f}")
    print(f"  AUC-ROC   : {nb_auc:.4f}")
    print("\n" + classification_report(y_test, nb_pred, target_names=["Ham", "Spam"]))

    print("=" * 60)
    print("  LINEAR SVM - EVALUATION")
    print("=" * 60)
    print(f"  Accuracy  : {svm_acc:.4f}")
    print(f"  AUC-ROC   : {svm_auc:.4f}")
    print("\n" + classification_report(y_test, svm_pred, target_names=["Ham", "Spam"]))

    # ── 5.10  Evaluation plots ──────────────────────────────────────────────
    print("Generating evaluation plots ...")
    plot_confusion_matrices(y_test, nb_pred, svm_pred)
    plot_roc_curves(y_test, nb_proba, svm_proba)
    plot_top_tfidf_features(nb_model, vectorizer)

    # ── 5.11  Side-by-side comparison table ────────────────────────────────
    nb_f1  = nb_report["weighted avg"]["f1-score"]
    svm_f1 = svm_report["weighted avg"]["f1-score"]
    nb_prec  = nb_report["weighted avg"]["precision"]
    svm_prec = svm_report["weighted avg"]["precision"]
    nb_rec   = nb_report["weighted avg"]["recall"]
    svm_rec  = svm_report["weighted avg"]["recall"]

    print("\n" + "=" * 62)
    print(f"  {'MODEL COMPARISON SUMMARY':^58}")
    print("=" * 62)
    print(f"  {'Metric':<24} {'Naive Bayes':>16} {'Linear SVM':>16}")
    print("-" * 62)
    print(f"  {'Accuracy':<24} {nb_acc:>16.4f} {svm_acc:>16.4f}")
    print(f"  {'Precision (weighted)':<24} {nb_prec:>16.4f} {svm_prec:>16.4f}")
    print(f"  {'Recall (weighted)':<24} {nb_rec:>16.4f} {svm_rec:>16.4f}")
    print(f"  {'F1-Score (weighted)':<24} {nb_f1:>16.4f} {svm_f1:>16.4f}")
    print(f"  {'AUC-ROC':<24} {nb_auc:>16.4f} {svm_auc:>16.4f}")
    print("=" * 62)

    # ── 5.12  Save models and vectorizer ────────────────────────────────────
    print("\nSaving models and vectorizer ...")
    joblib.dump(nb_model,   os.path.join(MODELS_DIR, "nb_model.pkl"))
    joblib.dump(svm_model,  os.path.join(MODELS_DIR, "svm_model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
    print("  nb_model.pkl          OK")
    print("  svm_model.pkl         OK")
    print("  tfidf_vectorizer.pkl  OK")
    print(f"\nAll artifacts saved in -> {MODELS_DIR}")
    print(f"All plots saved in     -> {PLOTS_DIR}")
    print("\nPipeline complete. Run `python predict.py` to classify new messages.")


if __name__ == "__main__":
    main()
