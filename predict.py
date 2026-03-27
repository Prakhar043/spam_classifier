"""
predict.py
==========
CLI prediction interface for the Spam Message Classifier.

Usage:
    python predict.py

Prerequisites:
    Run `python spam_classifier.py` first to train and save the models.
"""

import os
import sys

import joblib

# ── Resolve paths relative to this script's location ───────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Add spam_classifier directory to path so we can import preprocess_text
sys.path.insert(0, BASE_DIR)

# Import the shared preprocessing function from the pipeline module.
# Module-level code in spam_classifier.py (NLTK downloads, stemmer init)
# will run once on import – this is intentional and side-effect safe.
from spam_classifier import preprocess_text


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_models():
    """
    Load the two trained classifiers and the TF-IDF vectorizer from disk.

    Returns:
        Tuple (nb_model, svm_model, vectorizer)

    Raises:
        SystemExit if any model file is missing (trains first reminder shown).
    """
    nb_path  = os.path.join(MODELS_DIR, "nb_model.pkl")
    svm_path = os.path.join(MODELS_DIR, "svm_model.pkl")
    vec_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")

    missing = [p for p in [nb_path, svm_path, vec_path] if not os.path.exists(p)]
    if missing:
        print("\n[ERROR] The following model file(s) were not found:")
        for p in missing:
            print(f"  - {p}")
        print("\nPlease run the training pipeline first:")
        print("    python spam_classifier.py\n")
        sys.exit(1)

    nb_model   = joblib.load(nb_path)
    svm_model  = joblib.load(svm_path)
    vectorizer = joblib.load(vec_path)
    return nb_model, svm_model, vectorizer


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION INTERFACE
# ═══════════════════════════════════════════════════════════════════════════════

def predict_message(text: str, model, vectorizer) -> tuple:
    """
    Classify a single raw SMS message.

    Pipeline:
        1. Preprocess the raw text (lower → strip punctuation → tokenise →
           remove stopwords → Porter stemming).
        2. Transform the cleaned text using the saved TF-IDF vectorizer.
        3. Predict the class label and retrieve the confidence probability.

    Args:
        text       : Raw input SMS string.
        model      : Fitted scikit-learn classifier (NB or SVM).
        vectorizer : Fitted TfidfVectorizer used during training.

    Returns:
        (label, confidence) where label ∈ {"Spam", "Ham"} and
        confidence ∈ [0.0, 1.0] (probability of the predicted class).
    """
    # Step 1 – Apply the same NLP preprocessing used during training
    cleaned = preprocess_text(text)

    # Step 2 – Convert to TF-IDF feature vector (sparse matrix, 1 row)
    features = vectorizer.transform([cleaned])

    # Step 3 – Predict and extract probability for the predicted class
    prediction = model.predict(features)[0]          # 0 = ham, 1 = spam
    probabilities = model.predict_proba(features)[0] # [P(ham), P(spam)]
    confidence = float(probabilities[prediction])

    label = "Spam" if prediction == 1 else "Ham"
    return label, confidence


# ═══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def _print_banner() -> None:
    print()
    print("=" * 54)
    print("      AI Spam Message Classifier - Predict Mode")
    print("=" * 54)


def _choose_model(nb_model, svm_model):
    """Interactive prompt to let the user choose a classifier."""
    print("\nSelect classifier:")
    print("  [1] Multinomial Naive Bayes")
    print("  [2] Linear SVM             (recommended, higher accuracy)")
    print()

    while True:
        choice = input("Enter choice [1/2, default=2]: ").strip()
        if choice == "1":
            return nb_model, "Multinomial Naive Bayes"
        elif choice in ("", "2"):
            return svm_model, "Linear SVM"
        else:
            print("  Invalid choice. Please enter 1 or 2.")


def main() -> None:
    _print_banner()

    # Load models
    print("\nLoading models ... ", end="", flush=True)
    nb_model, svm_model, vectorizer = load_models()
    print("Done.\n")

    # Classifier selection
    model, model_name = _choose_model(nb_model, svm_model)

    print(f"\nActive classifier : {model_name}")
    print("-" * 55)
    print("Type a message to classify it.")
    print("Type 'switch' to change classifier, 'exit' to quit.")
    print("-" * 55 + "\n")

    # ── Interactive prediction loop ─────────────────────────────────────────
    while True:
        try:
            raw_input_text = input("Message > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        # Control commands
        if raw_input_text.lower() == "exit":
            print("Goodbye!")
            break

        if raw_input_text.lower() == "switch":
            model, model_name = _choose_model(nb_model, svm_model)
            print(f"  Switched to: {model_name}\n")
            continue

        if not raw_input_text:
            print("  (empty input – please enter a message)\n")
            continue

        # Classify
        label, confidence = predict_message(raw_input_text, model, vectorizer)

        # Display result
        indicator = "SPAM  [!]" if label == "Spam" else "HAM   [OK]"
        bar_len   = int(confidence * 20)
        bar       = "█" * bar_len + "░" * (20 - bar_len)

        print(f"\n  Result     : {indicator}")
        print(f"  Confidence : {bar}  {confidence:.2%}")
        print(f"  Model      : {model_name}")
        print()


# ── Example usage (importable function demo) ───────────────────────────────

def demo() -> None:
    """
    Quick demo showing how to use predict_message() programmatically.

    Example:
        from predict import load_models, predict_message

        nb_model, svm_model, vectorizer = load_models()
        label, conf = predict_message(
            "Congratulations! You've won a £1,000 cash prize. Call NOW!",
            svm_model, vectorizer,
        )
        print(f"{label}  ({conf:.2%})")   # → Spam (99.xx%)
    """
    nb_model, svm_model, vectorizer = load_models()

    test_messages = [
        "Congratulations! You've won a £1,000 cash prize. Claim now, call 09061743810.",
        "Hey, are we still meeting for lunch tomorrow? Let me know!",
        "FREE entry to our £250 weekly competition. Text WIN to 80086. T&Cs apply.",
        "Can you pick up some milk on your way home?",
        "URGENT: Your mobile account has been compromised. Click here immediately.",
    ]

    print("\n-- Demo Predictions (Linear SVM) ----------------------")
    for msg in test_messages:
        label, conf = predict_message(msg, svm_model, vectorizer)
        tag = "[SPAM]" if label == "Spam" else "[HAM ]"
        short_msg = msg[:55] + "…" if len(msg) > 55 else msg
        print(f"  {tag}  {conf:.2%}  {short_msg!r}")
    print()


if __name__ == "__main__":
    main()
