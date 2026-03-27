"""
app.py
======
Flask web application for the AI-Based Spam Message Classifier.

Endpoints:
  GET  /           - Serve the main classifier web interface
  POST /predict    - Classify a message (JSON API)
  GET  /health     - Health-check (models loaded status)

Usage:
  python app.py
  Then open http://127.0.0.1:5000 in your browser.

Prerequisites:
  Run `python spam_classifier.py` first to train and save the models.
"""

from __future__ import annotations

import os
import sys
import threading
import subprocess
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Ensure spam_classifier.py is importable (shared preprocess_text function)
sys.path.insert(0, BASE_DIR)

import joblib
from flask import Flask, render_template, request, jsonify

# Import the shared NLP preprocessing pipeline from the training module.
# This triggers NLTK downloads + stemmer/stopword initialisation once at startup.
from spam_classifier import preprocess_text

app = Flask(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# STATIC METADATA
# ═══════════════════════════════════════════════════════════════════════════════

# Expected performance figures (from training evaluation)
MODEL_META: dict[str, dict] = {
    "nb": {
        "name":        "Multinomial Naive Bayes",
        "short":       "Naive Bayes",
        "accuracy":    97.2,
        "f1":          95.9,
        "auc":         0.986,
        "description": "Probabilistic classifier. Extremely fast, memory-efficient, "
                       "great baseline for text classification.",
    },
    "svm": {
        "name":        "Linear SVM",
        "short":       "Linear SVM",
        "accuracy":    98.5,
        "f1":          98.1,
        "auc":         0.989,
        "description": "Maximum-margin classifier. State-of-the-art accuracy for "
                       "high-dimensional sparse text data.",
    },
}

# Pre-built sample messages for the quick-test panel
SAMPLE_MESSAGES = [
    {
        "text": "Congratulations! You've won a FREE £1,000 cash prize. "
                "Call 0800-WINNER now to claim before midnight!",
        "type": "spam",
    },
    {
        "text": "Hey, are we still on for lunch tomorrow? "
                "Let me know what time works for you!",
        "type": "ham",
    },
    {
        "text": "URGENT: Your mobile account has been compromised. "
                "Click the link immediately to restore access.",
        "type": "spam",
    },
    {
        "text": "Can you please pick up some groceries on your way home? "
                "We need milk, bread, and eggs.",
        "type": "ham",
    },
    {
        "text": "FREE entry! Win a brand new iPhone 15. "
                "Text WIN to 80085. Standard Ts&Cs apply.",
        "type": "spam",
    },
    {
        "text": "Don't forget we have a team meeting at 3pm today. "
                "I've sent the agenda to your email.",
        "type": "ham",
    },
    {
        "text": "You have been specially selected for a £500 Tesco voucher. "
                "Reply YES to claim your reward now!",
        "type": "spam",
    },
    {
        "text": "Good morning! How are you doing? "
                "Really looking forward to catching up this weekend.",
        "type": "ham",
    },
]


class TrainingManager:
    """Manage background training process with start/stop/continue controls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._status = "idle"
        self._logs: list[str] = []
        self._started_at: str | None = None
        self._ended_at: str | None = None

    def _append(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._logs.append(f"[{ts}] {message}")
        # Keep log buffer bounded
        if len(self._logs) > 200:
            self._logs = self._logs[-200:]

    def start(self, continue_mode: bool = False) -> tuple[bool, str]:
        with self._lock:
            if self._status == "running":
                return False, "Training is already running."

            script_path = os.path.join(BASE_DIR, "spam_classifier.py")
            self._status = "running"
            self._started_at = datetime.now().isoformat(timespec="seconds")
            self._ended_at = None
            if not continue_mode:
                self._logs = []
                self._append("Starting fresh training run.")
            else:
                self._append("Continuing training run.")

            self._process = subprocess.Popen(
                [sys.executable, script_path],
                cwd=BASE_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

        watcher = threading.Thread(target=self._watch, daemon=True)
        watcher.start()
        return True, "Training started."

    def _watch(self) -> None:
        global nb_model, svm_model, vectorizer, MODELS_READY

        proc = self._process
        if not proc or not proc.stdout:
            return

        for line in proc.stdout:
            self._append(line.rstrip())

        exit_code = proc.wait()
        with self._lock:
            self._ended_at = datetime.now().isoformat(timespec="seconds")
            self._process = None
            if exit_code == 0:
                nb_model, svm_model, vectorizer = _load_models()
                MODELS_READY = nb_model is not None
                self._status = "completed" if MODELS_READY else "failed"
                self._append("Training completed successfully.")
            elif self._status == "stopped":
                self._append("Training stopped by user.")
            else:
                self._status = "failed"
                self._append(f"Training failed with exit code {exit_code}.")

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            if self._status != "running" or not self._process:
                return False, "No running training process."
            self._status = "stopped"
            self._process.terminate()
            self._append("Stop requested. Terminating process...")
            return True, "Training stop requested."

    def status(self) -> dict:
        with self._lock:
            return {
                "status": self._status,
                "running": self._status == "running",
                "started_at": self._started_at,
                "ended_at": self._ended_at,
                "logs": self._logs[-40:],
            }


training_manager = TrainingManager()

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING (at startup)
# ═══════════════════════════════════════════════════════════════════════════════

def _load_models():
    """
    Attempt to load all three saved artifacts from the models/ directory.
    Returns (nb_model, svm_model, vectorizer) or (None, None, None) if any
    file is missing - so the app still starts even without trained models.
    """
    paths = {
        "nb":  os.path.join(MODELS_DIR, "nb_model.pkl"),
        "svm": os.path.join(MODELS_DIR, "svm_model.pkl"),
        "vec": os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"),
    }

    if not all(os.path.exists(p) for p in paths.values()):
        return None, None, None

    nb  = joblib.load(paths["nb"])
    svm = joblib.load(paths["svm"])
    vec = joblib.load(paths["vec"])
    return nb, svm, vec


print("\n" + "=" * 52)
print("  AI Spam Classifier - Web Interface")
print("=" * 52)
print("\nLoading model artifacts ...")
nb_model, svm_model, vectorizer = _load_models()
MODELS_READY = nb_model is not None

if MODELS_READY:
    print("  nb_model.pkl          OK")
    print("  svm_model.pkl         OK")
    print("  tfidf_vectorizer.pkl  OK")
    print("\nAll models loaded. Ready to serve.\n")
else:
    print("\n  [WARNING] Model files not found in models/")
    print("  The web UI will start but classification will be disabled.")
    print("  To fix: python spam_classifier.py\n")

# ═══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Render the main single-page classifier interface."""
    return render_template(
        "index.html",
        models_ready=MODELS_READY,
        sample_messages=SAMPLE_MESSAGES,
        model_meta=MODEL_META,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """
    Classify a single SMS message.

    Request body (JSON):
        { "message": "<raw text>", "model": "svm" | "nb" }

    Response (JSON):
        {
          "label":            "Spam" | "Ham",
          "is_spam":          true | false,
          "confidence":       float (0-100),
          "spam_probability": float (0-100),
          "ham_probability":  float (0-100),
          "model_used":       str,
          "cleaned_text":     str
        }
    """
    # Guard: models must be loaded before predictions can be made
    if not MODELS_READY:
        return jsonify({
            "error": "Models are not trained yet. "
                     "Run `python spam_classifier.py` to train them."
        }), 503

    # Parse request body
    payload    = request.get_json(force=True, silent=True) or {}
    message    = payload.get("message", "").strip()
    model_type = payload.get("model", "svm")

    if not message:
        return jsonify({"error": "Please provide a message to classify."}), 400

    if model_type not in MODEL_META:
        return jsonify({"error": f"Unknown model '{model_type}'. Use 'nb' or 'svm'."}), 400

    # Select classifier
    model      = svm_model if model_type == "svm" else nb_model
    model_name = MODEL_META[model_type]["name"]

    # NLP pipeline -> feature vector -> prediction
    cleaned       = preprocess_text(message)            # text preprocessing
    features      = vectorizer.transform([cleaned])     # TF-IDF vectorisation
    prediction    = model.predict(features)[0]          # 0 = ham, 1 = spam
    probabilities = model.predict_proba(features)[0]    # [P(ham), P(spam)]

    label      = "Spam" if prediction == 1 else "Ham"
    confidence = float(probabilities[prediction])
    spam_prob  = float(probabilities[1])
    ham_prob   = float(probabilities[0])

    return jsonify({
        "label":            label,
        "is_spam":          bool(prediction == 1),
        "confidence":       round(confidence * 100, 2),
        "spam_probability": round(spam_prob  * 100, 2),
        "ham_probability":  round(ham_prob   * 100, 2),
        "model_used":       model_name,
        "cleaned_text":     cleaned or "(no tokens survived preprocessing)",
        "char_count":       len(message),
    })


@app.route("/health")
def health():
    """Lightweight health-check for monitoring / deployment probes."""
    return jsonify({
        "status":       "ok",
        "models_ready": MODELS_READY,
    })


@app.route("/train/start", methods=["POST"])
def train_start():
    ok, message = training_manager.start(continue_mode=False)
    return jsonify({"ok": ok, "message": message}), (200 if ok else 409)


@app.route("/train/stop", methods=["POST"])
def train_stop():
    ok, message = training_manager.stop()
    return jsonify({"ok": ok, "message": message}), (200 if ok else 409)


@app.route("/train/continue", methods=["POST"])
def train_continue():
    ok, message = training_manager.start(continue_mode=True)
    return jsonify({"ok": ok, "message": message}), (200 if ok else 409)


@app.route("/train/status")
def train_status():
    status = training_manager.status()
    status["models_ready"] = MODELS_READY
    return jsonify(status)


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Starting Flask development server ...")
    print("Open your browser at:  http://127.0.0.1:5000\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
