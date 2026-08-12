# 05_evaluate_transfer.py - Fine-Tuning and Transfer Learning Evaluation
# Author: [Your Name]
# Date: [Date]
# Description:
#   - Fine-tunes a Random Forest classifier on a subset of the synthetic ("translated") dataset.
#   - Evaluates model performance on the remaining synthetic samples (target domain).
#   - Reports classification metrics and saves confusion matrix plots.

import numpy as np
import os
import logging
import time
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------- CONFIGURATION -----------------
INPUT_DIR = "data/timeseries/"
MODEL_DIR = "models/"
REPORT_DIR = "reports/"
RANDOM_SEED = 42
FINE_TUNE_RATIO = 0.2  # Fraction of data for fine-tuning (e.g., 20%)
# -------------------------------------------------

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
log = logging.getLogger(__name__)

# Ensure output directories exist
Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
Path(REPORT_DIR).mkdir(parents=True, exist_ok=True)

def load_dataset(name):
    """
    Load preprocessed dataset (NumPy arrays) by name: 'original' or 'synthetic'.
    Returns flattened time series and labels.
    """
    X = np.load(os.path.join(INPUT_DIR, f"X_{name}.npy"))
    y = np.load(os.path.join(INPUT_DIR, f"y_{name}.npy"))
    log.info(f"📦 Dataset '{name}': {X.shape[0]} samples, {X.shape[1]} timesteps, {X.shape[2]} bands")
    return X.reshape(X.shape[0], -1), y

def scale_features(X_train, X_test):
    """
    Standardize features (mean=0, std=1) using statistics from the training set.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def train_rf(X_train, y_train):
    """
    Train a Random Forest classifier.
    """
    clf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED)
    clf.fit(X_train, y_train)
    return clf

def evaluate_model(clf, X, y, name, report_path=None):
    """
    Run inference, print/save the classification report, and plot confusion matrix.
    """
    y_pred = clf.predict(X)
    report = classification_report(y, y_pred, zero_division=0)
    log.info(f"\n📊 {name} Report:\n" + report)
    log.info(f"📌 {name} Accuracy: {(y == y_pred).sum()} / {len(y)} correct")
    if report_path:
        with open(report_path, "w") as f:
            f.write(report)
    cm = confusion_matrix(y, y_pred)
    plot_confusion_matrix(cm, sorted(np.unique(y)), name)

def plot_confusion_matrix(cm, labels, name):
    """
    Plot and save the confusion matrix as an image.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - {name}')
    plt.tight_layout()
    path = Path(REPORT_DIR, f"confusion_matrix_finetune_{name.lower().replace(' ', '_')}.png")
    plt.savefig(path)
    plt.close()
    log.info(f"✅ Confusion matrix saved to {path}")

def main():
    t0 = time.time()
    log.info("🔹 Loading synthetic (translated) dataset")
    X_syn, y_syn = load_dataset("synthetic")

    # Split synthetic data for fine-tuning and evaluation (stratified by class)
    X_train, X_test, y_train, y_test = train_test_split(
        X_syn, y_syn, test_size=1 - FINE_TUNE_RATIO, stratify=y_syn, random_state=RANDOM_SEED)
    log.info(f"📊 Fine-tuning split: {len(X_train)} train / {len(X_test)} test")

    t1 = time.time()
    X_train_scaled, X_test_scaled, _ = scale_features(X_train, X_test)

    # Train fine-tuned model
    log.info("🚀 Fine-tuning Random Forest on target subset")
    clf = train_rf(X_train_scaled, y_train)
    t2 = time.time()

    # Save fine-tuned model
    model_path = Path(MODEL_DIR, "random_forest_finetuned.pkl")
    joblib.dump(clf, model_path)
    log.info(f"💾 Fine-tuned model saved to {model_path}")

    # Evaluate and save results
    evaluate_model(
        clf, X_test_scaled, y_test, name="Fine-Tuned Synthetic",
        report_path=os.path.join(REPORT_DIR, "report_finetune_fine-tuned_synthetic.txt")
    )
    t3 = time.time()

    log.info(f"⏱️ Total time: {t3 - t0:.2f}s (preprocessing: {t1 - t0:.2f}s, training: {t2 - t1:.2f}s, evaluation: {t3 - t2:.2f}s)")

if __name__ == "__main__":
    main()
