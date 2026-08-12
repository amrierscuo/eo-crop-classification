# 04_train_models.py - Training and Evaluation of Random Forest Classifier on Crop Classification Time Series Data
# Author: [Your Name]
# Date: [Date]
# Description:
#   - Loads preprocessed time series datasets (original and synthetic/translated).
#   - Trains a Random Forest classifier, tracks timing, saves model.
#   - Evaluates model on both test (original) and "zero-shot" (synthetic) data.
#   - Generates classification reports and confusion matrix plots.
#   - All outputs (models/reports/plots) are saved to disk.

import numpy as np
import os
import logging
import time
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------- CONFIGURATION -----------------
INPUT_DIR = "data/timeseries/"
MODEL_DIR = "models/"
REPORT_DIR = "reports/"
RANDOM_SEED = 42
N_ESTIMATORS = 100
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
    """
    X = np.load(os.path.join(INPUT_DIR, f"X_{name}.npy"))
    y = np.load(os.path.join(INPUT_DIR, f"y_{name}.npy"))
    log.info(f"📦 Dataset '{name}': {X.shape[0]} samples, {X.shape[1]} timesteps, {X.shape[2]} bands")
    return X, y

def flatten(X):
    """
    Flatten the (samples, timesteps, bands) tensor into 2D (samples, features).
    This is needed for sklearn classifiers.
    """
    return X.reshape(X.shape[0], -1)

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
    Train a Random Forest classifier on the training set.
    """
    clf = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_SEED)
    clf.fit(X_train, y_train)
    return clf

def evaluate_model(clf, X, y, name="Test", report_path=None):
    """
    Run inference with the classifier, print and save the classification report.
    Returns: confusion matrix, predicted labels
    """
    y_pred = clf.predict(X)
    report = classification_report(y, y_pred)
    log.info(f"\n📊 {name} Report:\n" + report)
    log.info(f"📌 {name} Accuracy: {(y == y_pred).sum()} / {len(y)} correct")
    if report_path:
        with open(report_path, "w") as f:
            f.write(report)
    cm = confusion_matrix(y, y_pred)
    return cm, y_pred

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
    path = Path(REPORT_DIR, f"confusion_matrix_{name.lower().replace(' ', '_')}.png")
    plt.savefig(path)
    plt.close()
    log.info(f"✅ Confusion matrix saved to {path}")

def main():
    t0 = time.time()

    # Load both datasets (original and synthetic/translated)
    log.info("🔹 Loading original and synthetic datasets")
    X, y = load_dataset("original")
    X_syn, y_syn = load_dataset("synthetic")
    t1 = time.time()

    # Flatten time series for ML model input
    X = flatten(X)
    X_syn = flatten(X_syn)

    # Train/test split on the original dataset (stratified by class)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED)
    log.info(f"📊 Split: {len(X_train)} train / {len(X_test)} test")

    # Standard scaling (fit only on train!)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    X_syn_scaled = scaler.transform(X_syn)  # apply same scaling to synthetic

    t2 = time.time()

    # Train Random Forest
    log.info("🚀 Training Random Forest classifier")
    clf = train_rf(X_train_scaled, y_train)
    t3 = time.time()
    train_time_per_sample = (t3 - t2) / len(X_train)
    log.info(f"⏱️ Average training time per sample: {train_time_per_sample:.4f} s")

    # Save trained model
    model_path = Path(MODEL_DIR, "random_forest_original.pkl")
    joblib.dump(clf, model_path)
    log.info(f"🗖️ Model saved to {model_path}")

    # Evaluation and save reports
    cm_test, _ = evaluate_model(clf, X_test_scaled, y_test, name="Test Original",
                                report_path=os.path.join(REPORT_DIR, "report_test_original.txt"))
    cm_zero, _ = evaluate_model(clf, X_syn_scaled, y_syn, name="Zero-Shot Synthetic",
                                report_path=os.path.join(REPORT_DIR, "report_zero-shot_synthetic.txt"))

    # Plot confusion matrices
    class_labels = sorted(np.unique(y))
    plot_confusion_matrix(cm_test, class_labels, "Test Original")
    plot_confusion_matrix(cm_zero, class_labels, "Zero-Shot Synthetic")

    t4 = time.time()
    log.info(f"⏱️ Total time: {t4 - t0:.2f}s (loading: {t1 - t0:.2f}s, preprocessing: {t2 - t1:.2f}s, "
             f"training: {t3 - t2:.2f}s, evaluation: {t4 - t3:.2f}s)")

if __name__ == "__main__":
    main()
