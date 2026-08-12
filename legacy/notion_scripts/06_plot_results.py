# 06_plot_results.py - Comparative Analysis and Final Visualization
# Author: [Your Name]
# Date: [Date]
# Description:
#   - Loads saved classification reports (macro metrics) for each scenario.
#   - Prints a summary table of precision, recall, and F1.
#   - Plots a bar chart of F1 scores for each scenario.
#   - Plots the delta in F1 after fine-tuning (transfer learning impact).

import os
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tabulate import tabulate

# Configuration
REPORT_DIR = "reports/"
SCENARIO_FILES = {
    "In-Domain": "report_test_originale.txt",
    "Zero-Shot": "report_zero-shot_synth.txt",
    "Fine-Tune": "report_finetune_fine-tuned_synthetic.txt"
}

# Logger setup
logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
log = logging.getLogger(__name__)

def parse_report_txt(path):
    """
    Extracts macro-average metrics from a saved classification_report (.txt).
    Returns a dict with keys: 'precision', 'recall', 'f1'.
    """
    if not os.path.exists(path):
        log.error(f"Missing report: {path}")
        return None

    precision = recall = f1 = None
    with open(path, "r") as f:
        for line in f:
            if line.strip().startswith("macro avg"):
                parts = line.strip().split()
                try:
                    precision, recall, f1 = map(float, parts[2:5])
                except Exception:
                    log.warning(f"Failed to parse line: {line.strip()}")
                break
    return {"precision": precision, "recall": recall, "f1": f1}

def load_all_metrics():
    """
    Loads metrics from all configured report files.
    Returns a dictionary: scenario_name -> metrics dict
    """
    metrics = {}
    for scenario, filename in SCENARIO_FILES.items():
        path = os.path.join(REPORT_DIR, filename)
        result = parse_report_txt(path)
        if result:
            metrics[scenario] = result
    return metrics

def print_summary_table(metrics):
    """
    Prints a table summarizing the macro-average performance for each scenario.
    """
    if not metrics:
        log.warning("❌ No metrics available to generate summary table.")
        return
    print("\n📊 PERFORMANCE SUMMARY (macro avg)")
    rows = [(k, f"{v['precision']:.2f}", f"{v['recall']:.2f}", f"{v['f1']:.2f}") for k, v in metrics.items()]
    print(tabulate(rows, headers=["Scenario", "Precision", "Recall", "F1-score"], tablefmt="fancy_grid"))

def plot_scores_bar(metrics):
    """
    Plots a bar chart of F1-scores for each scenario.
    """
    if not metrics:
        log.warning("❌ Cannot generate bar chart: no metrics available.")
        return

    scenarios = list(metrics.keys())
    f1_scores = [metrics[k]['f1'] for k in scenarios]
    plt.figure(figsize=(8, 5))
    sns.barplot(x=scenarios, y=f1_scores, hue=scenarios, dodge=False, legend=False, palette="Set2")
    plt.ylabel("Macro F1-score")
    plt.ylim(0, 1)
    plt.title("Performance Comparison Across Scenarios")
    plt.tight_layout()
    plt.savefig(Path(REPORT_DIR, "bar_f1_scores.png"))
    plt.close()
    log.info("✅ Bar chart saved to reports/bar_f1_scores.png")

def plot_delta_chart(metrics):
    """
    Plots the difference in F1-score between Fine-Tune and Zero-Shot.
    """
    if not all(k in metrics for k in ["In-Domain", "Zero-Shot", "Fine-Tune"]):
        log.warning("❌ Cannot generate delta chart: incomplete scenarios.")
        return

    zero = metrics["Zero-Shot"]['f1']
    tuned = metrics["Fine-Tune"]['f1']
    delta = tuned - zero
    plt.figure(figsize=(6, 4))
    sns.barplot(x=["Δ F1 (Fine-Tune - Zero-Shot)"], y=[delta], hue=["Δ"], dodge=False, legend=False, palette=["#66c2a5"])
    plt.axhline(0, linestyle="--", color="gray")
    plt.ylabel("Delta F1-score")
    plt.ylim(-0.2, 0.4)
    plt.title("Impact of Fine-Tuning on Performance")
    plt.tight_layout()
    plt.savefig(Path(REPORT_DIR, "delta_f1_chart.png"))
    plt.close()
    log.info("✅ Delta chart saved to reports/delta_f1_chart.png")

def main():
    log.info("📥 Loading and parsing classification reports...")
    metrics = load_all_metrics()
    print_summary_table(metrics)
    plot_scores_bar(metrics)
    plot_delta_chart(metrics)
    log.info("🎯 Analysis complete.")

if __name__ == "__main__":
    main()
