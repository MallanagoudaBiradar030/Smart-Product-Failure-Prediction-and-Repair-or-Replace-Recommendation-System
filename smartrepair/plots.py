"""Create evaluation plots from the saved metrics."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def create_plots(metrics_path=Path("artifacts/metrics.json"), output_dir=Path("reports")):
    data = json.loads(Path(metrics_path).read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    names = list(data)
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        values = [data[n][metric] or 0 for n in names]
        plt.figure(figsize=(8, 4.5))
        plt.bar(names, values)
        plt.ylim(0, 1)
        plt.ylabel(metric.replace("_", " ").title())
        plt.title(f"Test {metric.replace('_', ' ').title()} Comparison")
        plt.xticks(rotation=12, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / f"{metric}.png", dpi=160)
        plt.close()
