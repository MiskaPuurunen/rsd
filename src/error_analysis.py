""" error analysis of a model on the TEST set (run after evaluate_cnn.py)

    python src/error_analysis.py

writes to results/<model>/ :
    misclassified.csv            every wrong test image: path, true class, predicted class, confidence
    error_summary.json           confidence of right vs wrong predictions, error rate by brightness / image size
    misclassified_examples.png   the most confidently wrong images, as the model sees them (32 x 32 px)

The report (section "Discussion") needs examples of errors and an explanation of why they happen,
this script produces the material for that. It does not change any model or split.

Any other model (e.g. the traditional ML model) can reuse analyse():
    from error_analysis import analyse
    analyse(y_true, y_pred, confidence, "svm")      # arrays in test-set order (splits/split.json -> "test")
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from PIL import Image
from arrays import load_arrays
from data import CLASS_NAMES, get_loaders, load_split, root
from deeplearning import TrafficSignCNN
from evaluate import RESULTS


def short(s, n=18):
    return s if len(s) <= n else s[:n - 1] + "..."


def error_rate_table(values, edges, labels, wrong):
    """share of wrong predictions inside each bucket of `values`"""
    bucket = np.digitize(values, edges)
    rows = []
    for b, name in enumerate(labels):
        m = bucket == b
        if m.any():
            rows.append({"bucket": name, "images": int(m.sum()), "errors": int(wrong[m].sum()),
                         "error_rate": round(float(wrong[m].mean()), 4)})
    return rows


def analyse(y_true, y_pred, confidence, model_name, n_show=24):
    y_true, y_pred, confidence = np.asarray(y_true), np.asarray(y_pred), np.asarray(confidence)
    items = load_split()["test"]                      # same order as the test loader / evaluate_model
    assert len(items) == len(y_true), "predictions must cover the whole test set in split order"
    out = RESULTS / model_name
    out.mkdir(parents=True, exist_ok=True)

    wrong = y_true != y_pred
    X, _ = load_arrays("test")                        # 32 x 32 images, cached
    brightness = X.reshape(len(X), -1).mean(axis=1)
    min_side = np.empty(len(items))
    for i, (path, _) in enumerate(items):
        with Image.open(root / path) as img:
            min_side[i] = min(img.size)               # smaller side of the ORIGINAL image

    df = pd.DataFrame({
        "path": [p for p, _ in items], "true_id": y_true, "true_sign": [CLASS_NAMES[c] for c in y_true],
        "predicted_id": y_pred, "predicted_sign": [CLASS_NAMES[c] for c in y_pred],
        "confidence": confidence.round(4),
    })[wrong].sort_values("confidence", ascending=False)
    df.to_csv(out / "misclassified.csv", index=False)

    summary = {
        "model": model_name,
        "test_images": int(len(y_true)),
        "errors": int(wrong.sum()),
        "mean_confidence_correct": float(confidence[~wrong].mean()),
        "mean_confidence_wrong": float(confidence[wrong].mean()),
        "errors_with_confidence_above_0.9": int((confidence[wrong] > 0.9).sum()),
        "error_rate_by_brightness": error_rate_table(
            brightness, [50, 100, 150], ["very dark (<50)", "dark (50-100)", "medium (100-150)", "bright (>150)"], wrong),
        "error_rate_by_original_size": error_rate_table(
            min_side, [30, 40, 60], ["tiny (<30 px)", "small (30-40 px)", "medium (40-60 px)", "large (>=60 px)"], wrong),
    }
    (out / "error_summary.json").write_text(json.dumps(summary, indent=2))

    idx = np.flatnonzero(wrong)
    idx = idx[np.argsort(-confidence[idx])][:n_show]
    cols = 6
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.5), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, idx):
        ax.imshow(X[i])
        ax.set_title(f"true {y_true[i]}: {short(CLASS_NAMES[y_true[i]])}\npred {y_pred[i]}: "
                     f"{short(CLASS_NAMES[y_pred[i]])}\nconf {confidence[i]:.0%}", fontsize=6.5)
    fig.suptitle(f"{model_name.upper()}: most confident mistakes on the test set (as seen by the model, 32 x 32 px)")
    fig.tight_layout()
    fig.savefig(out / "misclassified_examples.png", dpi=150)
    plt.close(fig)

    print(f"[{model_name}] {summary['errors']} errors / {summary['test_images']} images")
    print(f"  mean confidence: correct {summary['mean_confidence_correct']:.3f}, wrong {summary['mean_confidence_wrong']:.3f}")
    for k in ("error_rate_by_brightness", "error_rate_by_original_size"):
        print(f"  {k}:")
        for r in summary[k]:
            print(f"    {r['bucket']:<20} {r['images']:>6} images  error rate {r['error_rate']:.3f}")
    print(f"  -> {out}")
    return summary


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(root / "deeplearning" / "cnn.pt", map_location=dev, weights_only=False)
    model = TrafficSignCNN(ckpt["num_classes"], ckpt["dropout_conv"], ckpt["dropout_fc"],
                           tuple(ckpt["widths"]), ckpt["fc_size"]).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    _, _, test_dl = get_loaders(batch_size=256)       # shuffle=False -> same order as split["test"]
    probs, labels = [], []
    with torch.no_grad():
        for x, y in test_dl:
            probs.append(torch.softmax(model(x.to(dev)), dim=1).cpu().numpy())
            labels.append(y.numpy())
    probs, labels = np.concatenate(probs), np.concatenate(labels)
    analyse(labels, probs.argmax(1), probs.max(1), "cnn")


if __name__ == "__main__":
    main()
