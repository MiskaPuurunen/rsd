""" shared test set evaluation"""
""" both models are scored here therefore numbers are computed the same way for CNN and SVM"""
""" use only for the FINAL model, once on the test set (choose settings on "val")."""
""" compare the two models after both are evaluated: """
""" python src/evaluate.py compare results/cnn results/svm """

import argparse
import json
import time
import hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support, top_k_accuracy_score)

from data import CLASS_NAMES, NUM_CLASSES, root, splitf

RESULTS = root / "results"
LABELS = list(range(NUM_CLASSES))

def split_fingerprint():
    s = json.loads(splitf.read_text())
    return {name: hashlib.sha256("\n".join(sorted(p for p, _ in s[name])).encode()).hexdigest()[:12]
        for name in ("train", "val", "test")}
        
#---------------------------------THE MAIN FUNCTION--------------------------------------

def evaluate_model(y_true, y_pred, model_name, y_prob=None, interface_ms_per_image=None, train_time_s=None, n_params=None, extra=None, subset="test"):

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = RESULTS / model_name
    out.mkdir(parents=True, exist_ok=True)

    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro", zero_division =0)
    m = {
        "model": model_name,
        "evaluated_on": subset,
        "n_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f),
    }

    if y_prob is not None:
        m["top3_accuracy"] = float(top_k_accuracy_score(y_true, np.asarray(y_prob), k=3, labels=LABELS))
    if interface_ms_per_image is not None:
        m["inference_ms_per_image"] = float(inference_ms_per_image)
    if train_time_s is not None:
        m["train_time_s"] = float(train_time_s)
    if n_params is not None:
        m["n_params"] = int(n_params)
    if extra:
        m.update(extra)
    m["split_fingerprint"] = split_fingerprint()


    cp, cr, cf, cn = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    per_class = pd.DataFrame({"class_id": LABELS, "sign": CLASS_NAMES, "test_images": cn, "precision": cp, "recall": cr, "f1": cf})
    per_class_round(4).to_csv(out / "per_class.csv", index=False)
    m["weakest_classes"] = [f"{int(row.class_id)} {row.sing} (F1 {row.f1:.3f})" for row in per_class.nsmallest(5, "f1").itertuples()]


    cm =confusion_matrix(y_true, y_pred, labels=LABELS)
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(out / "confusion_matrix.csv")
    plot_confusion(cm, f"{model_name.upper()}: confusion matrix on the test set (row-normalised)", out / "confusion_matrix.png")

    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((off[t, q], t, q) for t, q in zip(*np.nonzero(off))), reverse=True)[:20]
    pd.DataFrame([{"true_id": t, "true_sign": CLASS_NAMES[t], "predicted_id": q, "predicted_sign": CLASS_NAMES[q], "count": int(n)} for n, t, q in pairs]).to_csv(out / "top_confusions.csv", index=False)

    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    print(f"[{model_name}] accuracy {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  -> {out}")
    return m
    
# cm and measuring speed

def plot_confusion(cm, title, path):
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(LABELS)
    ax.set_yticks(LABELS)
    ax.tick_params(labelsize=6)
    ax.set_xlabel("Predicted class ID")
    ax.set_ylabel("True class ID")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of the true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    
def time_inference(predict_fn, X, repeats=3):
    predict_fn(X)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times)) / len(X)
    

#-------------------------COMPARISON------------------------------
    
def compare(result_dirs, out=None):
    out = Path(out) if out else RESULTS / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    ms = [json.loads((Path(d) / "metrics.json").read_text()) for d in result_dirs]
    pcs = [pd.read_csv(Path(d) / "per_class.csv") for d in result_dirs]
    
    if len({json.dumps(m.get("split_fingerprint"), sort_keys=True) for m in ms}) > 1:
        print("WARNING: the models were evaluated on DIFFERENT splits - the comparison is not valid!")

    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy",
            "n_params", "train_time_s", "inference_ms_per_image"]
    table = pd.DataFrame([{"model": m["model"], **{k: m.get(k) for k in keys}} for m in ms])
    table = table.dropna(axis=1, how="all")
    table.to_csv(out / "comparison.csv", index=False)
    cols = list(table.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in table.round(4).itertuples(index=False):
        md.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    (out / "comparison.md").write_text("\n".join(md) + "\n")
    
    mk = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    w = 0.8 / len(ms)
    
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, m in enumerate(ms):
        bars = ax.bar(np.arange(len(mk)) + i * w, [m[k] for k in mk], w, label=m["model"].upper())
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        
    ax.set_xticks(np.arange(len(mk)) + w * (len(ms) - 1) / 2)
    ax.set_xticklabels(["Accuracy", "Macro precision", "Macro recall", "Macro F1"])
    ax.set_ylim(0, 1.08)
    ax.set_title("Test-set performance of both models")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    
    fig.tight_layout()
    fig.savefig(out / "metrics_bar.png", dpi=150)
    plt.close(fig)
    
    fig, ax = plt.subplots(figsize=(14, 4.5))
    for i, (m, pc) in enumerate(zip(ms, pcs)):
        ax.bar(pc["class_id"] + i * w, pc["f1"], w, label=m["model"].upper())
        
    ax.set_xticks(LABELS)
    ax.set_xlabel("Class ID")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class F1 on the test set")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    
    fig.tight_layout()
    fig.savefig(out / "per_class_f1.png", dpi=150)
    plt.close(fig)

    print(table.to_string(index=False))
    print(f"-> {out}")
    return table

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compare evaluated models")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="e.g. compare results/cnn results/svm")
    c.add_argument("dirs", nargs="+")
    args = ap.parse_args()
    compare([root / d if not Path(d).is_absolute() else d for d in args.dirs])
