""" evaluation of the trained SVM ONCE on the test set (counterpart of evaluate_cnn.py)

    python src/evaluate_svm.py   ->  results/svm/ (same files as results/cnn/) + error analysis
    python src/evaluate.py compare results/cnn results/svm
"""

import json

import joblib
import numpy as np

from arrays import load_arrays
from data import root
from error_analysis import analyse
from evaluate import evaluate_model, time_inference
from svm_features import hog_features, load_features

modelf = root / "traditional_ml" / "svm.joblib"


def main():
    ckpt = joblib.load(modelf)
    pipe = ckpt["pipeline"]
    print(f"loaded svm.joblib (C={ckpt['best_C']:g}, val acc {ckpt['val_acc']:.4f})")

    F_test, y_test = load_features("test")
    scores = pipe.decision_function(F_test)                 # (N, 43) one-vs-rest scores
    preds = pipe.classes_[scores.argmax(1)]

    # inference time includes the HOG feature extraction, like a real prediction (first 1000 test images)
    X_sample, _ = load_arrays("test")
    X_sample = X_sample[:1000]
    ms = time_inference(lambda X: pipe.predict(hog_features(X)), X_sample, repeats=2)

    hist_file = root / "results" / "svm_history.json"
    hist = json.loads(hist_file.read_text()) if hist_file.exists() else {}

    evaluate_model(y_test, preds, "svm", y_prob=scores, inference_ms_per_image=ms,
                   train_time_s=ckpt["train_time_s"],
                   extra={"best_C": ckpt["best_C"], "gamma": str(ckpt["gamma"]), "best_val_acc": ckpt["val_acc"],
                          "n_support_vectors": int(pipe[-1].n_support_.sum()),
                          "hyperparameter_search_time_s": hist.get("total_search_time_s"),
                          "features": f"HOG {ckpt['hog_params']} on 32x32 CLAHE grayscale"})

    # "confidence" = softmax over the one-vs-rest scores (a relative score, not a calibrated probability)
    e = np.exp(scores - scores.max(1, keepdims=True))
    analyse(y_test, preds, (e / e.sum(1, keepdims=True)).max(1), "svm")


if __name__ == "__main__":
    main()
