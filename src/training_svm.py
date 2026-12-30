""" traditional ML model: HOG features + RBF-kernel SVM (counterpart of training.py for the CNN)

    python src/training_svm.py                  # tries C = 1, 10, 50 and keeps the best one on the VALIDATION set
    python src/training_svm.py --C 10 --gamma 0.001

    - same train / val split as the CNN (splits/split.json through arrays.py)
    - the feature scaler is fitted on the training set only (it is part of the pipeline that is fitted on train)
    - hyper-parameters are chosen on the validation set, the test set is NOT used here (see evaluate_svm.py)
"""

import argparse
import json
import time

import joblib

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import CLASS_NAMES, root
from svm_features import HOG_PARAMS, load_features

modelf = root / "traditional_ml" / "svm.joblib"
resultsf = root / "results"


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--C", type=float, nargs="+", default=[1, 10, 50])   # grid searched on the validation set
    parser.add_argument("--gamma", default="scale")                           # "scale" or a number
    args = parser.parse_args()
    gamma = args.gamma if args.gamma == "scale" else float(args.gamma)

    t0 = time.time()
    F_train, y_train = load_features("train")
    F_val, y_val = load_features("val")
    print(f"features: train {F_train.shape}, val {F_val.shape} ({time.time() - t0:.0f}s)")

    best = None
    val_acc_by_C, fit_time_by_C = {}, {}
    start = time.time()
    for C in args.C:
        t0 = time.time()
        pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma=gamma))
        pipe.fit(F_train, y_train)
        fit_time = time.time() - t0
        val_acc = float((pipe.predict(F_val) == y_val).mean())
        val_acc_by_C[C], fit_time_by_C[C] = val_acc, fit_time
        print(f"C={C:<6g} val acc {val_acc:.4f} <> fit {fit_time:.0f}s")
        if best is None or val_acc > best["val_acc"]:
            best = {"pipeline": pipe, "best_C": C, "val_acc": val_acc, "train_time_s": fit_time}
    total = time.time() - start

    modelf.parent.mkdir(exist_ok=True)
    resultsf.mkdir(exist_ok=True)
    joblib.dump({**best, "class_names": CLASS_NAMES, "gamma": gamma, "hog_params": HOG_PARAMS}, modelf)
    (resultsf / "svm_history.json").write_text(json.dumps({
        "val_acc_by_C": val_acc_by_C, "fit_time_by_C_s": fit_time_by_C, "best_C": best["best_C"],
        "best_val_acc": best["val_acc"], "train_time_s": best["train_time_s"],
        "total_search_time_s": total, "gamma": gamma, "hog_params": HOG_PARAMS,
    }, indent=2, default=str))
    print(f"best C={best['best_C']:g} val acc {best['val_acc']:.4f}")
    print("model:", modelf)


if __name__ == "__main__":
    train()
