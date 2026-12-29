""" HOG feature extraction for the traditional ML model (SVM).
    used by training_svm.py, evaluate_svm.py and predict.py/gui.py so that all of them compute the features the SAME way.

    exp:
        from svm_features import load_features
        F_train, y_train = load_features("train")      # (N, 1764) float32 HOG features of the 32x32 images from arrays.py
"""

import numpy as np

from joblib import Parallel, delayed
from skimage.color import rgb2gray
from skimage.exposure import equalize_adapthist
from skimage.feature import hog

from arrays import CACHE_DIR, _split_hash, load_arrays
from data import img_size

HOG_PARAMS = dict(orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm="L2-Hys")


def _hog_batch(images):
    out = []
    for img in images:
        gray = equalize_adapthist(rgb2gray(img), clip_limit=0.03)   # local contrast normalisation (dark images!)
        out.append(hog(gray, **HOG_PARAMS))
    return np.asarray(out, dtype=np.float32)


def hog_features(X):
    """X: uint8 array (N, 32, 32, 3) -> float32 array (N, 1764)"""
    parts = Parallel(n_jobs=-1)(delayed(_hog_batch)(X[i:i + 500]) for i in range(0, len(X), 500))
    return np.vstack(parts)


def load_features(subset):
    """HOG features + labels of "train" | "val" | "test" (cached in data/cache/ like arrays.py)"""
    cache = CACHE_DIR / f"hog_{subset}_{img_size}px_{_split_hash()}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["F"], d["y"]
    X, y = load_arrays(subset)
    F = hog_features(X)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, F=F, y=y)
    return F, y


if __name__ == "__main__":
    for s in ("train", "val", "test"):
        F, y = load_features(s)
        print(s, F.shape, y.shape)
