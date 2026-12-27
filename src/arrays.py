""" loading images of one subset of splits/split.json and convering them into NumPy arrays."""
""" exp: 
        from arrays import load_arrays
        X_train, y_train = load_arrays("train")
        X_val, y_val = load_arrays("val")
        X_test, y_test = load_arrays("test")
"""
""" first load takes about a minute and saves the images to a cache. """
""" future loads take about a second. cached files are stored in data/cache/ and are excluded from Git through .gitignore."""

import hashlib
import json
import time
import numpy as np

from PIL import Image
from torchvision import transforms
from data import root, splitf, img_size

CACHE_DIR = root / "data" / "cache"

def _split_hash():
    return hashlib.sha256(splitf.read_bytes()).hexdigest()[:12]

def load_arrays(subset, size=img_size):
    cache = CACHE_DIR / f"{subset}_{size}px_{_split_hash()}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["X"], d["y"]

    items = json.loads(splitf.read_text())[subset]
    resize = transforms.Resize((size, size))     # same resize as data.eval_transform
    X = np.empty((len(items), size, size, 3), dtype=np.uint8)
    y = np.empty(len(items), dtype=np.int64)
    t0 = time.time()
    for i, (path, label) in enumerate(items):
        with Image.open(root / path) as img:
            X[i] = np.asarray(resize(img.convert("RGB")))
        y[i] = label
        if (i + 1) % 5000 == 0:
            print(f"  {subset}: {i + 1}/{len(items)} images ({time.time() - t0:.0f}s)")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y)
    return X, y

if __name__ == "__main__":
    for s in ("train", "val", "test"):
        X, y = load_arrays(s)
        print(s, X.shape, y.shape)
