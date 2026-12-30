""" prediction for ONE image with the trained models (used by the GUI, can also be used on its own)

    python src/predict.py path/to/sign.png            # both models, top-3 each
    python src/predict.py path/to/sign.png cnn

    from predict import Recognizer
    r = Recognizer()
    r.available()                                      # e.g. ["cnn", "svm"]
    r.predict(pil_image, "cnn", k=3)                   # [(class_id, "Stop", 0.97), ...]
"""

import sys

import joblib
import numpy as np
import torch

from PIL import Image
from torchvision import transforms

from data import CLASS_NAMES, eval_transform, img_size, root
from deeplearning import TrafficSignCNN
from svm_features import hog_features

CNN_FILE = root / "deeplearning" / "cnn.pt"
SVM_FILE = root / "traditional_ml" / "svm.joblib"


class Recognizer:

    def __init__(self):
        self.cnn = self.svm = None
        if CNN_FILE.exists():
            ck = torch.load(CNN_FILE, map_location="cpu", weights_only=False)
            self.cnn = TrafficSignCNN(ck["num_classes"], ck["dropout_conv"], ck["dropout_fc"],
                                      tuple(ck["widths"]), ck["fc_size"])
            self.cnn.load_state_dict(ck["state_dict"])
            self.cnn.eval()
            self.cnn_transform = eval_transform(ck["mean"], ck["std"])   # exactly the transform used for evaluation
        if SVM_FILE.exists():
            self.svm = joblib.load(SVM_FILE)["pipeline"]

    def available(self):
        return [n for n, m in (("cnn", self.cnn), ("svm", self.svm)) if m is not None]

    def probabilities(self, img, model):
        img = img.convert("RGB")
        if model == "cnn":
            with torch.no_grad():
                return torch.softmax(self.cnn(self.cnn_transform(img).unsqueeze(0)), dim=1)[0].numpy()
        # svm: same 32x32 resize as arrays.py, then HOG; probabilities = softmax of the one-vs-rest scores
        x = np.asarray(transforms.Resize((img_size, img_size))(img))[None]
        s = self.svm.decision_function(hog_features(x))[0]
        e = np.exp(s - s.max())
        return e / e.sum()

    def predict(self, img, model="cnn", k=3):
        if model not in self.available():
            raise ValueError(f"model '{model}' is not available (train it first, see README)")
        p = self.probabilities(img, model)
        top = np.argsort(p)[::-1][:k]
        return [(int(i), CLASS_NAMES[i], float(p[i])) for i in top]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    r = Recognizer()
    image = Image.open(sys.argv[1])
    for name in ([sys.argv[2]] if len(sys.argv) > 2 else r.available()):
        print(name.upper())
        for cid, cname, prob in r.predict(image, name):
            print(f"  {prob:6.1%}  {cid:>2} {cname}")
