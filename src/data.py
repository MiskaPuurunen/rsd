#validation, trackbased split, augmentation, split.json, normaliztion nmbr

import json
import os

import torch
import random

import torchvision
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


from skimage import io, transform
from collections import defaultdict
from pathlib import Path
from PIL import Image
from torchvision import datasets, transforms, utils
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2


root = Path(__file__).resolve().parent.parent
data = root / 'data'
splitf = root /  "splits" / "split.json"



load = pd.read_csv( data / "gtsrb" / "GT-final_test.csv", sep=";")


print(load)
print(len(load))


trainf = sorted(data.glob("gtsrb/GTSRB/Training/*/*.ppm"))

item = []
for i in trainf:

    label = int(i.parent.name)

    track = i.stem.split('_')[0] # first part of 00101_010101 thingy
    item.append((i, label, track))


print("test n")
print(item[5])


groups = defaultdict(lambda: defaultdict(list))

for path, label, track in item:
    groups[label][track].append(path)


print(len(groups[2]))


print("\n")


rng = random.Random(42)
train = []
val = []

for label, tracks in groups.items():
    names = sorted(tracks)

    rng.shuffle(names)
    n_val = max(1, round(len(names) * 0.15))
    for i, t in enumerate(names):
        pile = val if i < n_val else train
        for p in tracks[t]:
            pile.append([str(p.relative_to(root)), label])

print(len(trainf), len(val))



img_dir = data / "gtsrb" / "GTSRB" / "Final_Test" / "Images"
test = [[str((img_dir / fn).relative_to(root)), int(c)]
        for fn, c in zip(load["Filename"], load["ClassId"])]
print(len(test), test[0])


splitf.parent.mkdir(exist_ok=True)
splitf.write_text(json.dumps({"train": train, "val": val, "test": test}))
print("saved")