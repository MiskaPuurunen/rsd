#validation, trackbased split, augmentation, split.json, normaliztion nmbr

import json

import torch
import random

import pandas as pd





from collections import defaultdict
from pathlib import Path
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset






root = Path(__file__).resolve().parent.parent
data = root / 'data'
splitf = root /  "splits" / "split.json"
img_size = 32




CLASS_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing for vehicles over 3.5 t",
    "Right-of-way at the next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles over 3.5 t prohibited", "No entry", "General caution",
    "Dangerous curve to the left", "Dangerous curve to the right", "Double curve",
    "Bumpy road", "Slippery road", "Road narrows on the right", "Road work",
    "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5 t",
]
NUM_CLASSES = len(CLASS_NAMES)



ROOT = root
SPLIT_FILE = splitf


def compute_mean_std(train):
    to_tensor = transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor()])


    total = torch.zeros(3)
    total_sq = torch.zeros(3)

    n = 0

    for path, _ in train:

        x = to_tensor(Image.open(root / path).convert("RGB"))

        total += x.sum(dim=(1, 2))
        total_sq += (x ** 2).sum(dim=(1, 2))
        n += img_size * img_size

    mean = total / n
    std = (total_sq / n - mean ** 2).sqrt()

    return mean.tolist(), std.tolist()



def make_split():

    load = pd.read_csv( data / "gtsrb" / "GT-final_test.csv", sep=";")
    #print(load)
    #print(len(load))
    trainf = sorted(data.glob("gtsrb/GTSRB/Training/*/*.ppm"))

    item = []
    for i in trainf:

        label = int(i.parent.name)

        track = i.stem.split('_')[0] # first part of 00101_010101 thingy
        item.append((i, label, track))

    #print("test n")
    #print(item[5])

    groups = defaultdict(lambda: defaultdict(list))

    for path, label, track in item:
        groups[label][track].append(path)

    #print(len(groups[2]))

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

    #print(len(trainf), len(val))

    img_dir = data / "gtsrb" / "GTSRB" / "Final_Test" / "Images"
    test = [[str((img_dir / fn).relative_to(root)), int(c)]
            for fn, c in zip(load["Filename"], load["ClassId"])]
    #print(len(test), test[0])'

    mean, std = compute_mean_std(train)


    splitf.parent.mkdir(exist_ok=True)
    splitf.write_text(json.dumps({"img_size": img_size, "mean": mean, "std": std, "train": train, "val": val, "test": test}))
    #print("saved")




def load_split():
    return json.loads(splitf.read_text())

def eval_transform(mean, std):
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), transforms.Normalize(mean, std), ])


def train_transform(mean, std):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
 


class SignDataset(Dataset):

    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)




    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(root / path).convert("RGB")

        return self.transform(img), label




def get_loaders(batch_size=64, num_workers=0):
    s = load_split()
    m, sd = s["mean"], s["std"]
    train_dl = DataLoader(SignDataset(s["train"], train_transform(m, sd)), batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_dl = DataLoader(SignDataset(s["val"], eval_transform(m, sd)), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_dl = DataLoader(SignDataset(s["test"], eval_transform(m, sd)), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_dl, val_dl, test_dl


 





if __name__ == "__main__":
    make_split()

    train_dl, val_dl, test_dl = get_loaders()
    images, labels = next(iter(train_dl))


    print(images.shape)
    print(labels[:10])
