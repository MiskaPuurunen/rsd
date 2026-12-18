
import argparse
import json
import time
import matplotlib.pyplot as plt
import torch

import matplotlib
matplotlib.use("Agg")


from pathlib import Path
from torch import nn

from data import CLASS_NAMES, NUM_CLASSES, ROOT, get_loaders, load_split
from deeplearning import TrafficSignCNN, count_paras

modelf = root / "deeplearning" / "cnn.pt"

resultsf = root / "results"


def dev_decision():
    if torch.cuda.is_available():
        return torch.device("cuda")#nvidia
    if torch.backends.mps.is_available():
        return torch.device("mps")#apple
    return torch.device("cpu")


def run_epoch(model, loader, loss_fn, device, optimizer=None):

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    seen = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            
            images = images.to(device)
            labels = labels.to(device)

            scores = model(images) #arvio
            loss = loss_fn(scores, labels) #wrongness

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()


            total_loss += loss.item() * labels.size(0)
            correct += (scores.argmax(dim=1)== labels).sum().item()
            seen += labels.size(0)

    return total_loss / seen, correct / seen



def plo_history(history, path):
    epochs