import argparse
import json
import time
import matplotlib.pyplot as plt
import torch

import matplotlib
matplotlib.use("Agg")


from pathlib import Path
from torch import nn

from data import CLASS_NAMES, NUM_CLASSES, root, get_loaders, load_split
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



def plot_history(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
 
    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], "--", label="validation")

    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
 
    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"], "--", label="validation")

    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()

 
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)













#
#

def train():
 
    parser = argparse.ArgumentParser()
    #terminal "python src/training.py --epochs 23" and it will use that

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument("--dropout-conv", type=float, default=0.2)
    parser.add_argument("--dropout-fc", type=float, default=0.5)

    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--fc-size", type=int, default=256)

    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()



    torch.manual_seed(args.seed)
    device = dev_decision()
    print("hardware:", device)

 
    train_dl, val_dl, _ = get_loaders(args.batch_size, args.workers)
    split = load_split()
    print("train:", len(train_dl.dataset), "val:", len(val_dl.dataset))

 
    model = TrafficSignCNN(NUM_CLASSES, args.dropout_conv, args.dropout_fc, args.widths, args.fc_size).to(device)
    print("parameters:", count_paras(model))
 
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # 50% off the lr if val didnt improve in 2 epochs


    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

 
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "epoch_time_s": []}
    best_val_acc = 0.0
 
    modelf.parent.mkdir(exist_ok=True)
    resultsf.mkdir(exist_ok=True)
    start = time.time()

    
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
 
        tr_loss, tr_acc = run_epoch(model, train_dl, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, loss_fn, device)

        scheduler.step(va_loss)
        dt = time.time() - t0

 
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)

        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        history["epoch_time_s"].append(dt)

 
        saved = ""
        if va_acc > best_val_acc:
            best_val_acc = va_acc

            torch.save({
                "state_dict": model.state_dict(),
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
                "mean": split["mean"],
                "std": split["std"],
                "img_size": split["img_size"],
                "dropout_conv": args.dropout_conv,
                "dropout_fc": args.dropout_fc,
                "widths": args.widths,
                "fc_size": args.fc_size,
                "epoch": epoch,
                "val_acc": va_acc,
                "hyperparams": vars(args),
            }, modelf)
            saved = "  <- saved"

 
        lr = optimizer.param_groups[0]["lr"]

        print(f"epoch {epoch}/{args.epochs} <> train loss {tr_loss:.4f} acc {tr_acc:.4f} <> "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} <> lr {lr:.1e} <> {dt:.0f}s{saved}")
 
    total = time.time() - start
 
    history["total_train_time_s"] = total
    history["best_val_acc"] = best_val_acc
    history["hyperparams"] = vars(args)
 
    (resultsf / "cnn_history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, resultsf / "cnn_curves.png")
 
    print(f"Took {total / 60:.1f} min <> best val acc: {best_val_acc:.4f}")
    print("\n") 
    print("model:", modelf)
    print("curves:", resultsf / "cnn_curves.png")
 
 
if __name__ == "__main__":
    train()