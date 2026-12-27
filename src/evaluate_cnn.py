""" evaluation of the trained CNN ONCE on the test set """
import numpy as np
import torch
import json
from data import get_loaders, root
from deeplearning import TrafficSignCNN, count_paras
from evaluate import evaluate_model, time_inference

def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
        
    if torch.backends.mps.is_available():
        return torch.device("mps")
        
    return torch.device("cpu")

def main():
    dev = device()
    ckpt = torch.load(root / "deeplearning" / "cnn.pt", map_location=dev, weights_only=False)
    model = TrafficSignCNN(ckpt["num_classes"], ckpt["dropout_conv"], ckpt["dropout_fc"],
                           tuple(ckpt["widths"]), ckpt["fc_size"]).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"loaded cnn.pt (epoch {ckpt['epoch']}, val acc {ckpt['val_acc']:.4f}) on {dev}")

    _, _, test_dl = get_loaders(batch_size=256)
    probs, labels, batches = [], [], []
    
    with torch.no_grad():
        for x, y in test_dl:
            probs.append(torch.softmax(model(x.to(dev)), dim=1).cpu().numpy())
            labels.append(y.numpy())
            
            if sum(len(b) for b in batches) < 1000:
                batches.append(x)
                
    probs, labels = np.concatenate(probs), np.concatenate(labels)
    sample = torch.cat(batches)[:1000]

    def predict(xs):
        with torch.no_grad():
            for i in range(0, len(xs), 256):
                model(xs[i:i + 256].to(dev)).argmax(1).cpu()

    ms = time_inference(predict, sample)

    hist_file = root / "results" / "cnn_history.json"
    train_time = json.loads(hist_file.read_text()).get("total_train_time_s") if hist_file.exists() else None

    evaluate_model(labels, probs.argmax(1), "cnn", y_prob=probs, inference_ms_per_image=ms,
                   train_time_s=train_time, n_params=count_paras(model),
                   extra={"device": str(dev), "checkpoint_epoch": ckpt["epoch"],
                          "best_val_acc": ckpt["val_acc"]})

if __name__ == "__main__":
    main()

