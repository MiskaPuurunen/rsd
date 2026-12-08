from torchvision import datasets

train_data = datasets.GTSRB(root="./data", split="train", download=True)

test_data = datasets.GTSRB(root="./data", split="test", download=True)
