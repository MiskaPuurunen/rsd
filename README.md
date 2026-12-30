# rsd
road sign detector. HDD5040 project, topic C (traffic sign recognition)

recognises the 43 sign classes of GTSRB. two models, same split, same metrics:
- own CNN (pytorch, no pretrained stuff)
- HOG + SVM (scikit-learn)
- small GUI to try them on an image.

## results (test set, 12630 imgs)

| model | acc | macro f1 | top-3 acc | train time |
|---|---|---|---|---|
| CNN | 0.923 | 0.882 | 0.976 | 39 min |
| HOG + SVM | 0.888 | 0.861 | 0.965 | 6.7 min |

more in `results/` (comparison, confusion matrices, curves)

## how to run it

run everything from the `rsd` folder, not from `src/`. use python 3.12 (newer ones may not have torch yet)

### 1. setup
```
git clone https://github.com/MiskaPuurunen/rsd.git
cd rsd
python -m venv .venv
.venv\Scripts\activate  (linux/mac: source .venv/bin/activate)
pip install -r requirements.txt
```

### 2. get the dataset
```
python src/downDataSet.py
```
~300 MB into `data/gtsrb/`

**dont run `src/data.py`**. the split (`splits/split.json`) is already in the repo and both models used it. running it again rewrites it

### 3. train the svm (once, ~15 min)
```
python src/training_svm.py --C 10
```
saves `traditional_ml/svm.joblib`. its ~250 MB so its not in git, everyone makes their own. C=10 won on validation (full search: leave out `--C 10`, takes way longer)

the CNN is already trained (`deeplearning/cnn.pt`), nothing to do (~40min)

### 4. gui
```
python src/gui.py
```
load image -> pick CNN / SVM / both -> recognise. test images are in `data/gtsrb/GTSRB/Final_Test/Images/`

no gui: `python src/predict.py data/gtsrb/GTSRB/Final_Test/Images/00000.ppm`

## optional

evaluate on the test set (only for final scoring, never to pick settings):
```
python src/evaluate_cnn.py
python src/evaluate_svm.py
python src/evaluate.py compare results/cnn results/svm
```

retrain the cnn (~40 min, overwrites `cnn.pt`):
```
python src/training.py --epochs 25 --widths 64 128 256 --fc-size 512 --dropout-conv 0.1 --dropout-fc 0.3
```

## notes

- dataset: GTSRB via torchvision. that version has 26640 train imgs (not the 39209 of the original), test set is the official 12630. more in `DATASET.md`
- split: train 22530 / val 4110 / test 12630. train/val split by track (~30 near identical photos per physical sign stay together), stratified, seed 42
- 32x32 imgs, normalised with train mean/std. augmentation only on train, no flips (left turn would become right turn)