# RSD - Road Sign Detector (HDD5040 project, Topic C: Traffic Sign Recognition)

Recognises the 43 German traffic sign classes of GTSRB. The project compares two models trained and
evaluated under identical conditions (same split, same metrics):

1. a **custom CNN** (PyTorch, own architecture, no pretrained weights) - trained and evaluated
2. a **traditional ML model**: HOG features + RBF-kernel **SVM** (scikit-learn) - code ready, **needs to be trained once** (section 3)

plus a small **GUI** (Tkinter) that runs either model on an image you pick.

## 1. Status

| Item (assignment section 9) | Status | Where |
|---|---|---|
| Dataset preparation + single fixed split | done | `src/data.py`, `splits/split.json` |
| Dataset exploration (figures, statistics) | done | `src/explore_data.py`, `results/figures/` |
| Deep learning model (CNN) + training | done | `src/deeplearning.py`, `src/training.py`, `deeplearning/cnn.pt` |
| Shared evaluation + model comparison code | done | `src/evaluate.py`, `src/evaluate_cnn.py` |
| CNN test results (metrics, confusion matrix, curves) | done | `results/cnn/`, `results/cnn_curves.png` |
| Error analysis (wrong predictions, brightness / size effects) | done | `src/error_analysis.py` |
| README, dataset information, report draft | done | this file, `DATASET.md`, `docs/REPORT_DRAFT.md` |
| Second model: HOG + SVM (training, evaluation) | code done, **not trained yet** | `src/svm_features.py`, `src/training_svm.py`, `src/evaluate_svm.py` |
| GUI + single-image prediction | code done | `src/gui.py`, `src/predict.py` |
| Demo video (3-5 min), final PDF report | **open** | `docs/REPORT_DRAFT.md` is the starting point |

## 2. Project layout

```
rsd-data-eval/
|-- README.md                 this file
|-- DATASET.md                dataset name, source, how to obtain it, statistics
|-- requirements.txt
|-- src/
|   |-- downDataSet.py        downloads GTSRB (train + test) into data/
|   |-- data.py               class names, split creation, transforms, Dataset, DataLoaders
|   |-- arrays.py             loads a split as cached NumPy arrays (for non-PyTorch models)
|   |-- explore_data.py       dataset figures + results/figures/dataset_summary.md
|   |-- deeplearning.py       CNN architecture (TrafficSignCNN)
|   |-- training.py           trains the CNN, saves deeplearning/cnn.pt + learning curves
|   |-- evaluate.py           SHARED metrics for every model + the model comparison
|   |-- evaluate_cnn.py       evaluates the trained CNN once on the test set
|   |-- svm_features.py       HOG feature extraction (cached), shared by SVM training / evaluation / GUI
|   |-- training_svm.py       trains the HOG + SVM model, chooses C on the validation set
|   |-- evaluate_svm.py       evaluates the SVM once on the test set (same function as the CNN)
|   |-- error_analysis.py     misclassified images, error rate vs. brightness / image size (CNN and SVM)
|   |-- predict.py            loads both models, predicts one image (used by the GUI, also a command line tool)
|   `-- gui.py                Tkinter GUI
|-- splits/split.json         THE split (image paths + labels + normalisation mean/std)
|-- deeplearning/cnn.pt       trained CNN checkpoint (weights + everything needed to rebuild it)
|-- traditional_ml/svm.joblib trained SVM pipeline (created by training_svm.py, not in the package yet)
|-- results/                  all outputs (figures, metrics, confusion matrices, curves)
`-- docs/REPORT_DRAFT.md      report skeleton with the CNN parts already written
```

`data/` (the downloaded dataset and the array cache) is created locally and is not part of the package.

## 3. How to run (always from the project root)

```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/downDataSet.py      # 1. download GTSRB into data/            (~300 MB)
python src/data.py             # 2. create splits/split.json (only if it does not exist yet!)
python src/explore_data.py     # 3. figures + dataset_summary.md
python src/training.py --epochs 25 --dropout-conv 0.1 --dropout-fc 0.3 --widths 64 128 256 --fc-size 512
                               # 4. train the CNN (these are the settings of the shipped cnn.pt)
python src/evaluate_cnn.py     # 5. test-set evaluation -> results/cnn/
python src/error_analysis.py   # 6. error analysis      -> results/cnn/
python src/training_svm.py     # 7. HOG + SVM: extract features (cached), try C = 1, 10, 50 on validation, save the best
python src/evaluate_svm.py     # 8. SVM test-set evaluation + error analysis -> results/svm/
python src/evaluate.py compare results/cnn results/svm      # 9. comparison table + figures -> results/comparison/
python src/gui.py              # 10. demo GUI (needs Tkinter; Linux: sudo apt install python3-tk)
```
`python src/predict.py some_sign.png` does the same as the GUI on the command line.

Steps 4-6 can be skipped: `cnn.pt`, `split.json` and `results/` of the CNN are included. Steps 7-9 are needed once to create the SVM (~10-20 min on a laptop CPU, the HOG features are computed in parallel and cached; use `--C 10` for a single fast run).
`split.json` stores relative paths, so step 1 must put the dataset at `data/gtsrb/...` (it does by default).
Training: ~40 min on an Apple M-series GPU (MPS); a CUDA GPU is faster, CPU only is slow.

**Do not re-run `python src/data.py` after models have been trained** - it rewrites the split. The
"split fingerprints" stored in every `metrics.json` exist to detect exactly this (see 4.2).

## 4. How it works

### 4.1 Data (`data.py`, `arrays.py`)
- Official GTSRB partitions are used. The official **test set** (12,630 images) is never touched until the final evaluation.
- The official training images are divided into **train / validation** with a **track-based stratified split**:
  GTSRB contains 30 almost identical frames of each physical sign ("track"). Splitting single images would put
  near-duplicates into both subsets and make validation scores too optimistic, so whole tracks are assigned to a subset
  (about 15 % of the tracks of every class go to validation, random seed 42).
- Images are resized to 32 x 32 RGB and normalised with the per-channel mean/std of the **training** set only
  (stored in `split.json`).
- Augmentation (**training set only**): rotation +-10 deg, shift 10 %, scale 0.9-1.1, brightness/contrast/saturation jitter.
  No horizontal flips (they would turn "turn left" into "turn right").
- `arrays.load_arrays("train" | "val" | "test")` returns `(X, y)` with `X` = uint8 array `(N, 32, 32, 3)` for models that do not use
  PyTorch loaders. The first call builds a cache in `data/cache/`.

### 4.2 Model, training, evaluation
- **CNN** (`deeplearning.py`): 3 blocks of [max-pool, conv3x3, BN, ReLU, conv3x3, BN, dropout] with widths 64/128/256, adaptive
  average pool to 4 x 4, then FC 4096 -> 512 -> 43. 3,266,923 parameters. Layer table: `docs/REPORT_DRAFT.md`, section 3.2.
- **Training** (`training.py`): Adam (lr 1e-3, weight decay 1e-4), cross-entropy, batch 64, `ReduceLROnPlateau` on validation loss.
  After each epoch the validation set is scored; the checkpoint with the best **validation accuracy** is saved.
  Every hyper-parameter is a command-line option (`python src/training.py --help`).
- **Evaluation** (`evaluate.py`): `evaluate_model(...)` is the single function that computes the metrics for *every* model:
  accuracy, macro precision / recall / F1, top-3 accuracy, per-class table, confusion matrix (csv + png), the 20 most frequent
  confusions, the 5 weakest classes, parameters, training time and inference time per image. It writes
  `results/<model>/metrics.json` etc. and stamps a **split fingerprint** (hash of the file lists of train/val/test) into the metrics.
  `compare(...)` prints a warning when two models carry different fingerprints (= different splits).
- **Error analysis** (`error_analysis.py`): lists every wrong test image with its confidence, renders the most confident
  mistakes, and shows how the error rate depends on image brightness and original image size.

## 5. Results so far (test set, 12,630 images)

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Top-3 acc. | Parameters | Train time | Inference |
|---|---|---|---|---|---|---|---|---|
| Custom CNN | 0.9227 | 0.8952 | 0.8801 | 0.8822 | 0.9764 | 3,266,923 | 39 min (MPS) | 0.04 ms / image (batched, GPU) |
| HOG + SVM | run `training_svm.py` + `evaluate_svm.py` | | | | | n/a (support vectors) | | |

Best validation accuracy 0.9416 (epoch 25 of 25). Weakest classes: Pedestrians (F1 0.614), Dangerous curve to the left (0.618),
Beware of ice/snow (0.662). Most frequent confusions are between speed limits (120 vs 80, 50 vs 30, 100 vs 80).

## 6. The second model: HOG + SVM (`svm_features.py`, `training_svm.py`, `evaluate_svm.py`)

It follows the same rules as the CNN (assignment section 4), which is what makes the comparison valid:

1. **Same data and split**: images come from `arrays.load_arrays(...)` (32 x 32 RGB, from `splits/split.json`). No second split is made.
2. **Features**: each image -> grayscale -> CLAHE (local contrast equalisation, helps the many dark images) -> HOG
   (9 orientations, 4 x 4 pixel cells, 2 x 2 cell blocks) = 1,764 numbers. Features are cached in `data/cache/`.
3. **Model**: `StandardScaler` + `SVC(kernel="rbf")` in one scikit-learn pipeline, **fitted on the training set only**
   (so the scaler never sees validation or test data). `C` is chosen on the **validation** set (grid 1, 10, 50; `--C` and `--gamma` change it).
4. **Evaluation**: `evaluate_svm.py` scores the test set once with the shared `evaluate_model(...)`, so accuracy, macro P/R/F1, top-3 accuracy,
   confusion matrix etc. are computed exactly as for the CNN. The SVM's one-vs-rest scores are used as class scores for top-3;
   the inference time includes the HOG extraction. The "confidence" shown by the GUI / error analysis is a softmax over these scores
   (a relative score, not a calibrated probability).
5. `python src/evaluate.py compare results/cnn results/svm` prints a warning if the two models were evaluated on different splits.

Why these two models? The SVM works on hand-designed features (HOG describes edge directions = sign shapes), the CNN learns its
features from the pixels - the comparison shows what learned features buy and what they cost (parameters, training time).

## 7. The GUI (`gui.py`, `predict.py`)

`python src/gui.py`: **Load image...** (png / jpg / ppm ...), choose **CNN**, **SVM** or **Both**, press **Recognise**. The image is shown,
and for every chosen model the predicted sign and the top-3 classes with confidence bars. Models that are not trained yet are greyed out.
`predict.py` holds the actual inference code (`Recognizer.predict(image, "cnn" | "svm", k=3)`), the GUI is a thin layer on top of it.
The CNN input goes through the same `data.eval_transform` (resize to 32 x 32, normalise with the training mean/std stored in `cnn.pt`)
as during evaluation; the SVM input uses the same resize and `svm_features.hog_features`.
Works best with cropped sign images like GTSRB; a photo with a sign somewhere in a street scene would first need sign detection (out of scope).

## 8. Known issues / things to check

- **Dataset size.** `split.json` contains 26,640 train+val images (888 tracks); the official GTSRB training set is
  documented as 39,209 images (1,307 tracks), and several classes stop at exactly 50 tracks. Check with
  `ls data/gtsrb/GTSRB/Training/00001 | wc -l` (official: 2,220). If the download is complete, `make_split` drops images
  and should be fixed, and the models retrained; if it is intentional, describe it in the report.
- `src/deeplearning.py` contains the same code twice (harmless, nothing was changed).
- `requirements.txt` pins exact versions; if `pip install` fails on a version, relax the pin (e.g. `torch>=2.2`).
- The README of the original repository said `src/dataset.py`; the real file is `src/downDataSet.py`.
