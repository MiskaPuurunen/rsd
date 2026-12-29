# Traffic Sign Recognition on GTSRB: a Custom CNN versus a Traditional Machine-Learning Model
*Draft. All CNN numbers below come from `results/` (test set evaluated once). Lines marked **TODO** need the second model,
the GUI or the team's own wording. Final deliverable: PDF, with figures from `results/`.*

## Abstract
We build a traffic sign recognition system for the 43 classes of the German Traffic Sign Recognition Benchmark (GTSRB) and compare
a custom convolutional neural network with **TODO: second model** under identical conditions. The CNN reaches 92.3 % test accuracy
(macro-F1 0.882, top-3 accuracy 97.6 %) with 3.27 M parameters. **TODO: one sentence on the second model and the trade-off.**
A Tkinter GUI demonstrates both models on user-selected images.

## 1. Introduction
Traffic sign recognition is a core function of driver-assistance systems and autonomous vehicles. The task is hard because signs
are small, photographed in changing light, blurred by motion, partly occluded, and several classes differ only in small details
(e.g. the digits of speed limits). Objectives: (1) prepare GTSRB with a leakage-free split, (2) design and train two models of
different families, (3) compare them with the same metrics on the same test set, (4) provide a GUI. Applications: driver assistance,
intelligent transportation systems.

## 2. Dataset and Preprocessing
*(Details: `DATASET.md`, `results/figures/dataset_summary.md`.)*
- GTSRB, 43 classes, PPM images, original size 25-266 px (median 43 x 43). Test labels from `GT-final_test.csv`.
- Subsets: train 22,530 / validation 4,110 / official test 12,630 images (57.4 % / 10.5 % / 32.2 %).
- Class imbalance: 120 to 1,260 training images per class (10.5 x). 29.9 % of the training images are very dark (mean pixel < 50).
  Figures: `results/figures/class_distribution.png`, `samples_per_class.png`, `image_sizes.png`, `brightness.png`.
- Preprocessing: resize to 32 x 32, RGB, normalisation with training-set mean (0.343, 0.313, 0.322) and std (0.274, 0.261, 0.267).
- Augmentation (training only): rotation +-10 deg, translation 10 %, scale 0.9-1.1, brightness/contrast 0.3 and saturation 0.2 jitter;
  no flips because left/right signs would change meaning (`results/figures/augmentation_examples.png`).
- Challenges and limitations: imbalance, dark and low-resolution images, 32 x 32 resolution, German signs only.
  **TODO: explain/resolve the training-set size question (README section 8) before submitting.**

## 3. Methodology
### 3.1 Traditional model: HOG + SVM
*Features.* Each 32 x 32 image is converted to grayscale, locally contrast-normalised (CLAHE) and described with Histograms of Oriented
Gradients: gradient orientations (9 bins) are histogrammed in 4 x 4 pixel cells and normalised over 2 x 2 cell blocks (L2-Hys), giving
1,764 features. HOG captures the edge directions that define sign shapes (triangle, circle, octagon) and is fairly robust to lighting.
*Classifier.* A Support Vector Machine finds the maximum-margin boundary between classes; with the RBF kernel
k(x, x') = exp(-gamma * ||x - x'||^2) the boundary can be non-linear. The 43 classes are handled one-vs-one (scikit-learn `SVC`).
Important hyper-parameters: C (penalty for margin violations; small = smoother boundary) and gamma (kernel width; here "scale",
1 / (n_features * variance of the features)). Features are standardised (zero mean, unit variance) with statistics from the training set only.
C was chosen from {1, 10, 50} on the validation set: **TODO best C and validation accuracies from `results/svm_history.json`**.

### 3.2 Custom CNN
A CNN learns filters that respond to local patterns (edges, corners, shapes) and stacks them into increasingly abstract features.
Components used: convolution (3 x 3, padding 1), batch normalisation (stabilises and speeds up training), ReLU, max-pooling
(halves the resolution, adds small translation invariance), dropout (regularisation), fully connected layers, softmax with cross-entropy loss.

| Stage | Operation | Output shape | Parameters |
|---|---|---|---|
| Input | RGB image | 3 x 32 x 32 | - |
| Block 1 | MaxPool 2 | 3 x 16 x 16 | 0 |
| | Conv 3x3, 3 -> 64, BN, ReLU | 64 x 16 x 16 | 1,920 |
| | Conv 3x3, 64 -> 64, BN, Dropout 0.1 | 64 x 16 x 16 | 37,056 |
| Block 2 | ReLU, MaxPool 2 | 64 x 8 x 8 | 0 |
| | Conv 3x3, 64 -> 128, BN, ReLU | 128 x 8 x 8 | 74,112 |
| | Conv 3x3, 128 -> 128, BN, Dropout 0.1 | 128 x 8 x 8 | 147,840 |
| Block 3 | ReLU, MaxPool 2 | 128 x 4 x 4 | 0 |
| | Conv 3x3, 128 -> 256, BN, ReLU | 256 x 4 x 4 | 295,680 |
| | Conv 3x3, 256 -> 256, BN, Dropout 0.1 | 256 x 4 x 4 | 590,592 |
| Head | AdaptiveAvgPool 4x4 (no-op here), ReLU, Flatten | 4096 | 0 |
| | Linear 4096 -> 512, ReLU, Dropout 0.3 | 512 | 2,097,664 |
| | Linear 512 -> 43 (logits) | 43 | 22,059 |
| **Total** | | | **3,266,923** |

(Parameter counts include batch-norm weights; the total equals the value reported by `count_paras`.)

## 4. System Implementation
Workflow: download (`downDataSet.py`) -> split + statistics (`data.py`, `explore_data.py`) -> train (`training.py`) -> evaluate once on
test (`evaluate_cnn.py`, shared `evaluate.py`) -> error analysis (`error_analysis.py`) -> comparison (`evaluate.py compare`) -> GUI.
Implementation: Python, PyTorch, scikit-learn (metrics), pandas, matplotlib. Decisions that protect validity: whole-track split,
statistics from training data only, split fingerprints in every metrics file, one shared evaluation function.
GUI (`gui.py`, Tkinter): load an image, display it, choose CNN / SVM / both, run recognition, show the predicted sign and the top-3 classes with confidence bars; inference code in `predict.py`. **TODO: add 2-3 screenshots.**

## 5. Experimental Setup
- Data splitting: see section 2; made once (`splits/split.json`, seed 42), same file used by all models.
- CNN training: Adam, learning rate 1e-3, weight decay 1e-4, batch size 64, 25 epochs, `ReduceLROnPlateau` (factor 0.5, patience 2) on
  validation loss, dropout 0.1 (conv) / 0.3 (FC), widths 64/128/256, FC size 512, seed 42. Checkpoint = epoch with best validation accuracy.
- Hardware: Apple MPS GPU; training time 2,348 s (39 min).
- SVM: HOG features (section 3.1), `StandardScaler` + RBF `SVC`, C in {1, 10, 50} selected on the validation set, gamma = "scale"; **TODO: hardware, fitting time (`results/svm_history.json`)**.

## 6. Results and Analysis
### 6.1 CNN (test set, 12,630 images)
| Accuracy | Macro precision | Macro recall | Macro F1 | Top-3 acc. | Inference | Parameters | Train time |
|---|---|---|---|---|---|---|---|
| 0.9227 | 0.8952 | 0.8801 | 0.8822 | 0.9764 | 0.042 ms/img (batched, GPU) | 3,266,923 | 2,348 s |

Figures: learning curves `results/cnn_curves.png`; confusion matrix `results/cnn/confusion_matrix.png`;
per-class table `results/cnn/per_class.csv`; top confusions `results/cnn/top_confusions.csv`.

Learning curves: training accuracy reaches 99.2 % and validation accuracy 94.2 % (validation loss 0.227 vs. training loss 0.025) -
a visible generalisation gap, limited by dropout and augmentation. Validation accuracy was still rising at epoch 25 (best epoch = last).
Test accuracy (92.3 %) is lower than validation accuracy (94.2 %): the official test tracks come from different physical signs.

Class-wise: weakest classes are Pedestrians (F1 0.614), Dangerous curve to the left (0.618), Beware of ice/snow (0.662), Double curve (0.674),
Road narrows on the right (0.704) - all rare classes (60-120 test images) with similar triangular warning signs.
Most frequent confusions: Speed limit 120 -> 80 (32 images), 50 -> 30 (32), Right-of-way -> Beware of ice/snow (31),
Double curve -> Slippery road (30), 100 -> 80 (30), 30 -> 50 (30).

### 6.2 Comparison of both models
**TODO (after running `training_svm.py` and `evaluate_svm.py`):** insert `results/comparison/comparison.md`, `metrics_bar.png`, `per_class_f1.png` (created by `python src/evaluate.py compare results/cnn results/svm`) and the SVM results: accuracy, macro P/R/F1, top-3, support vectors, training and inference time, `results/svm/confusion_matrix.png`.

## 7. Discussion
- **Errors** (`python src/error_analysis.py`: `results/cnn/misclassified_examples.png`, `error_summary.json`): **TODO** - paste the error rate by brightness and
  by original image size and comment (expected: dark and tiny images are harder).
- Likely causes of the CNN's mistakes (verify with the error analysis): at 32 x 32 px the digits of speed limits and the small pictograms inside
  warning triangles are only a few pixels wide; rare classes have few training tracks; very dark images.
- The first operation of the network is a max-pool, so the image is reduced to 16 x 16 before any convolution - a possible loss of detail.
- Possible improvements: higher input resolution or removing the first pooling, longer training (validation accuracy still rising),
  class-weighted loss or oversampling for rare classes, stronger augmentation for dark images, ensembles.
- Strengths/weaknesses of both models, practical factors (training time, inference time, size): **TODO** after the comparison.

## 8. Conclusion
The custom CNN solves 43-class traffic sign classification with 92.3 % test accuracy under a leakage-free experimental design.
**TODO: summary of the comparison.** Future work: sign detection in full scenes, real-time video, robustness to weather and lighting.

## Declaration of AI Usage
**TODO - edit so it is true for your team.** Example: "Claude (Anthropic) was used to generate parts of the project scaffolding (evaluation and
error-analysis scripts, README, dataset description, report outline) and for debugging help. All code was reviewed, run and understood by the team;
experiments, results and analysis are our own."

## References
Stallkamp et al., *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition*, Neural Networks, 2012 (GTSRB);
PyTorch; scikit-learn.
