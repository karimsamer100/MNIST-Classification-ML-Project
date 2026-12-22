<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/dark/header.svg"><img src="docs/assets/light/header.svg" alt="MNIST, by hand: five classifiers and PCA in plain NumPy. 89.21% test accuracy on ten classes, 99.95% on 0 vs 1, zero ML libraries." width="100%"></picture>

A complete handwritten-digit classification pipeline where every algorithm is written by hand: the models, PCA, the stratified split, cross-validation and all the metrics. NumPy does the array maths, pandas only reads the CSV files, and there is no scikit-learn anywhere.

<sub><code>Python 3.12</code> <code>NumPy</code> <code>pandas</code> <code>Matplotlib</code> <code>Docker</code></sub>

[Results](#results) · [What the models learned](#what-the-models-learned) · [Error analysis](#error-analysis) · [How it works](#how-it-works) · [Run it](#run-it) · [Reports](#reports)

| Phase | Task | Top test result | Test accuracy | Test F1 |
| :-- | :-- | :-- | --: | --: |
| **1** | Binary: 0 vs 1 | Logistic regression, raw pixels | **99.95%** | 0.9996 |
| **2** | All ten digits | Softmax regression, raw pixels | **89.21%** | 0.8903 (macro) |

## The most interesting result

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/dark/pca.svg"><img src="docs/assets/light/pca.svg" alt="Gaussian Naive Bayes goes from 48.14% test accuracy on raw pixels to 87.85% on 50 PCA components." width="100%"></picture>

Naive Bayes assumes that features are independent. Neighbouring pixels are anything but, so on raw pixels the model collapses to **48.14%**. PCA rotates the data onto uncorrelated axes, which brings it much closer to what the model assumes, and the same classifier reaches **87.85%** with 94% fewer features.

The effect reverses in Phase 1. On the easy 0 vs 1 task Naive Bayes is already at 99.72%, and PCA lowers it to 98.44%. The lesson is to match the representation to the model's assumptions, not to apply PCA by default.

## Results

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/dark/results.svg"><img src="docs/assets/light/results.svg" alt="Test accuracy on ten digits for softmax regression, Gaussian Naive Bayes and nearest centroid, on raw pixels and after PCA." width="100%"></picture>

- **Softmax regression is the most reliable model.** It has the top test score in both phases and loses less than one point after PCA.
- **Nearest centroid is a strong baseline.** Comparing an image with ten average digits already gets 82%, with no hyperparameters.
- **0 vs 1 is almost linearly separable.** On raw pixels all three Phase 1 models pass 99% F1.

<details>
<summary><b>Phase 2: full tables (ten digits)</b></summary>

48,004 train · 11,996 validation · 10,000 test. PCA keeps 50 components and 82.47% of the variance. Precision, recall and F1 are macro-averaged.

**Validation, raw features**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Softmax regression** | **0.8827** | **0.8816** | **0.8809** | **0.8809** |
| Gaussian Naive Bayes | 0.4777 | 0.6294 | 0.4695 | 0.3726 |
| Nearest centroid | 0.8054 | 0.8093 | 0.8020 | 0.8032 |

**Validation, after PCA**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Softmax regression | 0.8734 | 0.8726 | 0.8715 | 0.8713 |
| Gaussian Naive Bayes | 0.8670 | 0.8665 | 0.8659 | 0.8659 |
| Nearest centroid | 0.8039 | 0.8076 | 0.8004 | 0.8016 |

**Test, raw features**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Softmax regression** | **0.8921** | **0.8910** | **0.8905** | **0.8903** |
| Gaussian Naive Bayes | 0.4814 | 0.6355 | 0.4740 | 0.3770 |
| Nearest centroid | 0.8200 | 0.8231 | 0.8170 | 0.8180 |

**Test, after PCA**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Softmax regression | 0.8840 | 0.8832 | 0.8824 | 0.8821 |
| Gaussian Naive Bayes | 0.8785 | 0.8780 | 0.8778 | 0.8776 |
| Nearest centroid | 0.8162 | 0.8194 | 0.8131 | 0.8141 |

</details>

<details>
<summary><b>Phase 1: full tables (0 vs 1)</b></summary>

10,133 train · 2,532 validation · 2,115 test. PCA keeps 50 components and 90.37% of the variance.

**Validation, raw features**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN (k=3) | 0.9992 | 0.9985 | 1.0000 | 0.9993 |
| Logistic regression | 0.9972 | 0.9978 | 0.9970 | 0.9974 |
| Gaussian Naive Bayes | 0.9937 | 0.9941 | 0.9941 | 0.9941 |

**Test, raw features**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN (k=3) | 0.9991 | 0.9982 | 1.0000 | 0.9991 |
| **Logistic regression** | **0.9995** | **0.9991** | **1.0000** | **0.9996** |
| Gaussian Naive Bayes | 0.9972 | 0.9974 | 0.9974 | 0.9974 |

**Test, after PCA**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN (k=3) | 0.9991 | 0.9982 | 1.0000 | 0.9991 |
| Logistic regression | 0.9991 | 0.9982 | 1.0000 | 0.9991 |
| Gaussian Naive Bayes | 0.9844 | 1.0000 | 0.9709 | 0.9852 |

After PCA, Naive Bayes keeps perfect precision but its recall falls: it becomes too conservative about calling a digit 1.

</details>

## What the models learned

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/dark/seen.svg"><img src="docs/assets/light/seen.svg" alt="Mean digit images, softmax weights for each digit, and the first ten PCA components." width="100%"></picture>

These are the actual parameters, reshaped to 28×28. Nearest centroid stores ten average digits. Softmax learns where ink should be (positive) and should not be (negative) for each digit: the zero has a strong negative centre. PCA finds the strokes that vary most across all digits.

## Error analysis

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/dark/confusion.svg"><img src="docs/assets/light/confusion.svg" alt="Confusion matrix of softmax regression on the test set, with recall per digit and the five most common mix-ups." width="100%"></picture>

The mistakes are the ones a person might make: 4 and 9 share a loop, 3 and 5 share their curves. Digit 5 is the hardest at 80.0% recall, and digit 0 is nearly solved at 97.4%.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/dark/curve.svg"><img src="docs/assets/light/curve.svg" alt="Learning curve: train and validation macro F1 converge near 0.88." width="100%"></picture>

Training and validation F1 stay within about 0.004 of each other from 40% of the data onwards, so the model is not overfitting and more data barely helps. Going well past 89% would need a more flexible model, not more examples.

<details>
<summary><b>Hyperparameter tuning and regularisation</b></summary>

3-fold stratified cross-validation on 15,000 training samples:

| Learning rate | λ (L2) | Mean accuracy | Mean macro F1 |
|---|---|---|---|
| 0.05 | 0 | 0.8673 | 0.8666 |
| **0.1** | **0** | **0.8799** | **0.8794** |
| 0.1 | 0.001 | 0.8799 | 0.8794 |
| 0.1 | 0.01 | 0.8799 | 0.8794 |

A separate sweep of λ from 0 to 1.0 left validation F1 at 0.8809 every time. With no overfitting to correct, L2 had nothing to improve, so the final model uses λ = 0.

</details>

## How it works

```mermaid
flowchart LR
    A["28×28 image"] --> B["Flatten to 784<br/>scale to 0–1"]
    B --> C["Stratified split<br/>80 / 20"]
    C --> D["Raw pixels<br/>784 features"]
    C --> E["PCA<br/>50 components"]
    D --> F["Train models"]
    E --> F
    F --> G["Pick the best on<br/>validation F1"]
    G --> H["Report on<br/>the test set"]
```

| Written from scratch | How | Phase | Code |
| :-- | :-- | :-: | :-- |
| **KNN** | Euclidean distance, k = 3, majority vote | 1 | [`models_module.py`](src/phase1/models_module.py) |
| **Logistic regression** | Sigmoid, batch gradient descent, lr 0.1, 1,000 iterations | 1 | [`models_module.py`](src/phase1/models_module.py) |
| **Softmax regression** | Cross-entropy, batch gradient descent, lr 0.1, 300 iterations, optional L2 | 2 | [`models_module.py`](src/phase2/models_module.py) |
| **Gaussian Naive Bayes** | Per-feature Gaussian likelihoods, summed in log space to avoid underflow | 1, 2 | [`models_module.py`](src/phase2/models_module.py) |
| **Nearest centroid** | One mean vector per class, Euclidean distance | 2 | [`models_module.py`](src/phase2/models_module.py) |
| **PCA** | Covariance matrix, eigendecomposition, top 50 eigenvectors | 1, 2 | [`features_module.py`](src/phase2/features_module.py) |
| **Metrics** | Accuracy, precision, recall, F1 and confusion matrix, binary and macro | 1, 2 | [`evaluation_module.py`](src/phase2/evaluation_module.py) |
| **Cross-validation** | Stratified 3-fold grid search | 2 | [`phase2_cv_tuning.py`](src/phase2/phase2_cv_tuning.py) |

KNN is left out of Phase 2 on purpose: it compares every test image with every training image, which is too slow at 48,000 samples. Nearest centroid replaces it as the distance-based model.

**Evaluation protocol**

- Splits are stratified and seeded (random state 42), so runs are deterministic.
- PCA is fitted on the training split only, then applied to validation and test.
- The final model is chosen by validation macro F1. Test scores are reported for every model but are not used to choose.

## Run it

**1. Install**

```bash
git clone https://github.com/karimsamer100/MNIST-Classification-ML-Project.git
cd MNIST-Classification-ML-Project
pip install -r requirements.txt matplotlib
```

**2. Add the data.** The dataset is not stored in the repo. This downloads the original MNIST and writes the two CSV files the code expects (label first, then 784 pixels, no header):

```bash
mkdir -p MNIST-data
curl -o MNIST-data/mnist.npz https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
python -c "
import numpy as np
d = np.load('MNIST-data/mnist.npz')
for s in ('train', 'test'):
    x, y = d['x_' + s], d['y_' + s]
    np.savetxt(f'MNIST-data/mnist_{s}.csv', np.c_[y, x.reshape(len(x), -1)], fmt='%d', delimiter=',')
"
```

**3. Run from the repository root**

```bash
python src/phase1/main.py              # 0 vs 1
python src/phase2/main.py              # all ten digits
python src/phase2/phase2_cv_tuning.py  # cross-validation grid search
python src/phase2/l2_experiment        # L2 sweep
python src/phase2/learning_curve       # learning curve
```

Phase 1 is the slow one, because its KNN loops over every training image.

### Docker

The image runs the Phase 1 binary classifier with the data already inside:

```bash
docker pull karimsamer/mnist-classification-ml:latest
docker run --rm karimsamer/mnist-classification-ml:latest
```

It is published on [Docker Hub](https://hub.docker.com/r/karimsamer/mnist-classification-ml). To build it yourself, add the CSV files first (they are copied in at build time):

```bash
docker build -t mnist-phase1:latest .
docker run --rm --name mnist-phase1 mnist-phase1:latest
```

## Project structure

```text
├── src/
│   ├── phase1/                  0 vs 1
│   │   ├── main.py              full pipeline
│   │   ├── data_module.py       load, filter, normalise, split
│   │   ├── features_module.py   PCA
│   │   ├── models_module.py     KNN, logistic regression, Naive Bayes
│   │   └── evaluation_module.py metrics
│   └── phase2/                  ten digits
│       ├── main.py              full pipeline
│       ├── data_module.py       load, normalise, split
│       ├── features_module.py   PCA
│       ├── models_module.py     softmax, Naive Bayes, nearest centroid
│       ├── evaluation_module.py macro-averaged metrics
│       ├── phase2_cv_tuning.py  3-fold grid search
│       ├── l2_experiment        L2 sweep
│       ├── learning_curve       learning curve
│       └── gen_results.py       result plots
├── results/                     tables, figures and logs per phase
├── docs/                        reports and task descriptions
└── Dockerfile
```

## Reports

The maths, the experiments and the discussion are written up in full:

- [Phase 1 report: binary classification](docs/phase1/CSE382_Phase1_Report.pdf)
- [Phase 2 report: multi-class classification](docs/phase2/CSE382_Phase2_Report.pdf)
- Raw outputs: [`results/phase1`](results/phase1) and [`results/phase2`](results/phase2)

---

<div align="center">

**Karim Samer** · Computer Engineering · CAIE Program · Spring 2026

Submitted as Team 9 · Implementation by Karim Samer

*CSE382: Introduction to Machine Learning · Major Task Project*

</div>
