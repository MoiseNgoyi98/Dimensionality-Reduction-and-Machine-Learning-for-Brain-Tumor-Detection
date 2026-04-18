# MRI Brain Tumor Classification Using PCA and SVD

---

## 1. Project Overview

This project performs brain tumor classification from MRI images using:

- Principal Component Analysis (PCA)
- Singular Value Decomposition (SVD)
- Support Vector Machine (SVM)
- Random Forest (RF)

The goal is to compare:

1. Reduced features (PCA / SVD)
2. Original high-dimensional features
3. Reconstruction quality
4. Classification performance

---

## 2. Project Architecture

```
MRI_Tumor_Classification/
│
├── data_loader.py
├── pca_module.py
├── svd_module.py
├── main.py
├── main_original.py
│
├── requirements.txt
├── README.md
│
├── plots/
├── plots_original/
│
└── dataset/
    ├── Training/
    └── Testing/
```

---

## 3. Data Preprocessing Pipeline

The preprocessing pipeline consists of three main steps:

### 1️⃣ Image Resizing
All MRI images are resized to 128×128 pixels.

### 2️⃣ Intensity Normalization
Pixel values are scaled to the range [0, 1].

### 3️⃣ Data Flattening
Each 2D image is converted into a 1D vector:

128 × 128 = 16384 features

---

## 4. File Descriptions

---

### data_loader.py

Purpose:
- Loads MRI images
- Converts them to grayscale
- Resizes images
- Normalizes pixel values
- Flattens images into vectors
- Saves:
  - X_train.npy
  - y_train.npy
  - X_test.npy
  - y_test.npy

Execution:

```
python data_loader.py
```

---

### pca_module.py

Purpose:
- Applies PCA with randomized solver
- Reduces dimensionality to k components
- Reconstructs images
- Computes:
  - Explained variance
  - Mean Squared Error (MSE)
  - PSNR
  - Computation time

---

### svd_module.py

Purpose:
- Applies Truncated SVD
- Projects data into lower-dimensional space
- Reconstructs images manually
- Computes:
  - Explained variance
  - MSE
  - PSNR
  - Computation time

---

### main.py

Purpose:
- Standardizes data
- Applies PCA and SVD
- Trains:
  - SVM
  - Random Forest
- Performs GridSearchCV
- Computes:
  - Best CV F1-score
  - Test Weighted F1-score
  - Confusion matrices
- Saves plots in:
  - plots/

Execution:

```
python main.py
```

---

### main_original.py

Purpose:
- Uses original (non-reduced) features
- Trains SVM and Random Forest
- Performs GridSearchCV
- Computes:
  - Best CV F1-score
  - Test Weighted F1-score
  - Confusion matrices
- Saves plots in:
  - plots_original/

Execution:

```
python main_original.py
```

---

## 5. Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Macro Average
- Weighted Average
- Cross-validation F1
- Test Weighted F1

---

## 6. Installation

Install dependencies:

```
pip install -r requirements.txt
```

---

## 7. Execution Steps

Step 1: Prepare data

```
python data_loader.py
```

Step 2: Run reduced-feature experiment

```
python main.py
```

Step 3: Run original-feature experiment

```
python main_original.py
```

---

## 8. Output

The project generates:

- Confusion matrices
- F1-score comparison curves
- Reconstruction visualization
- PCA vs SVD metric comparison

---
