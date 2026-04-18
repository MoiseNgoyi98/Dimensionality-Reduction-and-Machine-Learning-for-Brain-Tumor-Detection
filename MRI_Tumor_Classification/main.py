# ============================================================
# MRI Tumor Classification with PCA, SVD, SVM and Random Forest
# Using Dimension-Reduced Features (PCA, SVD)
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

from pca_module import apply_pca_with_variance
from svd_module import apply_svd_with_variance

# ======================
# Create plots directory
# ======================
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

tumor_labels = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

# ======================
# 1. Load Data
# ======================
X_train = np.load("X_train.npy")
X_test = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")

# ======================
# 2. Standardization
# ======================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ======================
# 3. PCA & SVD with reconstruction
# ======================
k_features = 500

X_train_pca, X_test_pca, X_train_reconstructed_pca, X_test_reconstructed_pca, \
    pca_model, mse_pca, psnr_pca, time_pca = apply_pca_with_variance(
        X_train_scaled, X_test_scaled, k_features)

X_train_svd, X_test_svd, X_train_reconstructed_svd, X_test_reconstructed_svd, \
    svd_model, mse_svd, psnr_svd, time_svd = apply_svd_with_variance(
        X_train_scaled, X_test_scaled, k_features)


# ======================
# 4. Visualize original vs reconstructed images
# ======================
def plot_original_vs_reconstructed():
    img_size = int(np.sqrt(X_train.shape[1]))  # assume square images
    num_images = 3

    fig, axes = plt.subplots(num_images, 3, figsize=(13, 10))
    for i in range(num_images):
        # Original
        axes[i, 0].imshow(X_train[i].reshape(img_size, img_size), cmap='gray')
        axes[i, 0].set_title("Original")
        axes[i, 0].axis('off')

        # Reconstructed PCA
        axes[i, 1].imshow(X_train_reconstructed_pca[i].reshape(img_size, img_size), cmap='gray')
        axes[i, 1].set_title("Reconstructed PCA")
        axes[i, 1].axis('off')

        # Reconstructed SVD
        axes[i, 2].imshow(X_train_reconstructed_svd[i].reshape(img_size, img_size), cmap='gray')
        axes[i, 2].set_title("Reconstructed SVD")
        axes[i, 2].axis('off')

    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/original_vs_reconstructed.png")
    plt.close()


plot_original_vs_reconstructed()

# ======================
# 5. Hyperparameter grids
# ======================
svm_param_grid = {
    'C': [0.01, 0.1, 1, 10, 50, 100],
    'gamma': ['scale'],
    'kernel': ['rbf'],
    'class_weight': ['balanced']
}

rf_param_grid = {
    'n_estimators': [100, 150, 200],
    'max_depth': [None, 10, 20],
    'max_features': ['sqrt', 'log2'],
    'class_weight': ['balanced']
}


# ======================
# 6. SVM with Cross-Validation
# ======================
def run_svm_with_cv(X_train, X_test, y_train, y_test, method_name):
    grid = GridSearchCV(
        SVC(random_state=42),
        svm_param_grid,
        scoring='f1_weighted',
        cv=5,
        return_train_score=True,
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print(f"\n===== {method_name} SVM Results =====")
    print("Best Parameters:", grid.best_params_)
    print("Best CV F1 Score:", grid.best_score_)

    # Predictions on test set
    y_test_pred = grid.best_estimator_.predict(X_test)
    cm = confusion_matrix(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, average='weighted')
    print("Test Weighted F1 Score:", test_f1)
    print(classification_report(y_test, y_test_pred, target_names=tumor_labels))

    # Confusion matrix plot
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title(f"{method_name} SVM - Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(tumor_labels))
    plt.xticks(tick_marks, tumor_labels, rotation=45)
    plt.yticks(tick_marks, tumor_labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, cm[i, j],
                ha='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black'
            )

    plt.tight_layout()
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.savefig(f"{PLOT_DIR}/{method_name}_SVM_confusion_matrix.png")
    plt.close()

    # Train vs Validation F1 vs C
    C_values = [p['C'] for p in grid.cv_results_['params']]
    train_f1 = grid.cv_results_['mean_train_score']
    val_f1 = grid.cv_results_['mean_test_score']

    plt.figure(figsize=(8, 5))
    plt.plot(C_values, train_f1, 'o-', label='Train F1')
    plt.plot(C_values, val_f1, 's--', label='Validation F1')
    plt.xscale('log')
    plt.xlabel("C (log scale)")
    plt.ylabel("Weighted F1 Score")
    plt.title(f"{method_name} SVM - Train vs Validation F1")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{PLOT_DIR}/{method_name}_SVM_F1_curve.png")
    plt.close()

    return cm, grid.best_score_, test_f1


# ======================
# 7. Random Forest with Cross-Validation
# ======================
def run_random_forest_with_cv(X_train, X_test, y_train, y_test, method_name):
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        rf_param_grid,
        scoring='f1_weighted',
        cv=5,
        return_train_score=True,
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print(f"\n===== {method_name} Random Forest Results =====")
    print("Best Parameters:", grid.best_params_)
    print("Best CV F1 Score:", grid.best_score_)

    # Predictions on test set
    y_test_pred = grid.best_estimator_.predict(X_test)

    test_f1 = f1_score(y_test, y_test_pred, average='weighted')
    print("Test Weighted F1 Score:", test_f1)

    cm = confusion_matrix(y_test, y_test_pred)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title(f"{method_name} RF - Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(tumor_labels))
    plt.xticks(tick_marks, tumor_labels, rotation=45)
    plt.yticks(tick_marks, tumor_labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, cm[i, j],
                ha='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black'
            )

    plt.tight_layout()
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.savefig(f"{PLOT_DIR}/{method_name}_RF_confusion_matrix.png")
    plt.close()

    print("\nClassification report (Random Forest):")
    print(classification_report(y_test, y_test_pred, target_names=tumor_labels))

    return cm, grid.best_score_, test_f1


# ======================
# 8. Run models on PCA & SVD features
# ======================
cm_pca_svm, cv_f1_pca_svm, test_f1_pca_svm = run_svm_with_cv(
    X_train_pca, X_test_pca, y_train, y_test, "PCA"
)
cm_svd_svm, cv_f1_svd_svm, test_f1_svd_svm = run_svm_with_cv(
    X_train_svd, X_test_svd, y_train, y_test, "SVD"
)

cm_pca_rf, cv_f1_pca_rf, test_f1_pca_rf = run_random_forest_with_cv(
    X_train_pca, X_test_pca, y_train, y_test, "PCA"
)
cm_svd_rf, cv_f1_svd_rf, test_f1_svd_rf = run_random_forest_with_cv(
    X_train_svd, X_test_svd, y_train, y_test, "SVD"
)

print("\nAll plots (reduced features) saved inside 'plots/' folder.")


# ======================
# 9. IEEE-Style Metrics Comparison (PCA vs SVD)
# ======================
def plot_pca_svd_metrics_ieee(plot_dir="plots"):
    os.makedirs(plot_dir, exist_ok=True)

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 11,
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'legend.fontsize': 10
    })

    methods = ['PCA', 'SVD']
    colors = ['#1f77b4', '#2ca02c']

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1) Computation Time
    time_values = [time_pca, time_svd]
    axes[0].bar(methods, time_values, color=colors, edgecolor='black')
    axes[0].set_title("Computation Time")
    axes[0].set_ylabel("Time (seconds)")
    for i, v in enumerate(time_values):
        axes[0].text(i, v, f"{v:.3f}", ha='center', va='bottom')

    # 2) MSE
    mse_values = [mse_pca, mse_svd]
    axes[1].bar(methods, mse_values, color=colors, edgecolor='black')
    axes[1].set_title("Mean Squared Error (MSE)")
    axes[1].set_ylabel("MSE")
    for i, v in enumerate(mse_values):
        axes[1].text(i, v, f"{v:.5f}", ha='center', va='bottom')

    # 3) PSNR
    psnr_values = [psnr_pca, psnr_svd]
    axes[2].bar(methods, psnr_values, color=colors, edgecolor='black')
    axes[2].set_title("Peak Signal-to-Noise Ratio (PSNR)")
    axes[2].set_ylabel("PSNR (dB)")
    for i, v in enumerate(psnr_values):
        axes[2].text(i, v, f"{v:.2f}", ha='center', va='bottom')

    fig.suptitle("Performance Comparison: PCA vs SVD", fontweight='bold')

    plt.tight_layout()
    plt.savefig(f"{plot_dir}/pca_vs_svd_ieee_style.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("IEEE-style metrics comparison saved.")


plot_pca_svd_metrics_ieee()


# ======================
# 10. Courbes Best CV F1 vs Test F1 (SVM + RF, PCA/SVD)
# ======================
def plot_cv_vs_test_f1_curve(best_cv_f1, test_f1, method_name, plot_dir="plots"):
    plt.figure(figsize=(6, 4))

    metrics = ['Best CV F1', 'Test Weighted F1']
    scores = [best_cv_f1, test_f1]

    plt.plot(metrics, scores, marker='o', linestyle='-', color='#1f77b4',
             linewidth=2, markersize=8)

    for i, score in enumerate(scores):
        plt.text(i, score + 0.005, f"{score:.3f}", ha='center', va='bottom',
                 fontweight='bold')

    plt.ylim(0, 1.05)
    plt.ylabel("Weighted F1 Score")
    plt.title(f"{method_name} - Best CV F1 vs Test Weighted F1")
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(f"{plot_dir}/{method_name}_cv_vs_test_f1_curve.png", dpi=300)
    plt.close()

    print(f"{method_name} CV vs Test F1 curve saved.")


plot_cv_vs_test_f1_curve(cv_f1_pca_svm, test_f1_pca_svm, "PCA_SVM")
plot_cv_vs_test_f1_curve(cv_f1_svd_svm, test_f1_svd_svm, "SVD_SVM")
plot_cv_vs_test_f1_curve(cv_f1_pca_rf,  test_f1_pca_rf,  "PCA_RF")
plot_cv_vs_test_f1_curve(cv_f1_svd_rf,  test_f1_svd_rf,  "SVD_RF")