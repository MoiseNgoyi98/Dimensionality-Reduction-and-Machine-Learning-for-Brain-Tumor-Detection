# ============================================================
# MRI Tumor Classification with SVM and Random Forest
# Using Original (Non-Reduced) Features
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

# ======================
# Create plots directory
# ======================
PLOT_DIR = "plots_original"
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
# 2. Standardization (no PCA/SVD here)
# ======================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ======================
# 3. Hyperparameter grids (same as in main_reduced)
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
# 4. SVM with Cross-Validation (original features)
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

    y_test_pred = grid.best_estimator_.predict(X_test)
    cm = confusion_matrix(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, average='weighted')
    print("Test Weighted F1 Score:", test_f1)
    print(classification_report(y_test, y_test_pred, target_names=tumor_labels))

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title(f"{method_name} SVM - Confusion Matrix (Original)")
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
    plt.savefig(f"{PLOT_DIR}/{method_name}_SVM_confusion_matrix_original.png")
    plt.close()

    C_values = [p['C'] for p in grid.cv_results_['params']]
    train_f1 = grid.cv_results_['mean_train_score']
    val_f1 = grid.cv_results_['mean_test_score']

    plt.figure(figsize=(8, 5))
    plt.plot(C_values, train_f1, 'o-', label='Train F1')
    plt.plot(C_values, val_f1, 's--', label='Validation F1')
    plt.xscale('log')
    plt.xlabel("C (log scale)")
    plt.ylabel("Weighted F1 Score")
    plt.title(f"{method_name} SVM (Original) - Train vs Validation F1")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{PLOT_DIR}/{method_name}_SVM_F1_curve_original.png")
    plt.close()

    return cm, grid.best_score_, test_f1


# ======================
# 5. Random Forest with Cross-Validation (original features)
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

    print(f"\n===== {method_name} Random Forest Results (Original) =====")
    print("Best Parameters:", grid.best_params_)
    print("Best CV F1 Score:", grid.best_score_)

    y_test_pred = grid.best_estimator_.predict(X_test)
    test_f1 = f1_score(y_test, y_test_pred, average='weighted')
    print("Test Weighted F1 Score:", test_f1)

    cm = confusion_matrix(y_test, y_test_pred)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title(f"{method_name} RF - Confusion Matrix (Original)")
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
    plt.savefig(f"{PLOT_DIR}/{method_name}_RF_confusion_matrix_original.png")
    plt.close()

    print("\nClassification report (Random Forest - Original):")
    print(classification_report(y_test, y_test_pred, target_names=tumor_labels))

    return cm, grid.best_score_, test_f1


# ======================
# 6. Run models on ORIGINAL features
# ======================
print("\n==============================")
print("  MODELS ON ORIGINAL FEATURES ")
print("  (NO PCA / NO SVD)           ")
print("==============================\n")

cm_orig_svm, cv_f1_orig_svm, test_f1_orig_svm = run_svm_with_cv(
    X_train_scaled, X_test_scaled, y_train, y_test, "Original"
)

cm_orig_rf, cv_f1_orig_rf, test_f1_orig_rf = run_random_forest_with_cv(
    X_train_scaled, X_test_scaled, y_train, y_test, "Original"
)


# ======================
# 7. Courbes Best CV F1 vs Test F1 (Original only)
# ======================
def plot_cv_vs_test_f1_curve(best_cv_f1, test_f1, method_name, plot_dir="plots_original"):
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
    plt.title(f"{method_name} - Best CV F1 vs Test Weighted F1 (Original)")
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(f"{plot_dir}/{method_name}_cv_vs_test_f1_curve_original.png", dpi=300)
    plt.close()

    print(f"{method_name} CV vs Test F1 curve saved (original).")


plot_cv_vs_test_f1_curve(cv_f1_orig_svm, test_f1_orig_svm, "Original_SVM")
plot_cv_vs_test_f1_curve(cv_f1_orig_rf,  test_f1_orig_rf,  "Original_RF")

print("\nAll ORIGINAL-features plots saved inside 'plots_original/' folder.")