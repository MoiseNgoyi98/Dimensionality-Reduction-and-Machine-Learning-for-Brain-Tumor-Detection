import numpy as np
from sklearn.decomposition import PCA
import time

def apply_pca_with_variance(X_train, X_test, k):

    print(f"\n====== PCA Randomized ({k} principal components) ======")
    start_time = time.time()

    pca_model = PCA(
        n_components=k,
        svd_solver="randomized",
        random_state=42
    )

    X_train_pca = pca_model.fit_transform(X_train)
    X_test_pca = pca_model.transform(X_test)

    X_train_reconstructed = pca_model.inverse_transform(X_train_pca)
    X_test_reconstructed = pca_model.inverse_transform(X_test_pca)

    mse = np.mean((X_train - X_train_reconstructed) ** 2)
    psnr = 10 * np.log10(1.0**2 / mse)

    end_time = time.time()
    computation_time = end_time - start_time

    print("Original dimension:", X_train.shape[1])
    print("Reduced dimension:", pca_model.n_components_)
    print("Explained variance ratio sum:", np.sum(pca_model.explained_variance_ratio_))
    print("Reconstruction MSE:", mse)
    print("Reconstruction PSNR:", psnr, "dB")
    print("Computation time:", computation_time, "seconds")

    return (
        X_train_pca,
        X_test_pca,
        X_train_reconstructed,
        X_test_reconstructed,
        pca_model,
        mse,
        psnr,
        computation_time
    )
