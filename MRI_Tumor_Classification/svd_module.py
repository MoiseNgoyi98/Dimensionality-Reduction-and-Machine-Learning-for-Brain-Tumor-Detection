import numpy as np
from sklearn.decomposition import TruncatedSVD
import time

def apply_svd_with_variance(X_train, X_test, k):

    print(f"\n====== SVD Randomized (k = {k}) ======")
    start_time = time.time()

    svd_model = TruncatedSVD(n_components=k, random_state=42)
    X_train_svd = svd_model.fit_transform(X_train)
    X_test_svd = svd_model.transform(X_test)

    X_train_reconstructed = X_train_svd @ svd_model.components_
    X_test_reconstructed = X_test_svd @ svd_model.components_

    mse = np.mean((X_train - X_train_reconstructed) ** 2)
    psnr = 10 * np.log10(1.0 ** 2 / mse)

    end_time = time.time()
    computation_time = end_time - start_time

    print("Original dimension:", X_train.shape[1])
    print("Reduced dimension:", svd_model.n_components)
    print("Explained variance ratio sum:", np.sum(svd_model.explained_variance_ratio_))
    print("Reconstruction MSE:", mse)
    print("Reconstruction PSNR:", psnr, "dB")
    print("Computation time:", computation_time, "seconds")

    return (
        X_train_svd,
        X_test_svd,
        X_train_reconstructed,
        X_test_reconstructed,
        svd_model,
        mse,
        psnr,
        computation_time
    )
