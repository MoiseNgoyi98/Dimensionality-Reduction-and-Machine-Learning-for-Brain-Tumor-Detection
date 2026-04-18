import os
import cv2
import numpy as np

IMG_SIZE = 128  # Resize images to 128x128

# Class folder names (must match dataset exactly)
CLASSES = [
    "pituitary",
    "meningioma",
    "glioma",
    "notumor"
]


# ==============================
# Data Loading Function
# ==============================
def load_images_from_folder(folder_path):
    """
    Loads images from a given folder path (Training or Testing)

    Returns:
        X = feature vectors (flattened images)
        y = labels (0,1,2,3)
    """

    X = []
    y = []

    for label, class_name in enumerate(CLASSES):
        class_folder = os.path.join(folder_path, class_name)
        print(f"Loading class: {class_name}...")

        for file in os.listdir(class_folder):
            img_path = os.path.join(class_folder, file)

            # Read image in grayscale
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                print(f"Warning: Could not read image {img_path}")
                continue

            # Resize image
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            # Normalize
            img = img / 255.0

            X.append(img.flatten())
            y.append(label)

    return np.array(X), np.array(y)


# ==============================
# Main Execution
# ==============================
if __name__ == "__main__":

    print("\n==============================")
    print(" MRI DATASET LOADING STARTED ")
    print("==============================\n")

    train_path = "Training"
    test_path = "Testing"

    print("Loading Training Data...\n")
    X_train, y_train = load_images_from_folder(train_path)

    print("\nLoading Testing Data...\n")
    X_test, y_test = load_images_from_folder(test_path)

    print("\n==============================")
    print(" Dataset Loaded Successfully ")
    print("==============================")

    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)

    from collections import Counter
    print("\nClass distribution (Train):", Counter(y_train))
    print("Class distribution (Test):", Counter(y_test))

    # Save arrays
    np.save("X_train.npy", X_train)
    np.save("y_train.npy", y_train)
    np.save("X_test.npy", X_test)
    np.save("y_test.npy", y_test)

    print("\nSaved files:")
    print(" - X_train.npy")
    print(" - y_train.npy")
    print(" - X_test.npy")
    print(" - y_test.npy")
