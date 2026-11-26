import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    cohen_kappa_score
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import TEST_DIR, MODEL_PATH, IMAGE_SIZE, BATCH_SIZE, CLASS_NAMES

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run: python train.py")

    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Test folder not found: {TEST_DIR}")

    generator = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet.preprocess_input
    ).flow_from_directory(
        str(TEST_DIR), target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        classes=CLASS_NAMES, class_mode="categorical", shuffle=False
    )

    model = tf.keras.models.load_model(MODEL_PATH)
    probabilities = model.predict(generator, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = generator.classes

    print("\nBINARY CLASSIFICATION RESULTS")
    print("-----------------------------")
    print(f"Accuracy: {accuracy_score(y_true, y_pred) * 100:.2f}%")
    print(f"QWK: {cohen_kappa_score(y_true, y_pred, weights='quadratic'):.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

if __name__ == "__main__":
    main()
