import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import (
    TRAIN_DIR, VALIDATION_DIR, MODEL_DIR, MODEL_PATH,
    IMAGE_SIZE, BATCH_SIZE, EPOCHS, FINE_TUNE_EPOCHS,
    SEED, CLASS_NAMES
)

def check_folders():
    for folder in [TRAIN_DIR, VALIDATION_DIR]:
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}")
        for class_name in CLASS_NAMES:
            class_dir = folder / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Class folder not found: {class_dir}")
            count = sum(1 for p in class_dir.iterdir() if p.is_file())
            if count == 0:
                raise ValueError(f"No images found in {class_dir}")

def make_generators():
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
        rotation_range=15,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.12,
        horizontal_flip=True
    )
    valid_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.efficientnet.preprocess_input
    )
    train_gen = train_datagen.flow_from_directory(
        str(TRAIN_DIR), target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        classes=CLASS_NAMES, class_mode="categorical", shuffle=True, seed=SEED
    )
    valid_gen = valid_datagen.flow_from_directory(
        str(VALIDATION_DIR), target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        classes=CLASS_NAMES, class_mode="categorical", shuffle=False
    )
    return train_gen, valid_gen

def build_model():
    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_tensor=inputs
    )
    base.trainable = False
    x = layers.GlobalAveragePooling2D(name="global_average_pooling2d")(base.output)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(2, activation="softmax", name="predictions")(x)
    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base

def main():
    check_folders()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_gen, valid_gen = make_generators()

    if MODEL_PATH.exists():
        print(f"Model already exists: {MODEL_PATH}")
        print("Delete this file if you want to train from scratch.")
        return

    model, base = build_model()
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH), monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )
    ]

    print("\nStage 1: training classification head")
    model.fit(
        train_gen, validation_data=valid_gen, epochs=EPOCHS,
        callbacks=callbacks
    )

    print("\nStage 2: fine-tuning final EfficientNet layers")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.fit(
        train_gen, validation_data=valid_gen, epochs=FINE_TUNE_EPOCHS,
        callbacks=callbacks
    )

    # Load the best checkpoint saved during either training stage.
    best_model = tf.keras.models.load_model(MODEL_PATH)
    best_model.save(MODEL_PATH)
    print(f"\nTraining complete. Best model saved to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
