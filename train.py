"""Train the cat/dog model and save it as model.keras for the website.

1. Download https://www.kaggle.com/datasets/salader/dogsvscats
2. Unzip it into data/, so that data/train/cats and data/test/cats exist
3. uv run train.py

The network comes from https://github.com/prathambisht2/Cat-VS-Dog-Classifier
"""

import argparse
from pathlib import Path

import keras
from keras import layers

from classifier import IMAGE_SIZE, MODEL_PATH

CLASSES = ["cats", "dogs"]  # cat = 0, dog = 1
VALIDATION_SHARE = 0.1
SEED = 42


def build_model():
    """Takes RGB photos with pixels from 0 to 255. Returns the chance of a dog, 0 to 1."""
    return keras.Sequential([
        keras.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Rescaling(1 / 255),
        # A mirrored cat is still a cat. This only happens during training.
        layers.RandomFlip("horizontal"),

        layers.Conv2D(32, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.1),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.1),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.1),
        layers.Dense(1, activation="sigmoid"),
    ])


def load_photos(folder, batch_size, **options):
    for name in CLASSES:
        if not (folder / name).is_dir():
            raise SystemExit(f"{folder / name} does not exist. See the steps at the top of train.py.")
    return keras.utils.image_dataset_from_directory(
        folder,
        class_names=CLASSES,
        label_mode="binary",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        **options,
    )


def main():
    parser = argparse.ArgumentParser(description="Train the cat/dog model.")
    parser.add_argument("--data", type=Path, default=Path("data"), help="folder holding train/ and test/")
    parser.add_argument("--out", type=Path, default=MODEL_PATH, help="where to save the model (overwritten)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    keras.utils.set_random_seed(SEED)

    # Validation photos pick the best epoch. Test photos are only used once, at the
    # end, so the final accuracy is measured on photos that influenced nothing.
    training, validation = load_photos(
        args.data / "train", args.batch_size, validation_split=VALIDATION_SHARE, subset="both", seed=SEED
    )
    test = load_photos(args.data / "test", args.batch_size, shuffle=False)

    model = build_model()
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    save_best = keras.callbacks.ModelCheckpoint(args.out, monitor="val_accuracy", save_best_only=True, verbose=1)
    model.fit(training, validation_data=validation, epochs=args.epochs, callbacks=[save_best], verbose=2)

    # Save the best epoch again without the optimizer's data. Only training needs
    # that, and it makes the file three times bigger, which is too big for GitHub.
    best = keras.models.load_model(args.out, compile=False)
    best.save(args.out)

    best.compile(loss="binary_crossentropy", metrics=["accuracy"])
    _, accuracy = best.evaluate(test, verbose=0)
    print(f"Saved {args.out}. Test accuracy: {accuracy:.1%}")


if __name__ == "__main__":
    main()
