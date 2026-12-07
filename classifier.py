"""Loads the trained cat/dog model and runs it on an image."""

from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image

IMAGE_SIZE = (256, 256)
MODEL_PATH = Path(__file__).parent / "model.keras"


def load_model(path=MODEL_PATH):
    """Return the trained model, or None if it has not been trained yet."""
    if not Path(path).exists():
        return None
    # safe_mode refuses model files that contain arbitrary Python code.
    model = keras.models.load_model(path, compile=False, safe_mode=True)
    # The first prediction is slow, so do it now instead of on a visitor's photo.
    classify(model, Image.new("RGB", IMAGE_SIZE))
    return model


def classify(model, image: Image.Image) -> tuple[str, float]:
    """Return ("cat" or "dog", confidence from 0.5 to 1) for an RGB image."""
    # This is the same resize that train.py's data loader uses.
    pixels = tf.image.resize(np.array(image), IMAGE_SIZE)
    dog = float(model.predict(pixels[tf.newaxis], verbose=0)[0][0])
    return ("dog", dog) if dog >= 0.5 else ("cat", 1 - dog)
