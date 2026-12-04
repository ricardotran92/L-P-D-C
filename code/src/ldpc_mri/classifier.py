"""Fixed EfficientNet-B4 brain-MRI classifier (Keras-2 HDF5 checkpoint).

Input handling reproduces ``image_dataset_from_directory`` used at training
time: ``tf.io.decode_image(channels=3)`` followed by bilinear resizing to
380x380, float32 in [0, 255] (EfficientNet rescales internally).

A received payload that the JPEG decoder rejects is *undecodable*; it gets
the prediction ``UNDECODABLE`` (= -1), i.e. it always counts as an error.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .config import ClassifierConfig

UNDECODABLE = -1


class MRIClassifier:
    def __init__(self, checkpoint: Path, cfg: ClassifierConfig):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        if cfg.device == "cpu":
            try:
                tf.config.set_visible_devices([], "GPU")
            except RuntimeError:        # TF already initialised in this process
                pass
        import tf_keras

        self._tf = tf
        self.cfg = cfg
        self.model = tf_keras.models.load_model(str(checkpoint), compile=False)

    def _decode(self, payload: bytes) -> np.ndarray | None:
        tf = self._tf
        try:
            img = tf.io.decode_image(payload, channels=3, expand_animations=False)
        except tf.errors.OpError:
            return None
        size = (self.cfg.image_size, self.cfg.image_size)
        return tf.image.resize(img, size, method="bilinear").numpy()

    def predict(self, payloads: list[bytes]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (predicted label, class probabilities, decodable flag) per payload."""
        n = len(payloads)
        num_classes = self.model.output_shape[-1]
        probs = np.full((n, num_classes), np.nan, dtype=np.float32)
        decodable = np.zeros(n, dtype=bool)

        batch, idx = [], []

        def flush():
            if batch:
                probs[idx] = self.model.predict_on_batch(np.stack(batch))
                batch.clear()
                idx.clear()

        for i, payload in enumerate(payloads):
            img = self._decode(payload)
            if img is None:
                continue
            decodable[i] = True
            batch.append(img)
            idx.append(i)
            if len(batch) == self.cfg.batch_size:
                flush()
        flush()

        pred = np.full(n, UNDECODABLE, dtype=np.int64)
        pred[decodable] = probs[decodable].argmax(axis=1)
        return pred, probs, decodable
