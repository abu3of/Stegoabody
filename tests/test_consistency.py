"""Compare the new code against the ORIGINAL pipeline from stego_gui.py.

Requires TensorFlow (skipped otherwise). Run it on your own machine:

    python -m unittest tests.test_consistency -v

Optionally point STEGOABODY_SAMPLE_DIR at a folder of real clean/stego
images (png/jpg/bmp) to include them in the comparison.
"""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import tensorflow as tf
except ImportError:  # pragma: no cover
    tf = None

from stegoabody import model as model_mod
from stegoabody.preprocessing import load_image, to_model_input


def original_preprocess(path):
    """Verbatim from stego_gui.scan_image()."""
    img = tf.keras.preprocessing.image.load_img(path, target_size=(512, 512))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = img_array / 255.0
    return np.expand_dims(img_array, axis=0)


def original_decision(prediction):
    """Verbatim decision logic from stego_gui.scan_image()."""
    if prediction > 0.5:
        return "Stego", prediction * 100
    return "Clean", (1 - prediction) * 100


@unittest.skipIf(tf is None, "TensorFlow not installed")
class ConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        d = Path(cls._tmp.name)
        rng = np.random.default_rng(42)
        noise = lambda w, h: Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
        cls.paths = []
        for name, size, mode, fmt in [
            ("rgb512.png", (512, 512), "RGB", "PNG"),
            ("rgb512.jpg", (512, 512), "RGB", "JPEG"),
            ("rgb512.bmp", (512, 512), "RGB", "BMP"),
            ("odd_size.png", (300, 200), "RGB", "PNG"),
            ("big.png", (800, 900), "RGB", "PNG"),
            ("gray.png", (512, 512), "L", "PNG"),
            ("rgba.png", (512, 512), "RGBA", "PNG"),
            ("palette.png", (512, 512), "P", "PNG"),
        ]:
            p = d / name
            noise(*size).convert(mode).save(p, format=fmt)
            cls.paths.append(p)
        sample_dir = os.environ.get("STEGOABODY_SAMPLE_DIR")
        if sample_dir:
            for ext in ("png", "jpg", "jpeg", "bmp"):
                cls.paths += sorted(Path(sample_dir).glob(f"*.{ext}"))
        cls.model = model_mod.load_model()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_preprocessing_is_bit_identical(self):
        for p in self.paths:
            with self.subTest(p.name):
                new = to_model_input(load_image(p)[0])
                old = original_preprocess(str(p))
                self.assertEqual(new.dtype, old.dtype)
                self.assertTrue(np.array_equal(new, old))

    def test_predictions_and_labels_match_original(self):
        for p in self.paths:
            with self.subTest(p.name):
                old_score = float(self.model.predict(original_preprocess(str(p)), verbose=0)[0][0])
                new_score = model_mod.predict(self.model, to_model_input(load_image(p)[0]))
                self.assertEqual(old_score, new_score)
                label, conf = original_decision(old_score)
                result = model_mod.interpret(new_score)
                self.assertEqual(result.label, label)
                self.assertAlmostEqual(result.confidence, conf, places=9)

    def test_model_input_shape(self):
        self.assertEqual(tuple(self.model.input_shape), (None, 512, 512, 3))


if __name__ == "__main__":
    unittest.main()
