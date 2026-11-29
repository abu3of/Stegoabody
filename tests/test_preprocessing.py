import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from stegoabody.preprocessing import (
    INPUT_SIZE,
    ImageError,
    load_image,
    to_model_input,
)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _save(self, name, size=(512, 512), mode="RGB", fmt=None):
        path = self.dir / name
        arr = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
        Image.fromarray(arr).convert(mode).save(path, format=fmt)
        return path

    def test_shape_dtype_range(self):
        img, info = load_image(self._save("a.png"))
        x = to_model_input(img)
        self.assertEqual(x.shape, (1, 512, 512, 3))
        self.assertEqual(x.dtype, np.float32)
        self.assertGreaterEqual(x.min(), 0.0)
        self.assertLessEqual(x.max(), 1.0)
        self.assertEqual((info.format, info.size), ("PNG", INPUT_SIZE))

    def test_pixel_values_are_divided_by_255(self):
        path = self.dir / "px.png"
        Image.new("RGB", (512, 512), (255, 0, 51)).save(path)
        x = to_model_input(load_image(path)[0])
        np.testing.assert_allclose(x[0, 0, 0], np.float32([1.0, 0.0, 51 / 255]), rtol=0, atol=1e-7)

    def test_other_sizes_and_modes_are_normalised(self):
        for name, size, mode in [
            ("small.png", (100, 60), "RGB"),
            ("gray.png", (512, 512), "L"),
            ("rgba.png", (512, 512), "RGBA"),
            ("pal.png", (512, 512), "P"),
        ]:
            with self.subTest(name):
                x = to_model_input(load_image(self._save(name, size, mode))[0])
                self.assertEqual(x.shape, (1, 512, 512, 3))

    def test_supported_formats(self):
        for name, fmt in [("a.jpg", "JPEG"), ("a.bmp", "BMP"), ("a.png", "PNG")]:
            with self.subTest(fmt):
                self.assertEqual(load_image(self._save(name, fmt=fmt))[1].format, fmt)

    def test_format_detected_by_content_not_extension(self):
        path = self._save("really_png.jpg", fmt="PNG")
        self.assertEqual(load_image(path)[1].format, "PNG")

    def test_unsupported_format(self):
        with self.assertRaisesRegex(ImageError, "Unsupported image format 'GIF'"):
            load_image(self._save("a.gif", fmt="GIF"))

    def test_invalid_inputs(self):
        (self.dir / "text.png").write_text("definitely not an image")
        (self.dir / "empty.png").write_bytes(b"")
        good = self._save("trunc.png").read_bytes()
        (self.dir / "trunc.png").write_bytes(good[: len(good) // 2])
        cases = {
            "missing.png": "File not found",
            "text.png": "Not a valid or readable image",
            "empty.png": "File is empty",
            "trunc.png": "Not a valid or readable image",
        }
        for name, msg in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ImageError, msg):
                load_image(self.dir / name)
        with self.assertRaisesRegex(ImageError, "directory"):
            load_image(self.dir)

    def test_original_file_is_not_modified(self):
        path = self._save("keep.png")
        before = path.read_bytes()
        to_model_input(load_image(path)[0])
        self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
