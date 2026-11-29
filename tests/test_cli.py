"""CLI tests. A stub model replaces TensorFlow, so these run anywhere."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from stegoabody import __version__, cli
from stegoabody import model as model_mod


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(argv)
        except SystemExit as exc:  # argparse exits for --help/--version/usage errors
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.png = self.dir / "img.png"
        Image.new("RGB", (512, 512), (10, 20, 30)).save(self.png)

    def tearDown(self):
        self._tmp.cleanup()

    def _analyze_with_score(self, score, path=None, extra=()):
        with mock.patch.object(model_mod, "load_model", return_value=object()), mock.patch.object(
            model_mod, "predict", return_value=score
        ):
            return run(["analyze", str(path or self.png), "--no-color", *extra])

    def test_version(self):
        code, out, _ = run(["--version"])
        self.assertEqual((code, out.strip()), (0, f"stegoabody {__version__}"))

    def test_help(self):
        code, out, _ = run(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("analyze", out)
        code, out, _ = run(["analyze", "--help"])
        self.assertEqual(code, 0)
        self.assertIn("PNG, JPEG, BMP", out)

    def test_usage_errors(self):
        self.assertEqual(run([])[0], 2)
        self.assertEqual(run(["analyze"])[0], 2)

    def test_stego_prediction(self):
        code, out, _ = self._analyze_with_score(0.93)
        self.assertEqual(code, 0)
        self.assertIn("STEGO", out)
        self.assertIn("93.00%", out)

    def test_clean_prediction(self):
        code, out, _ = self._analyze_with_score(0.10)
        self.assertEqual(code, 0)
        self.assertIn("CLEAN", out)
        self.assertIn("90.00%", out)

    def test_threshold_boundary_matches_original_gui(self):
        # Original GUI: `if prediction > 0.5` => stego, so exactly 0.5 is Clean.
        self.assertEqual(model_mod.interpret(0.5).label, "Clean")
        self.assertEqual(model_mod.interpret(0.5000001).label, "Stego")
        self.assertAlmostEqual(model_mod.interpret(0.5).confidence, 50.0)

    def test_wrong_size_warns_but_still_runs(self):
        small = self.dir / "small.png"
        Image.new("RGB", (64, 64)).save(small)
        code, out, err = self._analyze_with_score(0.9, small)
        self.assertEqual(code, 0)
        self.assertIn("will be resized", err)

    def test_invalid_images_exit_1_without_loading_model(self):
        (self.dir / "bad.png").write_text("nope")
        Image.new("RGB", (8, 8)).save(self.dir / "x.gif", format="GIF")
        with mock.patch.object(model_mod, "load_model") as loader:
            for name in ("bad.png", "x.gif", "missing.png"):
                with self.subTest(name):
                    code, out, err = run(["analyze", str(self.dir / name)])
                    self.assertEqual(code, 1)
                    self.assertEqual(out, "")
                    self.assertIn("error:", err)
            loader.assert_not_called()

    def test_model_failure_is_reported_cleanly(self):
        with mock.patch.object(model_mod, "load_model", side_effect=model_mod.ModelError("boom")):
            code, out, err = run(["analyze", str(self.png)])
        self.assertEqual(code, 1)
        self.assertIn("boom", err)

    def test_missing_model_file(self):
        code, _, err = run(["analyze", str(self.png), "--model", str(self.dir / "nope.h5")])
        self.assertEqual(code, 1)
        self.assertIn("Model file not found", err)


if __name__ == "__main__":
    unittest.main()
