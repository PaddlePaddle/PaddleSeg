"""Regression tests for EISeg CWE-95: infer_cfg.yml Preprocess type -> eval().

Loads detection_model.py directly with lightweight stubs so no PaddlePaddle,
OpenCV or Qt install is required. Pure CPU / stdlib.
"""
import importlib.util
import os
import sys
import types
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODULE_PATH = os.path.join(ROOT, "EISeg", "eiseg", "plugin", "det",
                           "detection_model.py")


def _stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


# Stub heavy optional dependencies that detection_model.py imports at top level.
_stub("cv2", INTER_LINEAR=1, INTER_CUBIC=2)
_stub("PIL")
_stub("PIL.Image", fromarray=lambda *a, **k: None, open=lambda *a, **k: None)
sys.modules["PIL"].Image = sys.modules["PIL.Image"]
_stub("PIL.ImageDraw", Draw=lambda *a, **k: None)
sys.modules["PIL"].ImageDraw = sys.modules["PIL.ImageDraw"]
paddle = _stub("paddle")
_stub("paddle.inference", Config=object, create_predictor=lambda *a, **k: None)
paddle.inference = sys.modules["paddle.inference"]

spec = importlib.util.spec_from_file_location("detection_model_under_test", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


class TestEisegPreprocessSafety(unittest.TestCase):

    def test_allowlist_has_expected_transforms(self):
        expected = {
            'Resize', 'NormalizeImage', 'Permute', 'PadStride',
            'LetterBoxResize', 'Pad',
        }
        self.assertEqual(set(mod.PREPROCESS_OPS), expected)
        for name in expected:
            self.assertTrue(callable(mod.PREPROCESS_OPS[name]))

    def test_source_has_no_eval_on_op_type(self):
        with open(MODULE_PATH, encoding='utf-8') as f:
            src = f.read()
        self.assertNotIn("eval(op_type)", src)

    def test_malicious_type_rejected_without_execution(self):
        marker = os.path.join("/tmp", "eiseg_eval_rce_regression.txt")
        if os.path.exists(marker):
            os.remove(marker)
        payload = "__import__('os').system('touch %s') or Permute" % marker

        class FakeConfig(object):
            preprocess_infos = [{'type': payload}]

        class FakeDetector(object):
            pred_config = FakeConfig()
            preprocess = mod.Detector.preprocess

        with self.assertRaises(ValueError):
            FakeDetector().preprocess([])

        self.assertFalse(os.path.exists(marker),
                         "malicious type was evaluated")


if __name__ == "__main__":
    unittest.main()
