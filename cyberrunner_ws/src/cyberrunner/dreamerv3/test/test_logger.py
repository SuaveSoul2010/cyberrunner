import sys
import types

from dreamerv3.embodied.core import logger


def test_tensorboard_output_skips_when_tensorflow_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    output = logger.TensorBoardOutput("/tmp/dreamerv3-test")

    try:
        output([(0, "test/metric", __import__("numpy").array(1.0))])
    except Exception as exc:  # pragma: no cover - the regression check
        raise AssertionError(f"TensorBoardOutput should not raise: {exc}") from exc
