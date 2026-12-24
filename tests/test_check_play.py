"""Reject accidental training dependencies on every release target."""

import pytest

from scripts.check_play import check_runtime


@pytest.mark.parametrize("name", [
    "torch", "libtorch_cpu.dylib", "libtorch_python.so", "torch_cpu.dll", "c10.dll",
    "model.safetensors", "latest.pt",
])
def test_check_runtime(tmp_path, name):
    package = tmp_path / "_internal"
    package.mkdir()
    (package / "model.onnx").touch()
    (package / "onnxruntime").mkdir()
    check_runtime(tmp_path)
    (package / name).touch()
    with pytest.raises(RuntimeError, match="Training dependency"):
        check_runtime(tmp_path)
