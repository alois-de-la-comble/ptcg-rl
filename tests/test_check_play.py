"""Verify the extracted macOS layout without building PyTorch in the test suite."""

import sys

import pytest

from scripts.check_play import check_macos_libraries


@pytest.fixture
def frameworks(tmp_path):
    libraries = tmp_path / "torch" / "lib"
    libraries.mkdir(parents=True)
    (libraries / "libtorch_cpu.dylib").write_bytes(b"cpu")
    (libraries / "libtorch_global_deps.dylib").write_bytes(b"no root alias")
    return tmp_path


@pytest.mark.skipif(sys.platform == "win32", reason="Windows may require privileges to create symlinks")
def test_macos_accepts_relative_link_and_rejects_broken_link(frameworks):
    cpu = frameworks / "libtorch_cpu.dylib"
    cpu.symlink_to("torch/lib/libtorch_cpu.dylib")
    check_macos_libraries(frameworks)
    cpu.resolve().unlink()
    with pytest.raises(RuntimeError, match="Missing or broken libtorch_cpu"):
        check_macos_libraries(frameworks)


def test_macos_rejects_separate_files_even_with_identical_contents(frameworks):
    (frameworks / "libtorch_cpu.dylib").write_bytes(b"cpu")
    with pytest.raises(RuntimeError, match="Duplicate libtorch_cpu"):
        check_macos_libraries(frameworks)


def test_macos_checks_other_torch_libraries_too(frameworks):
    (frameworks / "libtorch_cpu.dylib").hardlink_to(frameworks / "torch/lib/libtorch_cpu.dylib")
    (frameworks / "libtorch_python.dylib").write_bytes(b"first")
    (frameworks / "torch/lib/libtorch_python.dylib").write_bytes(b"second")
    with pytest.raises(RuntimeError, match="Duplicate libtorch_python"):
        check_macos_libraries(frameworks)
