"""The operations that stay on the processor when all convolutions run in the logic (ps/glue.cpp), against NumPy."""
import ctypes
import subprocess

import numpy as np
import pytest
from vectors import ROOT


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    path = tmp_path_factory.mktemp("glue") / "glue.so"
    subprocess.run(["g++", "-O3", "-Wall", "-Wextra", "-Werror", "-std=c++17", "-shared", "-fPIC", str(ROOT / "ps" / "glue.cpp"), "-o", str(path)], check=True)
    return ctypes.CDLL(str(path))


def at(a, offset=0):
    return ctypes.c_void_p(a.ctypes.data + offset)


rng = np.random.default_rng(3)
noise = lambda *shape: rng.integers(0, 256, shape, np.uint8)


def test_pixels(lib):
    rgb = noise(77, 3)
    out = noise(77 * 8)
    lib.y8_pixels(at(rgb), at(out), 77)
    assert np.array_equal(out.reshape(77, 8), np.pad(rgb, ((0, 0), (0, 5))))


@pytest.mark.parametrize("channels, zero", [(16, 9), (32, 0), (128, 255), (20, 17)])
def test_addition_is_a_layer(channels, zero):
    """The residual connections run in the logic, as 1 x 1 convolutions over both summands."""
    from y8head import core
    from y8head.network_program import addition

    x = noise(30, 20, 2 * channels)
    want = np.clip(x[:, :, :channels].astype(int) + x[:, :, channels:] - zero, 0, 255)
    assert np.array_equal(core.conv(x, addition(channels, zero)), want)


@pytest.mark.parametrize("n", [1, 3, 10, 20])
def test_maximum(lib, n):
    m = noise(n, n, 64)
    want, padded = m.copy(), np.pad(m[:, :, :16], ((2, 2), (2, 2), (0, 0)))
    want[:, :, 16:32] = np.max([padded[r:r + n, c:c + n] for r in range(5) for c in range(5)], 0)
    lib.y8_pool5(at(m), at(m, 16), 64, 16, n)
    assert np.array_equal(m, want)


def test_upsampling_and_copies(lib):
    x, y = noise(10, 10, 48), noise(20, 20, 64)
    want = y.copy()
    want[:, :, 8:40] = x[:, :, 16:48].repeat(2, 0).repeat(2, 1)
    lib.y8_upsample(at(x, 16), 48, at(y, 8), 64, 32, 10)
    assert np.array_equal(y, want)
    z, want = noise(100, 32), x.reshape(100, 48)[:, 8:40]
    lib.y8_copy(at(x, 8), 48, at(z), 32, 32, 100)
    assert np.array_equal(z, want)
