import numpy as np

from preprocess.synth_v2 import MAX_ABS, synth_v2

N = 256
SAMPLE = [synth_v2(N, np.random.default_rng(i)) for i in range(100)]


def test_shape_and_dtype():
    assert all(y.shape == (N,) and y.dtype == np.float32 for y in SAMPLE)


def test_finite_apart_from_nan_blocks():
    for y in SAMPLE:
        assert not np.isinf(y).any()
        assert np.isfinite(y).sum() >= 0.7 * N  # at most two gaps of 10 %


def test_bounded():
    assert all(np.nanmax(np.abs(y)) <= MAX_ABS for y in SAMPLE)


def test_low_lag1_autocorrelation_is_rare():
    def ac(y):
        ok = np.isfinite(y[:-1]) & np.isfinite(y[1:])
        a, b = y[:-1][ok], y[1:][ok]
        return np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0

    assert np.mean([ac(y) < 0.2 for y in SAMPLE]) < 0.10
