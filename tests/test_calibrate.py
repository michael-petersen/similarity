import numpy as np

from similarity import calibrate, empirical
from similarity.calibrate import DoubleTest, SingleTest


def test_single_test_estimates_subsampling_uncertainty_and_returns_details():
    values = np.linspace(-5.0, 5.0, 256)
    np.random.seed(2026)

    result = SingleTest(values, retall=True)

    assert np.isfinite(result.uncertainty_subsample)
    assert result.uncertainty_subsample >= 0.0
    assert result.percentiles.shape == (10,)
    assert result.ks_values.shape == (10,)
    assert np.all(np.isfinite(result.ks_values))


def test_single_test_without_details_only_returns_uncertainty():
    values = np.linspace(-5.0, 5.0, 256)
    np.random.seed(2026)

    result = SingleTest(values)

    assert np.isfinite(result.uncertainty_subsample)
    assert not hasattr(result, "percentiles")
    assert not hasattr(result, "ks_values")


def test_double_test_estimates_spacing_and_shift_uncertainties(capsys):
    sample1 = np.linspace(-5.0, 5.0, 256)
    sample2 = sample1 + 0.25

    result = DoubleTest(sample1, sample2, verbose=2)

    assert np.isfinite(result.base_ks)
    assert np.isfinite(result.uncertainty_spacing)
    assert result.uncertainty_spacing >= 0.0
    assert np.isfinite(result.uncertainty_shifting)
    assert result.uncertainty_shifting >= 0.0
    assert np.isfinite(result.optimal_shift)
    assert "max uncertainty at spacing=" in capsys.readouterr().out


def test_double_test_skips_nan_shift_results(monkeypatch):
    sample1 = np.linspace(-5.0, 5.0, 128)
    sample2 = sample1 + 0.25
    result = object.__new__(DoubleTest)
    result.y1 = sample1
    result.y2 = sample2
    result.D1 = empirical.Distribution(sample1)

    calls = 0

    class KSWithOneNaN:
        def __init__(self, _sample1, _sample2):
            nonlocal calls
            self.ks = np.nan if calls == 0 else 0.25
            calls += 1

    monkeypatch.setattr(calibrate.ks, "KS", KSWithOneNaN)
    result._test_shift()

    assert calls == 30
    assert result.uncertainty_shifting == 0.25
    assert np.isfinite(result.optimal_shift)
