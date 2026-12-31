import numpy as np
import pytest

from similarity.censored import calculate_twosample


@pytest.fixture
def censored_samples():
    sample1 = np.array([30, 24, 11, 19, 27, 11, 24, 28])
    observed1 = np.array([1, 0, 1, 0, 1, 1, 1, 0])
    sample2 = np.array([3, 23, 17, 8, 10, 5])
    observed2 = np.array([1, 1, 0, 0, 1, 0])
    return sample1, observed1, sample2, observed2


@pytest.mark.parametrize("censoring", ["left", "right"])
@pytest.mark.parametrize("method", ["peto", "gehan", "logrank"])
def test_censored_tests_return_probability(censored_samples, censoring, method):
    sample1, observed1, sample2, observed2 = censored_samples

    probability = calculate_twosample(
        sample1,
        sample2,
        observed1,
        observed2,
        censoring=censoring,
        test=method,
    )

    assert np.isfinite(probability)
    assert 0.0 <= probability <= 1.0


def test_verbose_mode_reports_each_statistic(censored_samples, capsys):
    sample1, observed1, sample2, observed2 = censored_samples

    calculate_twosample(
        sample1,
        sample2,
        observed1,
        observed2,
        censoring="right",
        test="peto",
        verbose=1,
    )

    output = capsys.readouterr().out
    assert "Assuming right-censoring" in output
    assert "Logrank:" in output
    assert "Peto-Prentice:" in output
    assert "Gehan:" in output
