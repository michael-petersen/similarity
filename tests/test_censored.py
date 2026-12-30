import numpy as np

from similarity.censored import calculate_twosample


def test_right_censored_two_sample_test_returns_probability():
    sample1 = np.array([30, 24, 11, 19, 27, 11, 24, 28])
    observed1 = np.array([1, 0, 1, 0, 1, 1, 1, 0])
    sample2 = np.array([3, 23, 17, 8, 10, 5])
    observed2 = np.array([1, 1, 0, 0, 1, 0])

    probability = calculate_twosample(
        sample1, sample2, observed1, observed2, censoring="right"
    )

    assert np.isfinite(probability)
    assert 0.0 <= probability <= 1.0
