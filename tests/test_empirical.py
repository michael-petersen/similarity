import numpy as np

from similarity.empirical import Distribution
from similarity.similarity import compare


def test_empirical_distribution_cdf_is_monotonic_and_normalized():
    values = np.linspace(-2.0, 2.0, 100)

    distribution = Distribution(values)

    assert distribution.cdf[0] > 0.0
    assert distribution.cdf[-1] == 1.0
    assert np.all(np.diff(distribution.cdf) >= 0.0)


def test_compare_identical_samples_has_small_distance():
    values = np.linspace(-3.0, 3.0, 128)

    result = compare(values, values.copy())

    tolerance = 1.0 / values.size + 1e-12
    assert 0.0 <= result.ks <= tolerance
    assert 0.0 <= result.ksDp <= tolerance
    assert 0.0 <= result.ksDm <= tolerance
    assert result.p1_bar > 0.0
    assert 0.0 < result.alpha <= 2.0
