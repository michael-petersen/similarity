import numpy as np
import pytest

from similarity.empirical import Distribution, match_distributions
from similarity.similarity import compare


def test_empirical_distribution_cdf_is_monotonic_and_normalized():
    values = np.linspace(-2.0, 2.0, 100)

    distribution = Distribution(values)

    assert distribution.cdf[0] > 0.0
    assert distribution.cdf[-1] == 1.0
    assert np.all(np.diff(distribution.cdf) >= 0.0)


def test_distribution_accepts_custom_weights():
    values = np.linspace(1.0, 5.0, 40)
    weights = np.linspace(0.5, 2.0, values.size)

    distribution = Distribution(values, weights=weights)

    assert np.array_equal(distribution.weights, weights)
    assert np.all(np.isfinite(distribution.pdf))
    assert np.all(np.isfinite(distribution.cdf))
    assert distribution.cdf[-1] == 1.0


def test_distribution_accepts_integer_bin_count():
    values = np.linspace(-2.0, 2.0, 40)

    distribution = Distribution(values, xbins=8)

    assert distribution.xbins.size == 8
    assert np.all(np.isfinite(distribution.pdf))


def test_distribution_accepts_explicit_bin_grid():
    values = np.linspace(0.0, 4.0, 41)
    bins = np.linspace(0.0, 4.0, 9)

    distribution = Distribution(values, xbins=bins)

    assert np.array_equal(distribution.xbins, bins)
    assert np.all(np.isfinite(distribution.pdf))
    assert np.all(np.diff(distribution.cdf) >= 0.0)


def test_unweighted_cdf_sorts_values_and_cumulates_associated_weights():
    values = np.array([3.0, 1.0, 4.0, 2.0])
    weights = np.array([30.0, 10.0, 40.0, 20.0])
    distribution = Distribution(values, weights=weights)

    distribution._un_weighted_cdf()

    assert np.array_equal(distribution.vsort, np.array([1.0, 2.0, 3.0, 4.0]))
    assert np.allclose(distribution.wsort, np.array([0.1, 0.3, 0.6, 1.0]))


def test_match_distributions_raises_when_samples_do_not_overlap():
    sample1 = Distribution(np.linspace(0.0, 1.0, 40))
    sample2 = Distribution(np.linspace(2.0, 3.0, 40))

    with pytest.raises(ValueError, match="no overlapping range"):
        match_distributions(sample1, sample2)


def test_compare_identical_samples_has_small_distance():
    values = np.linspace(-3.0, 3.0, 128)

    result = compare(values, values.copy())

    tolerance = 1.0 / values.size + 1e-12
    assert 0.0 <= result.ks <= tolerance
    assert 0.0 <= result.ksDp <= tolerance
    assert 0.0 <= result.ksDm <= tolerance
    assert result.p1_bar > 0.0
    assert 0.0 < result.alpha <= 2.0
