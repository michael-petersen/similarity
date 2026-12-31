import numpy as np

from similarity.ks import KS


def test_ks_computes_two_sided_and_one_sided_distances():
    result = KS(np.array([0.2, 0.5, 0.9]), np.array([0.1, 0.6, 0.8]))

    assert np.isclose(result.ks, 0.4)
    assert np.isclose(result.ksDp, 0.4)
    assert np.isclose(result.ksDm, 0.1)
    assert 0.0 < result.p1_bar < 1.0
    assert 0.0 < result.alpha <= 2.0


def test_ks_zero_distance_when_cdfs_match():
    cdf = np.ones(3)

    result = KS(cdf, cdf.copy())

    assert result.ks == 0.0
    assert result.ksDp == 0.0
    assert result.ksDm == 0.0
    assert result.alpha == 2.0


def test_ks_mismatched_lengths_prints_and_returns_uninitialized_result(capsys):
    result = KS(np.array([0.2, 0.5]), np.array([0.1]))

    assert "mismatched sizes" in capsys.readouterr().out
    assert not hasattr(result, "ks")


def test_ks_empty_samples_return_nan_statistics(capsys):
    result = KS(np.array([]), np.array([]))

    assert "invalid samples" in capsys.readouterr().out
    assert np.isnan(result.ks)
    assert np.isnan(result.p1_bar)
    assert np.isnan(result.ksDp)
    assert np.isnan(result.ksDm)
    assert np.isnan(result.alpha)
    assert np.isnan(result.kz)


def test_smirnov_variables_and_h_lam_are_computed():
    result = KS(np.array([0.2, 0.5, 0.9]), np.array([0.1, 0.6, 0.8]))

    result._smirnovs_variables()
    h_lam = result._h_lam(0.5, imax=20)

    assert np.isfinite(result.kz)
    assert np.isfinite(h_lam)
