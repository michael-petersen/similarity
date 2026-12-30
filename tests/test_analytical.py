import numpy as np
import pytest

from similarity import analytical


@pytest.mark.parametrize(
    "distribution",
    [analytical.Cauchy, analytical.Gaussian, analytical.Gumbel, analytical.Logistic],
)
def test_continuous_distribution_has_valid_pdf_and_cdf(distribution):
    x = np.linspace(-8.0, 8.0, 401)

    result = distribution(x)

    assert result.pdf.shape == x.shape
    assert result.cdf.shape == x.shape
    assert np.all(np.isfinite(result.pdf))
    assert np.all(result.pdf >= 0.0)
    assert np.all(np.diff(result.cdf) >= 0.0)
    assert result.cdf[0] < result.cdf[-1]


def test_normal_distribution_accepts_location_and_scale():
    x = np.array([-1.0, 0.0, 1.0])

    result = analytical.Normal(x, mu=1.0, sigma=2.0)

    assert result.mu == 1.0
    assert result.sigma == 2.0
    assert result.pdf[2] > result.pdf[0]
    assert np.all(np.diff(result.cdf) > 0.0)
