import numpy as np
import pytest

from similarity import analytical


def _negative_and_positive_grid():
    return np.linspace(-8.0, 8.0, 401)


def _positive_grid():
    return np.linspace(0.01, 8.0, 400)


def _multi_gaussian():
    model = analytical.MultiGaussian(_positive_grid())
    model.trivariate_gaussian_pdf(1.5, cen1=0.2, cen2=0.5, cen3=0.8)
    return model


def _poisson():
    return analytical.Poisson(np.arange(11), mu=3.5)


MODEL_FACTORIES = {
    "Cauchy": lambda: analytical.Cauchy(_negative_and_positive_grid()),
    "Chi2": lambda: analytical.Chi2(_positive_grid(), k=3.0),
    "Gaussian": lambda: analytical.Gaussian(_negative_and_positive_grid()),
    "Gumbel": lambda: analytical.Gumbel(_negative_and_positive_grid()),
    "Logistic": lambda: analytical.Logistic(_negative_and_positive_grid()),
    "Lognormal": lambda: analytical.Lognormal(_positive_grid()),
    "Lorentzian": lambda: analytical.Lorentzian(_negative_and_positive_grid()),
    "Maxwellian": lambda: analytical.Maxwellian(_positive_grid()),
    "MultiGaussian": _multi_gaussian,
    "Normal": lambda: analytical.Normal(_negative_and_positive_grid()),
    "Poisson": _poisson,
}


@pytest.mark.parametrize("model_name", MODEL_FACTORIES)
def test_every_analytical_model_has_valid_pdf_and_cdf(model_name):
    model = MODEL_FACTORIES[model_name]()

    assert model.pdf.shape == model.xvals.shape, model_name
    assert model.cdf.shape == model.xvals.shape, model_name
    assert np.all(np.isfinite(model.pdf)), model_name
    assert np.all(model.pdf >= 0.0), model_name
    assert np.all(np.isfinite(model.cdf)), model_name
    assert np.all(np.diff(model.cdf) >= 0.0), model_name


def test_every_analytical_model_is_in_the_test_matrix():
    implemented_models = {
        name
        for name, value in vars(analytical).items()
        if isinstance(value, type) and value.__module__ == analytical.__name__
    }

    assert set(MODEL_FACTORIES) == implemented_models


def _inverse_cdf_cases():
    cases = []
    for model_name in MODEL_FACTORIES:
        model_class = getattr(analytical, model_name)
        for method_name in dir(model_class):
            if method_name == "icdf" or method_name.endswith("_icdf"):
                cases.append((model_name, method_name))
    return cases


@pytest.mark.parametrize("model_name, method_name", _inverse_cdf_cases())
def test_inverse_cdf_methods_invert_their_distribution(model_name, method_name):
    model = MODEL_FACTORIES[model_name]()
    probabilities = np.linspace(0.1, 0.9, 9)

    quantiles = getattr(model, method_name)(probabilities)
    recovered_probabilities = np.interp(quantiles, model.xvals, model.cdf)

    assert np.all(np.isfinite(quantiles))
    assert np.allclose(recovered_probabilities, probabilities, atol=2e-4)


def test_normal_distribution_accepts_location_and_scale():
    x = np.array([-1.0, 0.0, 1.0])

    result = analytical.Normal(x, mu=1.0, sigma=2.0)

    assert result.mu == 1.0
    assert result.sigma == 2.0
    assert result.pdf[2] > result.pdf[0]
    assert np.all(np.diff(result.cdf) > 0.0)
