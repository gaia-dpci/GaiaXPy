import numpy as np
import pandas as pd
import pytest

from gaiaxpy import compute_k_basis, simulate
from gaiaxpy.simulator.util.flux_rebinner import FluxRebinner


@pytest.mark.parametrize('sampling', [np.linspace(300., 1200., 901),
                                      np.array([310.2, 312., 315.7, 320.]),
                                      np.array([500., 600.])])
def test_rebinning_matrix(sampling):
    rebinner = FluxRebinner(np.arange(310., 321.))
    flux = np.random.default_rng(42).normal(size=sampling.size)
    np.testing.assert_allclose(rebinner.compute_rebinning_matrix(sampling) @ flux,
                               rebinner.apply(sampling, flux), atol=1e-14)


@pytest.mark.long
@pytest.mark.parametrize('band', ['bp', 'rp'])
def test_k_basis_matches_simulate(band):
    sampling = np.linspace(330., 1050., 145)
    flux = 1e-15 * (1 + np.sin(sampling / 100.))
    data = pd.DataFrame({'source_id': [42], 'flux': [flux]})
    matrices = compute_k_basis(sampling, band=band, return_ensemble=True, disable_info=True)
    mean = compute_k_basis(sampling, band=band, disable_info=True)
    result, _ = simulate(data, sampling, band=band, apply_coefficient_correction=False,
                         save_file=False, disable_info=True)
    individual = matrices[band] @ flux
    expected = result[f'{band}_coefficients'].iloc[0]
    assert set(mean) == {band}
    assert mean[band].shape == (len(expected), sampling.size)
    np.testing.assert_allclose(mean[band] @ flux, expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(individual.mean(axis=0), expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(individual.std(axis=0, ddof=1),
                               result[f'{band}_coefficient_errors'].iloc[0], rtol=1e-6, atol=1e-9)


def test_invalid_return_ensemble():
    with pytest.raises(TypeError, match='return_ensemble'):
        compute_k_basis(np.array([330., 331.]), return_ensemble='False')
