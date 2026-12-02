"""Check interpolation and strict coordinate bounds against the release-specific tables."""

import numpy as np
import numpy.testing as npt
import pytest

from gaiaxpy import pwl_to_wl, wl_to_pwl, pwl_range, wl_range
from gaiaxpy.core.dispersion_function import read_config_file
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.satellite import BANDS


@pytest.fixture(params=['wl_to_pwl', 'pwl_to_wl'])
def direction(request):
    return request.param


@pytest.fixture(params=list(RELEASES))
def release(request):
    return request.param


@pytest.fixture(params=list(BANDS))
def band(request):
    return request.param


@pytest.fixture
def table_coordinates(release, band):
    table = read_config_file(release)
    column = f'{band}_pwl'
    valid = table[['wl_nm', column]].dropna()
    return valid['wl_nm'].to_numpy(), valid[column].to_numpy()


@pytest.fixture
def conversion(direction, table_coordinates):
    wl, pwl = table_coordinates
    if direction == 'wl_to_pwl':
        func, x, y = wl_to_pwl, wl, pwl
    else:
        func, x, y = pwl_to_wl, pwl, wl
    order = np.argsort(x)
    return func, x[order], y[order]


def test_tabulated_values_and_interpolation(release, band, conversion, capsys):
    func, x, y = conversion
    npt.assert_allclose(func(band, x, release), y, rtol=1e-12, atol=1e-10)
    midpoints = (x[:-1] + x[1:]) / 2
    expected = (y[:-1] + y[1:]) / 2
    npt.assert_allclose(func(band, midpoints, release), expected, rtol=1e-12, atol=1e-10)
    assert capsys.readouterr().err == ''


@pytest.mark.parametrize('side', ['lower', 'upper'])
def test_outside_table_raises(release, band, conversion, side):
    func, x, _ = conversion
    i, j = (0, 1) if side == 'lower' else (-1, -2)
    outside = x[i] + (x[i] - x[j]) / 2
    with pytest.raises(ValueError):
        func(band, float(outside), release)


@pytest.mark.parametrize('side', ['lower', 'upper'])
def test_mixed_coordinates_raise(release, band, conversion, side):
    func, x, _ = conversion
    i, j = (0, 1) if side == 'lower' else (-1, -2)
    outside = x[i] + (x[i] - x[j]) / 2
    with pytest.raises(ValueError):
        func(band, [x[0], outside], release)
    with pytest.raises(ValueError):
        func(band, np.array([[x[0], x[-1]], [outside, x[0]]]), release)


def test_valid_coordinates_preserve_shape(release, band, conversion):
    func, x, y = conversion
    result = func(band, float(x[0]), release)
    assert isinstance(result, float)
    npt.assert_allclose(result, y[0])
    values = np.array([[x[0], x[1]], [x[-2], x[-1]]])
    expected = np.array([[y[0], y[1]], [y[-2], y[-1]]])
    result = func(band, values, release)
    assert isinstance(result, np.ndarray)
    assert result.shape == values.shape
    npt.assert_allclose(result, expected, rtol=1e-12, atol=1e-10)


def test_spectral_endpoints_preserve_wavelength_order(release, band, capsys):
    bounds = wl_range(band, release)
    expected = wl_to_pwl(band, [bounds.low, bounds.high], release)
    npt.assert_allclose(pwl_range(band, release), expected)
    assert capsys.readouterr().err == ''


def test_interpolation_outside_spectral_coverage(release, band, table_coordinates, capsys):
    wl, pwl = table_coordinates
    bounds = wl_range(band, release)
    midpoints = (wl[:-1] + wl[1:]) / 2
    outside = (midpoints < bounds.low) | (midpoints > bounds.high)
    if not np.any(outside):
        pytest.skip('No tabulated intervals outside the spectral coverage')
    expected = ((pwl[:-1] + pwl[1:]) / 2)[outside]
    coordinates = midpoints[outside]
    npt.assert_allclose(wl_to_pwl(band, coordinates, release), expected, rtol=1e-12, atol=1e-10)
    npt.assert_allclose(pwl_to_wl(band, expected, release), coordinates, rtol=1e-12, atol=1e-10)
    assert capsys.readouterr().err == ''
