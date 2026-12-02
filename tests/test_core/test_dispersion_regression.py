"""Numerical regressions for the DR3 and DR4 dispersion relations."""

import numpy as np
import numpy.testing as npt
import pytest

from gaiaxpy import pwl_to_wl, wl_to_pwl, pwl_range, wl_range
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.satellite import BANDS


# Fixed values from the DR3 v375wi/v142r and DR4 v461z/v198u tables.
@pytest.mark.parametrize('release, band, wavelengths, coordinates', [
    (RELEASES.dr3, BANDS.bp, [300., 400., 401., 500., 1100.], [62.52577, 34.92478, 34.76044, 23.23917, 3.28598]),
    (RELEASES.dr3, BANDS.rp, [520., 700., 701., 900., 1100.], [-11.94028, 21.55034, 21.67353, 40.51257, 53.80292]),
    (RELEASES.dr4, BANDS.bp, [290., 400., 401., 500., 1200.], [65.4731, 35.0653, 34.9070, 23.6504, 2.1734]),
    (RELEASES.dr4, BANDS.rp, [560., 700., 701., 900., 1230.], [-0.1165, 21.4059, 21.5259, 40.1793, 61.5999]),
])
def test_release_specific_tabulated_values(release, band, wavelengths, coordinates):
    npt.assert_allclose(wl_to_pwl(band, wavelengths, release), coordinates, rtol=0, atol=1e-10)
    npt.assert_allclose(pwl_to_wl(band, coordinates, release), wavelengths, rtol=0, atol=1e-8)


@pytest.mark.parametrize('release, band, wavelength, coordinate', [
    (RELEASES.dr3, BANDS.bp, 400.25, 34.883695),
    (RELEASES.dr3, BANDS.rp, 700.25, 21.5811375),
    (RELEASES.dr4, BANDS.bp, 400.25, 35.025725),
    (RELEASES.dr4, BANDS.rp, 700.25, 21.4359),
])
def test_release_specific_interpolation(release, band, wavelength, coordinate):
    assert wl_to_pwl(band, wavelength, release) == pytest.approx(coordinate, rel=0, abs=1e-10)
    assert pwl_to_wl(band, coordinate, release) == pytest.approx(wavelength, rel=0, abs=1e-8)


@pytest.mark.parametrize('release, band, wavelengths, coordinates', [
    (RELEASES.dr3, BANDS.bp, (330, 643), [51.10820, 14.83852]),
    (RELEASES.dr3, BANDS.rp, (635, 1020), [12.48004, 48.86102]),
    (RELEASES.dr4, BANDS.bp, (336, 642), [48.6597, 15.3371]),
    (RELEASES.dr4, BANDS.rp, (634, 1020), [12.5362, 48.6875]),
])
def test_release_specific_spectral_endpoints(release, band, wavelengths, coordinates):
    assert tuple(wl_range(band, release)) == wavelengths
    npt.assert_allclose(pwl_range(band, release), coordinates, rtol=0, atol=1e-10)


@pytest.mark.parametrize('release, band, wl_bounds, pwl_bounds', [
    (RELEASES.dr3, BANDS.bp, (300., 1100.), (3.28598, 62.52577)),
    (RELEASES.dr3, BANDS.rp, (520., 1100.), (-11.94028, 53.80292)),
    (RELEASES.dr4, BANDS.bp, (290., 1200.), (2.1734, 65.4731)),
    (RELEASES.dr4, BANDS.rp, (560., 1230.), (-0.1165, 61.5999)),
])
def test_release_specific_strict_bounds(release, band, wl_bounds, pwl_bounds):
    for func, bounds in ((wl_to_pwl, wl_bounds), (pwl_to_wl, pwl_bounds)):
        low, high = bounds
        assert np.isfinite(func(band, [low, high], release)).all()
        for outside in (np.nextafter(low, -np.inf), np.nextafter(high, np.inf)):
            with pytest.raises(ValueError):
                func(band, outside, release)


def test_dr4_bp_missing_rows_do_not_extend_domain():
    # The RP table continues beyond the final BP entry at 1200 nm.
    assert wl_to_pwl(BANDS.bp, 1200., RELEASES.dr4) == pytest.approx(2.1734)
    assert wl_to_pwl(BANDS.rp, 1201., RELEASES.dr4) == pytest.approx(59.9178)
    with pytest.raises(ValueError):
        wl_to_pwl(BANDS.bp, 1201., RELEASES.dr4)
