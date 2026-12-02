from types import SimpleNamespace

import numpy as np
import pytest

from gaiaxpy.simulator.instrument.response import Response
from gaiaxpy.simulator.util.xp_ccd_type import XpCcdType


@pytest.mark.parametrize('kind,coefficient,expected', [
    ('Linear', 1., 2.),
    ('Exponential', 1., 3.718281828459045),
    ('Exponential', 1000., 1.0142320547350045e304),
])
def test_response_preserves_linear_and_exponential_distortions(kind, coefficient, expected):
    wavelength = np.array([400., 500., 600., 620., 640., 700.])
    model = SimpleNamespace(band=XpCcdType.BP, resp_wave=wavelength,
                            resp_nominal=np.ones(6), resp_additive=np.zeros(6),
                            resp_kind=kind, resp_mode='Dispersed', resp_func='Bspline',
                            num_response_parameters=4, resp_config=[0.] * 3 + [1.] * 3,
                            df_nominal_wave=wavelength, df_nominal_al_pos=np.linspace(0., 1., 6))
    response = Response(model, wavelength)
    # Equal coefficients give a constant distortion because these bases sum to one.
    response.set_parameters(np.array([coefficient, coefficient, coefficient, 0.]))
    actual = response.get_value()
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, np.full(6, expected), rtol=1e-14, atol=1e-15)
