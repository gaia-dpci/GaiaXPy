from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gaiaxpy.core.generic_functions import str_to_array
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.input_reader.input_correction import prepare_corrections
from gaiaxpy.simulator.data import SimulatedSpectrum
from gaiaxpy.simulator.instrument.xp_engine import XpEngine
from gaiaxpy.simulator.simulator import simulate


def test_instrument_engine_has_no_additive_bias():
    # Create engine, but do not run init
    engine = XpEngine.__new__(XpEngine)
    engine.d_inv = np.array([[1., 2.], [3., 4.]])
    engine.kern = np.array([[1., 2., 3.], [4., 5., 6.]])
    np.testing.assert_array_equal(engine.get_value(np.array([1., 2., 3.])), [78., 170.])
    np.testing.assert_array_equal(engine.get_value(np.zeros(3)), [0., 0.])


@pytest.mark.parametrize('band', [BANDS.bp, BANDS.rp, None], ids=[f'{BANDS.bp}-only', f'{BANDS.rp}-only', 'both'])
@pytest.mark.parametrize('correction_kwargs', [{}, {'apply_coefficient_correction': False}],
                         ids=['default', 'disabled'])
def test_simulator_anti_corrects_final_coefficients_before_returning_and_saving(mocker, tmp_path, band,
                                                                                correction_kwargs):
    sampling = np.array([310., 311., 312.])
    config = {'basis_config': 'basis', 'ext_bases': 'bases', 'model': {BANDS.bp: f'{BANDS.bp}-model',
                                                                       BANDS.rp: f'{BANDS.rp}-model'}}
    mocker.patch('gaiaxpy.simulator.simulator.SimulatorDispatcher.build', return_value=config)
    mocker.patch('gaiaxpy.simulator.simulator.build_simulator_metadata', return_value={})
    basis = mocker.patch('gaiaxpy.simulator.simulator.BasisFunctionUtil').return_value
    basis.get_configuration.return_value = (np.arange(2.), np.eye(2))
    mocker.patch('gaiaxpy.simulator.simulator.read_yaml')
    mocker.patch('gaiaxpy.simulator.simulator.InstrumentModel',
                 side_effect=lambda path: SimpleNamespace(band=path.split('-')[0].upper()))
    input_data = pd.DataFrame({'source_id': [42, 7], 'flux': [np.ones(sampling.size), np.ones(sampling.size)]})
    mocker.patch('gaiaxpy.simulator.simulator.InputReader.read',
                 return_value=(input_data, 'csv', RELEASES.dr4))
    mocker.patch('gaiaxpy.simulator.simulator.iter_photon_spectra')
    covariance = np.diag([9., 16.])
    mocker.patch('gaiaxpy.simulator.simulator.MiogEngine').return_value.apply.side_effect = lambda *args: [
        SimulatedSpectrum(42, np.array([10.5, 100.]), covariance),
        SimulatedSpectrum(7, np.array([25., 50.]), covariance)
    ]
    rows = [{'xp': xp, 'mag_min': lower, 'mag_max': upper, 'corr': np.array(vector)} for xp in BANDS for
            lower, upper, vector in
            [(-10., np.nextafter(10., -np.inf), [1., 5.]), (10., np.nextafter(20., -np.inf), [2., 7.]),
             (20., 30., [4., 11.])]]
    mocker.patch('gaiaxpy.input_reader.input_correction.prepare_corrections',
                 return_value=prepare_corrections(pd.DataFrame(rows)))

    result, returned_sampling = simulate('unused.csv', sampling, band=band, output_path=tmp_path,
                                         output_file='corrected', output_format='csv', **correction_kwargs)
    corrected = correction_kwargs.get('apply_coefficient_correction', True)
    assert list(result.source_id) == [42, 7]
    np.testing.assert_array_equal(returned_sampling, sampling)
    expected_bands = BANDS if band is None else (band,)
    saved = pd.read_csv(tmp_path / 'corrected.csv', comment='#', converters={
        f'{xp}_{field}': str_to_array for xp in expected_bands
        for field in ('coefficients', 'coefficient_errors', 'coefficient_correlations')})
    assert list(saved.source_id) == [42, 7]
    for xp in expected_bands:
        column = f'{xp}_coefficients'
        np.testing.assert_array_equal(result[column].iloc[0], [9.5, 95.] if corrected else [10.5, 100.])
        np.testing.assert_array_equal(result[column].iloc[1], [21., 39.] if corrected else [25., 50.])
        for i in range(2):
            np.testing.assert_array_equal(saved[column].iloc[i], result[column].iloc[i])
            np.testing.assert_array_equal(result[f'{xp}_coefficient_errors'].iloc[i], [3., 4.])
            np.testing.assert_array_equal(result[f'{xp}_coefficient_correlations'].iloc[i], [0.])
        np.testing.assert_array_equal(result[f'{xp}_standard_deviation'], [1., 1.])
    if band is not None:
        other_band = BANDS.rp if band == BANDS.bp else BANDS.bp
        assert f'{other_band}_coefficients' not in result


@pytest.mark.parametrize('band', BANDS)
def test_reference_comparison_subtracts_once_and_preserves_reference(mocker, band):
    from tests.test_simulator.test_simulator import subtract_reference_corrections

    # Use np.nextafter to make table unambiguous
    table = pd.DataFrame([
        {'xp': band, 'mag_min': -10., 'mag_max': np.nextafter(10., -np.inf), 'corr': np.array([1., 5.])},
        {'xp': band, 'mag_min': 10., 'mag_max': 20., 'corr': np.array([2., 7.])}
    ])

    mocker.patch('tests.test_simulator.test_simulator.pd.read_csv', return_value=table)
    reference = pd.DataFrame({'source_id': [42, 7],
                              f'{band}_coefficients': [np.array([15., 100.]), np.array([10.5, 100.])]})
    expected = subtract_reference_corrections(reference, band)
    np.testing.assert_array_equal(expected[f'{band}_coefficients'].iloc[0], [13., 93.])
    np.testing.assert_array_equal(expected[f'{band}_coefficients'].iloc[1], [9.5, 95.])
    np.testing.assert_array_equal(reference[f'{band}_coefficients'].iloc[0], [15., 100.])
    np.testing.assert_array_equal(reference[f'{band}_coefficients'].iloc[1], [10.5, 100.])


@pytest.mark.parametrize('invalid_value', ['True', 'False', 0, 1, None])
def test_invalid_apply_coefficient_correction(invalid_value):
    with pytest.raises(TypeError, match="The value of 'apply_coefficient_correction' must be a boolean"):
        simulate(None, np.linspace(330, 1050, 721),
                 apply_coefficient_correction=invalid_value, save_file=False)
