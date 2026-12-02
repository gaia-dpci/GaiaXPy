import numpy as np
import pytest

from gaiaxpy.core.config_dispatcher import SimulatorDispatcher
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.simulator.simulator import _simulate, simulate
from tests.files.simulator import simulator_input
from tests.test_simulator.utils import models_dict
from tests.utils.utils import assert_dfs_equal


def test_simulator_no_band_computes_both(mocker):
    sampling = np.arange(310, 1201, 1)

    config_files = SimulatorDispatcher().build(RELEASES.dr4)
    config_files['model'] = {BANDS.bp: models_dict[BANDS.bp][3], BANDS.rp: models_dict[BANDS.rp][3]}

    mocker.patch('gaiaxpy.simulator.simulator.SimulatorDispatcher.build', return_value=config_files)

    bp_df, _ = _simulate(simulator_input, sampling=sampling, band=BANDS.bp, save_file=False, parallel=False)
    rp_df, _ = _simulate(simulator_input, sampling=sampling, band=BANDS.rp, save_file=False, parallel=False)

    both_df, returned_sampling = _simulate(simulator_input, sampling=sampling, band=None, save_file=False,
                                           parallel=False)

    assert list(both_df.columns) == ['source_id', 'bp_n_parameters', 'bp_standard_deviation', 'rp_n_parameters',
                                     'rp_standard_deviation',
                                     'bp_coefficients', 'rp_coefficients', 'bp_coefficient_errors',
                                     'bp_coefficient_correlations', 'rp_coefficient_errors',
                                     'rp_coefficient_correlations']

    assert_dfs_equal(both_df[['source_id', 'bp_n_parameters', 'bp_standard_deviation', 'bp_coefficients',
                              'bp_coefficient_errors', 'bp_coefficient_correlations']], bp_df, atol=1e-9, rtol=1e-9)
    assert_dfs_equal(both_df[['source_id', 'rp_n_parameters', 'rp_standard_deviation', 'rp_coefficients',
                              'rp_coefficient_errors', 'rp_coefficient_correlations']], rp_df, atol=1e-9, rtol=1e-9)

    np.testing.assert_array_equal(returned_sampling, sampling)


def test_invalid_band_without_model(mocker):
    sampling = np.arange(310, 1201, 1)

    config_files = SimulatorDispatcher().build(RELEASES.dr4)
    config_files['model'] = {BANDS.bp: models_dict[BANDS.bp][3], BANDS.rp: models_dict[BANDS.rp][3]}

    mocker.patch('gaiaxpy.simulator.simulator.SimulatorDispatcher.build', return_value=config_files)

    output_df, _ = simulate(simulator_input, sampling=sampling, save_file=False)

    assert list(output_df.columns) == ['source_id', 'bp_n_parameters', 'bp_standard_deviation', 'rp_n_parameters',
                                       'rp_standard_deviation', 'bp_coefficients', 'rp_coefficients',
                                       'bp_coefficient_errors', 'bp_coefficient_correlations',
                                       'rp_coefficient_errors', 'rp_coefficient_correlations']


def test_input_model_must_match_band():
    with pytest.raises(ValueError, match='The band selected does not match the band of the input model'):
        sampling = np.arange(310, 1201, 1)

        _simulate(simulator_input, sampling=sampling, input_model=models_dict[BANDS.rp][3], band=BANDS.bp,
                  save_file=False)
