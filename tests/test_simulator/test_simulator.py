from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gaiaxpy.core.generic_functions import correlation_to_covariance, str_to_array
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.pandas_compat import CSV_FLOAT_PRECISION_KWARGS
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.simulator.simulator import _simulate, simulate
from tests.files.simulator import (sim_bp_solution, sim_rp_solution, sim_bp_solution_300_1200_1nm,
                                   sim_bp_solution_300_1200_01nm, sim_rp_solution_300_1200_01nm,
                                   sim_bp_solution_370_1000_01nm)
from tests.files.simulator import (simulator_input, spss_1nm, spss_01nm_full, sed_01nm_370_1000,
                                   sim_rp_solution_300_1200_1nm, sim_rp_solution_370_1000_01nm)
from tests.test_simulator.utils import models_dict, subtract_reference_corrections, upper_triangular_to_symmetric_matrix
from tests.utils.utils import assert_dfs_equal


@pytest.mark.parametrize('band,model,solution', [(BANDS.bp, models_dict[BANDS.bp][3], sim_bp_solution),
                                                 (BANDS.rp, models_dict[BANDS.rp][3], sim_rp_solution)])
def test_simulator(tmp_path, band, model, solution):
    sampling = np.arange(310, 1201, 1)
    array_cols = [f'{band}_coefficients', f'{band}_coefficient_errors', f'{band}_coefficient_correlations']
    output_path = Path(tmp_path)
    output_df, _ = _simulate(simulator_input, sampling=sampling, input_model=model, output_path=output_path,
                             output_file='out', output_format='csv', parallel=True)
    # Read solution file
    solution_df = pd.read_csv(solution, converters=dict([(column, lambda x: str_to_array(x)) for column in array_cols]),
                              **CSV_FLOAT_PRECISION_KWARGS)
    solution_df = subtract_reference_corrections(solution_df, band)
    assert_dfs_equal(output_df, solution_df, atol=1e-9, rtol=1e-9)


def test_list_and_query():
    sampling = np.arange(310, 1201, 1)
    with pytest.raises(ValueError, match="does not support Archive inputs"):
        _ = _simulate([12345, 56789], sampling=sampling, band=BANDS.bp)
    with pytest.raises(ValueError, match="does not support Archive inputs"):
        _ = _simulate('select top 2 from gaiadr3.gaia_source', sampling=sampling, band=BANDS.bp)


@pytest.mark.parametrize('band,model,expected_columns', [(BANDS.bp, models_dict[BANDS.bp][3],
                                                          ['source_id', 'bp_n_parameters',
                                                           'bp_standard_deviation', 'bp_coefficients',
                                                           'bp_coefficient_errors', 'bp_coefficient_correlations']),
                                                         (BANDS.rp, models_dict[BANDS.rp][3],
                                                          ['source_id', 'rp_n_parameters',
                                                           'rp_standard_deviation', 'rp_coefficients',
                                                           'rp_coefficient_errors', 'rp_coefficient_correlations'])])
def test_simulator_output_columns(band, model, expected_columns):
    sampling = np.arange(310, 1201, 1)

    output_df, returned_sampling = _simulate(simulator_input, sampling=sampling, input_model=model, save_file=False,
                                             parallel=False)

    assert list(output_df.columns) == expected_columns
    np.testing.assert_array_equal(returned_sampling, sampling)


@pytest.mark.parametrize('simulator', [_simulate, simulate], ids=['private', 'public'])
def test_simulator_rejects_non_dr4_release(simulator):
    sampling = np.arange(310, 1201, 1)

    with pytest.raises(ValueError, match='only implemented for DR4'):
        simulator(simulator_input, sampling=sampling, band=BANDS.bp, save_file=False, release=RELEASES.dr3)


@pytest.mark.parametrize('spss,sampling,solution,band,nmodels',
                         [(spss_1nm, np.arange(300, 1201, 1),
                           sim_bp_solution_300_1200_1nm, BANDS.bp, 3),
                          (spss_1nm, np.arange(300, 1201, 1),
                           sim_rp_solution_300_1200_1nm, BANDS.rp, 3),
                          (spss_01nm_full, np.arange(300, 1200.1, 0.1),
                           sim_bp_solution_300_1200_01nm, BANDS.bp, 3),
                          (spss_01nm_full, np.arange(300, 1200.1, 0.1),
                           sim_rp_solution_300_1200_01nm, BANDS.rp, 3),
                          pytest.param(sed_01nm_370_1000,
                                       np.arange(370, 1000.1, 0.1),
                                       sim_bp_solution_370_1000_01nm, BANDS.bp, 1000,
                                       marks=pytest.mark.long, id='bp-1000-models'),
                          pytest.param(sed_01nm_370_1000,
                                       np.arange(370, 1000.1, 0.1),
                                       sim_rp_solution_370_1000_01nm, BANDS.rp, 1000,
                                       marks=pytest.mark.long, id='rp-1000-models')])
def test_spss_numeric(spss, sampling, solution, band, nmodels):
    output, _ = _simulate(spss, sampling=sampling, input_model=models_dict[band][nmodels], band=band, save_file=False)
    solution_df = pd.read_csv(solution, **CSV_FLOAT_PRECISION_KWARGS,
                              converters={f'{band}_coefficients': lambda x: str_to_array(x),
                                          f'{band}_covariance': lambda x: str_to_array(x)})
    solution_df = subtract_reference_corrections(solution_df, band)
    solution_df[f'{band}_covariance'] = [upper_triangular_to_symmetric_matrix(cov, len(coeffs))
                                         for cov, coeffs in zip(solution_df[f'{band}_covariance'],
                                                                solution_df[f'{band}_coefficients'])]

    output = output.sort_values(by=['source_id']).reset_index(drop=True)
    solution_df = solution_df.sort_values(by=['source_id']).reset_index(drop=True)

    # Test files were obtained from MIOG Java project (Apache Commons Math and NumPy/BLAS).
    # These test files contain bias-free coefficients.
    for actual, expected in zip(output[f'{band}_coefficients'], solution_df[f'{band}_coefficients']):
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8)

    reconstructed_covariances = [correlation_to_covariance(correlation, error, stdev)
                                 for correlation, error, stdev in zip(output[f'{band}_coefficient_correlations'],
                                                                      output[f'{band}_coefficient_errors'],
                                                                      output[f'{band}_standard_deviation'])]
    for actual, expected in zip(reconstructed_covariances, solution_df[f'{band}_covariance']):
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=2e-7)


@pytest.mark.parametrize('band', [BANDS.bp, BANDS.rp, None], ids=[BANDS.bp, BANDS.rp, 'combined'])
def test_dataframe_matches_file_input(band, mocker):
    sampling = np.arange(310, 1201, 1)
    frame = pd.read_csv(simulator_input, comment='#', **CSV_FLOAT_PRECISION_KWARGS)
    original = frame.copy(deep=True)
    from gaiaxpy.core.config_dispatcher import SimulatorDispatcher

    config = SimulatorDispatcher().build(RELEASES.dr4)
    config['model'] = {xp: models_dict[xp][3] for xp in BANDS}
    mocker.patch('gaiaxpy.simulator.simulator.SimulatorDispatcher.build', return_value=config)
    kwargs = dict(sampling=sampling, band=band, save_file=False, parallel=False)
    file_output, file_sampling = _simulate(simulator_input, **kwargs)
    frame_output, frame_sampling = _simulate(frame, **kwargs)
    assert_dfs_equal(frame_output, file_output, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(frame_sampling, file_sampling)
    pd.testing.assert_frame_equal(frame, original)
