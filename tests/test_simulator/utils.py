import numpy as np
import pandas as pd

from gaiaxpy.config.paths import config_path
from gaiaxpy.core.generic_functions import str_to_array
from gaiaxpy.core.pandas_compat import CSV_FLOAT_PRECISION_KWARGS
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.simulator.util.paths import models_path
from tests.files.paths import config_path as test_config_path

test_models_path = test_config_path / 'simulator/dr4/models'

models_dict = {BANDS.bp: {3: test_models_path / 'XpMcMcBP-R18HR-L7_3-D3_v461z-DIOPS-1625_1000_1000_3models.avro',
                          1000: models_path / 'XpMcMcBP-R18HR-L7_3-D3_v461z-DIOPS-1625_1000_1000.avro'},
               BANDS.rp: {3: test_models_path / 'XpMcMcRP-R19HR-L7_3-D3_v198u-DIOPS-1625-NOOPT_1000_1000_3models.avro',
                          1000: models_path / 'XpMcMcRP-R19HR-L7_3-D3_v198u-DIOPS-1625-NOOPT_1000_1000.avro'}}


def upper_triangular_to_symmetric_matrix(array, size):
    matrix = np.zeros((size, size))
    indices = np.triu_indices(size)
    matrix[indices] = array
    matrix[(indices[1], indices[0])] = array
    return matrix


def subtract_reference_corrections(solution_df, band):
    """Adjust bias-free reference without calling the production anti-correction."""
    table = pd.read_csv(config_path / 'input_correction' / 'C5PPV-204_corrections.csv',
                        comment='#', converters={'corr': str_to_array}, **CSV_FLOAT_PRECISION_KWARGS)
    table = table.loc[table['xp'] == band]

    def select(first):
        first = np.clip(first, table['mag_min'].min(), table['mag_max'].max())
        matches = table.loc[(table['mag_min'] <= first) & (first <= table['mag_max'])]
        assert len(matches) == 1, f'Expected one reference correction for {band} at {first}'
        return matches.index[0], matches['corr'].iloc[0]

    expected_output = []
    for original_coeffs in solution_df[f'{band}_coefficients']:
        index, correction_array = select(original_coeffs[0])
        corrected_coeffs = original_coeffs - correction_array
        retry_index, retry_correction_array = select(corrected_coeffs[0])
        if retry_index != index:
            corrected_coeffs = original_coeffs - retry_correction_array
        expected_output.append(corrected_coeffs)
    solution_df = solution_df.copy()
    solution_df[f'{band}_coefficients'] = expected_output
    return solution_df
