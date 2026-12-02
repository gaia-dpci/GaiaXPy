import numpy as np
import pandas as pd
import pytest

from gaiaxpy import convert
from gaiaxpy.config.paths import bspline_bases_file
from gaiaxpy.converter.converter import _convert
from gaiaxpy.core.custom_errors import ArchiveAuthenticationError
from gaiaxpy.core.generic_functions import str_to_array
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.pandas_compat import CSV_FLOAT_PRECISION_KWARGS
from tests.files.continuous import two_sources_file
from tests.files.converter import no_corr_output_file, with_corr_output_file
from tests.utils.utils import assert_dfs_equal


def test_missing_band_source_no_input_correction(anonymised_dr4_solution_id):
    solution_df = pd.read_csv(no_corr_output_file, **CSV_FLOAT_PRECISION_KWARGS,
                              converters={'flux': lambda x: str_to_array(x),
                                          'flux_error': lambda x: str_to_array(x)})
    output_df, _ = _convert(two_sources_file, config_file=bspline_bases_file, save_file=False,
                            input_correction=False, release=RELEASES.dr4)
    assert_dfs_equal(output_df, solution_df)


def test_missing_band_source_with_correlation_no_input_correction(anonymised_dr4_solution_id):
    solution_df = pd.read_csv(with_corr_output_file, **CSV_FLOAT_PRECISION_KWARGS,
                              converters={key: lambda x: str_to_array(x) for key in
                                          ['correlation', 'flux', 'flux_error']})
    output_df, _ = _convert(two_sources_file, sampling=np.linspace(0.0, 60.0, 18),
                            config_file=bspline_bases_file, with_correlation=True, save_file=False,
                            input_correction=False, release=RELEASES.dr4)
    assert_dfs_equal(output_df, solution_df)


@pytest.mark.archive
def test_dr4_from_archive():
    with pytest.raises(ArchiveAuthenticationError):
        convert([1, 2], save_file=False, release='dr4', username='username', password='password')
    with pytest.raises(ArchiveAuthenticationError):
        convert('select * from gaiadr4.gaia_source WHERE source_id IN (1, 2)', save_file=False, release='dr4',
                username='username', password='password')
