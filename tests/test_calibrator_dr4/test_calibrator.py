import numpy.testing as npt
import pytest

from gaiaxpy import calibrate
from gaiaxpy.core.custom_errors import ArchiveAuthenticationError
from tests.files.continuous import dr4_spectra_sample
from tests.utils.utils import assert_dfs_equal


def test_sampling_matching_results(anonymised_dr4_solution_id):
    result_default_sampling, default_sampling = calibrate(dr4_spectra_sample, save_file=False)
    result_custom_sampling, custom_sampling = calibrate(dr4_spectra_sample, save_file=False, sampling=default_sampling)
    npt.assert_array_equal(default_sampling, custom_sampling)
    assert_dfs_equal(result_default_sampling, result_custom_sampling, rtol=1e-12, atol=1e-12)


@pytest.mark.archive
def test_dr4_from_archive():
    with pytest.raises(ArchiveAuthenticationError):
        calibrate([1, 2], save_file=False, release='dr4', username='username', password='password')
    with pytest.raises(ArchiveAuthenticationError):
        calibrate('select * from gaiadr4.gaia_source WHERE source_id IN (1, 2)', save_file=False, release='dr4',
                  username='username', password='password')
