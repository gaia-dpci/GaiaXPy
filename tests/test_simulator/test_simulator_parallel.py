import numpy as np
import pytest

from gaiaxpy.core.satellite import BANDS
from gaiaxpy.simulator.simulator import _simulate
from tests.files.simulator import simulator_input
from tests.test_simulator.utils import models_dict
from tests.utils.utils import assert_dfs_equal


@pytest.mark.parametrize('band,model', [(BANDS.bp, models_dict[BANDS.bp][3]),
                                        (BANDS.rp, models_dict[BANDS.rp][3])])
def test_parallel_and_sequential_results_are_equal(tmp_path, band, model):
    sampling = np.arange(310, 1201, 1)

    parallel_df, _ = _simulate(simulator_input, sampling=sampling, input_model=model, save_file=False, parallel=True)
    sequential_df, _ = _simulate(simulator_input, sampling=sampling, input_model=model, save_file=False, parallel=False)

    assert_dfs_equal(parallel_df, sequential_df, atol=1e-12, rtol=1e-12)
