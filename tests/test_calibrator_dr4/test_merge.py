import numpy as np
import numpy.testing as npt

from gaiaxpy.calibrator.calibrator import _create_merge
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.satellite import BANDS


def test_merge_for_sampling_with_step_2():
    step_2_sampling = np.arange(336, 1021, 2)
    assert len(step_2_sampling) == 343
    # BP
    step_2_bp = np.concatenate([np.ones(150), np.array([0.75, 0.5, 0.25]), np.zeros(len(step_2_sampling) - 153)])
    npt.assert_array_equal(step_2_bp, _create_merge(BANDS.bp, step_2_sampling, release=RELEASES.dr4))
    # RP
    step_2_rp = np.ones_like(step_2_bp) - step_2_bp
    npt.assert_array_equal(step_2_rp, _create_merge(BANDS.rp, step_2_sampling, release=RELEASES.dr4))


def test_merge_for_sampling_with_step_05():
    step_05_sampling = np.arange(336, 1021, 0.5)
    assert len(step_05_sampling) == 1370
    # BP
    mid_bp = np.array([0.9375, 0.875, 0.8125, 0.75, 0.6875, 0.625, 0.5625, 0.5, 0.4375, 0.375, 0.3125, 0.25, 0.1875,
                       0.125, 0.0625])
    step_05_bp = np.concatenate([np.ones(597), mid_bp, np.zeros(len(step_05_sampling) - 597 - len(mid_bp))])
    npt.assert_array_equal(step_05_bp, _create_merge(BANDS.bp, step_05_sampling, release=RELEASES.dr4))
    # RP
    step_05_rp = np.ones_like(step_05_bp) - step_05_bp
    npt.assert_array_equal(step_05_rp, _create_merge(BANDS.rp, step_05_sampling, release=RELEASES.dr4))
