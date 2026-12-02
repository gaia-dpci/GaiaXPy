import numpy as np
import pytest

from gaiaxpy.xp_epoch_spectra import CcdGate, CcdRow, EpochSpectrum, Fov, XpType, XpWindowClass


def test_decoded_properties(epoch_spectrum: EpochSpectrum) -> None:
    assert epoch_spectrum.fov == Fov.FOLLOWING
    assert epoch_spectrum.row == CcdRow.ROW5
    assert epoch_spectrum.obmt == 50 * 12345 * 4096
    assert epoch_spectrum.al_ce == epoch_spectrum.obs_ars - 30.0


def test_outlier_mask_defaults_to_all_false(epoch_spectrum: EpochSpectrum) -> None:
    assert epoch_spectrum.masked_samples is None
    mask = epoch_spectrum.outlier_mask
    assert mask.shape == epoch_spectrum.pwl.shape
    assert not mask.any()


def test_outlier_mask_from_masked_samples() -> None:
    n_samples = 10
    spectrum = EpochSpectrum(transit_id=0, xp=XpType.RP, window_class=XpWindowClass.ONE_D, gate=CcdGate.GATE05,
                             ac_win_centre=0.0, ac_ce=0.0, ac_rate=0.0, obs_ars=30.0,
                             pwl=np.arange(n_samples, dtype=float), flux=np.ones(n_samples),
                             flux_error=np.ones(n_samples), masked_samples=np.array([2, 5]))
    mask = spectrum.outlier_mask
    assert mask.sum() == 2
    assert mask[2] and mask[5]


def test_mismatched_array_lengths_raise_value_error() -> None:
    with pytest.raises(ValueError):
        EpochSpectrum(transit_id=0, xp=XpType.BP, window_class=XpWindowClass.TWO_D, gate=CcdGate.NONE,
                      ac_win_centre=0.0,
                      ac_ce=0.0, ac_rate=0.0, obs_ars=30.0, pwl=np.arange(60.0), flux=np.ones(59),
                      flux_error=np.ones(60))


def test_out_of_range_masked_samples_raise_value_error() -> None:
    with pytest.raises(ValueError):
        EpochSpectrum(transit_id=0, xp=XpType.BP, window_class=XpWindowClass.TWO_D, gate=CcdGate.NONE,
                      ac_win_centre=0.0,
                      ac_ce=0.0, ac_rate=0.0, obs_ars=30.0, pwl=np.arange(10.0), flux=np.ones(10),
                      flux_error=np.ones(10),
                      masked_samples=np.array([10]))
