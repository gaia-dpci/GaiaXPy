import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from gaiaxpy.core import release_resolution
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.xp_epoch_spectra import (Calibration, CalibrationLibrary, CcdGate, CcdRow, EpochSpectrum, Fov,
                                      InstrumentModel, LsqSolution, XpType, XpWindowClass)

# Synthetic transit id encoding obmt50=12345*4096, fov=FOLLOWING, row=ROW5 (see
# gaiaxpy.xp_epoch_spectra.satellite.transit_id for the bit layout).
SYNTHETIC_TRANSIT_ID = 1618137088


def _array_str(values: list[float]) -> str:
    return '(' + ', '.join(str(v) for v in values) + ')'


def _row(source_id=123, transit_id=456, bp_masked_samples=None, rp_masked_samples=None, n_bp_samples=3,
         n_rp_samples=3):
    return {
        "solution_id": 123434,
        "source_id": source_id,
        "transit_id": transit_id,
        "window_class": 0,
        "bp_obs_time": 1223.4,
        "bp_pseudo_wavelength": "(1.0, 2.0, 3.0)" if n_bp_samples else None,
        "bp_flux": "(10.0, 20.0, 30.0)" if n_bp_samples else None,
        "bp_flux_error": "(0.1, 0.2, 0.3)" if n_bp_samples else None,
        "bp_gate": 0,
        "bp_ac_window_centre": 0.0,
        "bp_ac_ce": 0.0,
        "bp_ac_rate": 0.0,
        "bp_masked_samples": bp_masked_samples,
        "rp_obs_time": 3221.4,
        "rp_pseudo_wavelength": "(1.0, 2.0, 3.0)" if n_rp_samples else None,
        "rp_flux": "(10.0, 20.0, 30.0)" if n_rp_samples else None,
        "rp_flux_error": "(0.1, 0.2, 0.3)" if n_rp_samples else None,
        "rp_gate": 0,
        "rp_ac_window_centre": 0.0,
        "rp_ac_ce": 0.0,
        "rp_ac_rate": 0.0,
        "rp_masked_samples": rp_masked_samples,
        "bp_ccd_info_flags": 0,
        "bp_ccd_proc_flags": 15488,
        "rp_ccd_info_flags": 0,
        "rp_ccd_proc_flags": 15488
    }


def _row_loader(source_id: int, transit_id: int, n_bp_samples: int | None = 3, n_rp_samples: int | None = 3,
                bp_gate: str = '0',
                rp_gate: str = '4', window_class: str = '0', bp_masked_samples: list[int] | None = None, ) \
        -> dict[str, str]:
    row = dict.fromkeys(_FIELDNAMES, '')
    row['solution_id'] = '999'
    row['source_id'] = str(source_id)
    row['transit_id'] = str(transit_id)
    row['window_class'] = window_class
    row['bp_ccd_info_flags'] = '0'
    row['bp_ccd_proc_flags'] = '0'
    row['rp_ccd_info_flags'] = '0'
    row['rp_ccd_proc_flags'] = '0'

    if n_bp_samples is not None:
        row['bp_obs_time'] = '1710.0'
        row['bp_pseudo_wavelength'] = _array_str([float(i) for i in range(n_bp_samples)])
        row['bp_flux'] = _array_str([1.0] * n_bp_samples)
        row['bp_flux_error'] = _array_str([0.1] * n_bp_samples)
        row['bp_gate'] = bp_gate
        row['bp_ac_window_centre'] = '850.5'
        row['bp_ac_ce'] = '-0.01'
        row['bp_ac_rate'] = '0.0'
        if bp_masked_samples is not None:
            row['bp_masked_samples'] = '(' + ', '.join(str(i) for i in bp_masked_samples) + ')'
    else:
        row['bp_gate'] = '0'

    if n_rp_samples is not None:
        row['rp_obs_time'] = '1710.0'
        row['rp_pseudo_wavelength'] = _array_str([float(i) for i in range(n_rp_samples)])
        row['rp_flux'] = _array_str([2.0] * n_rp_samples)
        row['rp_flux_error'] = _array_str([0.2] * n_rp_samples)
        row['rp_gate'] = rp_gate
        row['rp_ac_window_centre'] = '900.5'
        row['rp_ac_ce'] = '0.02'
        row['rp_ac_rate'] = '0.0'
    else:
        row['rp_gate'] = '0'

    return row


# Columns exactly as they appear in a real "EPOCH_SPECTRUM_XP" archive export (confirmed against a
# real download, see gaiaxpy.xp_epoch_spectra.spectra.csv_loader).
_FIELDNAMES = ['solution_id', 'source_id', 'transit_id',
               'bp_obs_time', 'bp_pseudo_wavelength', 'bp_flux', 'bp_flux_error', 'bp_gate', 'bp_ac_window_centre',
               'bp_ac_ce', 'bp_ac_rate', 'bp_masked_samples',
               'rp_obs_time', 'rp_pseudo_wavelength', 'rp_flux', 'rp_flux_error', 'rp_gate', 'rp_ac_window_centre',
               'rp_ac_ce', 'rp_ac_rate', 'rp_masked_samples',
               'window_class', 'bp_ccd_info_flags', 'bp_ccd_proc_flags', 'rp_ccd_info_flags', 'rp_ccd_proc_flags', ]


def _write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    if path.suffix.lower() == '.ecsv':
        import pandas as pd
        from astropy.table import Table

        Table.from_pandas(pd.DataFrame(rows, columns=_FIELDNAMES)).write(path, format='ascii.ecsv')
        return path
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def epoch_spectrum() -> EpochSpectrum:
    n_samples = 60
    return EpochSpectrum(
        transit_id=SYNTHETIC_TRANSIT_ID,
        xp=XpType.BP,
        window_class=XpWindowClass.TWO_D,
        gate=CcdGate.NONE,
        ac_win_centre=0.1,
        ac_ce=0.01,
        ac_rate=0.0,
        obs_ars=30.0,
        pwl=np.arange(n_samples, dtype=float),
        flux=np.ones(n_samples),
        flux_error=np.full(n_samples, 0.1)
    )


@pytest.fixture
def instrument_model() -> InstrumentModel:
    return InstrumentModel(
        n_neighbour_samples_per_side=2,
        neighbour_sample_location_in_sample_width=np.array([1.0, 2.0]),
        neighbour_basis_knots=np.array([-3.0, 3.0]),
        al_basis_knots=np.array([0.0, 0.0, 0.0, 0.0, 59.0, 59.0, 59.0, 59.0]),
        al_basis_order=4,
        ref_pwl=30.0,
        ac_polynomial_degree=0,
        ref_ac_coord=0.0,
        al_flux_loss_ce_polynomial_degree=0,
        ac_flux_loss_ce_polynomial_degree=0,
        ac_flux_loss_ac_rate_polynomial_degree=0,
        ac_ce_clamping_min=-1.0,
        ac_ce_clamping_max=1.0
    )


@pytest.fixture
def calibration(instrument_model: InstrumentModel) -> Calibration:
    n_params = instrument_model.neighbour_bases.n_bases * instrument_model.al_bases.n_bases
    return Calibration(
        obmt_min=0,
        obmt_max=10_000_000_000,
        fov=Fov.FOLLOWING,
        row=CcdRow.ROW5,
        window_class=XpWindowClass.TWO_D,
        gate=CcdGate.NONE,
        solution=LsqSolution(
            degrees_of_freedom=n_params,
            number_of_parameters=n_params,
            number_of_measurements=n_params * 10,
            number_of_rejected_measurements=0,
            standard_deviation=0.01,
            chi_squared=1.0,
            parameters=np.ones(n_params)
        )
    )


@pytest.fixture
def calibration_library(instrument_model: InstrumentModel, calibration: Calibration) -> CalibrationLibrary:
    return CalibrationLibrary(xp=XpType.BP, model=instrument_model, calibrations=[calibration])


@pytest.fixture(autouse=True)
def auto_close_plotter_tests(request, monkeypatch):
    if request.node.get_closest_marker("plotter"):
        original_show = plt.show

        def show_briefly(*args, **kwargs):
            original_show(block=False)

            # Show the plot for 1 second
            if plt.get_fignums():
                plt.gcf().canvas.start_event_loop(1)

            plt.close("all")

        monkeypatch.setattr(plt, "show", show_briefly)

    yield
    plt.close("all")


@pytest.fixture
def anonymised_dr4_solution_id(monkeypatch):
    monkeypatch.setitem(release_resolution.release_solution_id, RELEASES.dr4,
                        [*release_resolution.release_solution_id[RELEASES.dr4], '123456789'])
