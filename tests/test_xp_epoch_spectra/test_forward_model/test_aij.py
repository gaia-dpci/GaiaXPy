from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from gaiaxpy.core.satellite import BANDS
from gaiaxpy.xp_epoch_spectra import XpType, evaluate_aij

pytestmark = pytest.mark.epoch


def _row(bp=True, rp=True):
    row = {
        'source_id': 123,
        'transit_id': 456,
        'window_class': 0,
    }
    for prefix, present in zip(list(BANDS), (bp, rp)):
        row[f'{prefix}_pseudo_wavelength'] = np.array([1.0, 2.0]) if present else None
        row[f'{prefix}_flux'] = np.array([10.0, 20.0]) if present else None
        row[f'{prefix}_flux_error'] = np.array([0.1, 0.2]) if present else None
        row[f'{prefix}_masked_samples'] = None
        row[f'{prefix}_gate'] = 0
        row[f'{prefix}_ac_window_centre'] = 850.0
        row[f'{prefix}_ac_ce'] = 0.0
        row[f'{prefix}_ac_rate'] = 0.0
    return row


def _library(value):
    library = Mock()
    library.get_calibration_for_epoch_spectrum.return_value = object()
    library.model.evaluate.return_value = np.full((2, 3), value)
    library.model.get_all_neighbour_samples_pwls.return_value = np.array([0.5, 1.5, 2.5])
    return library


def test_evaluate_aij_returns_one_row_per_transit_with_bp_and_rp(mocker):
    mocker.patch(
        'gaiaxpy.xp_epoch_spectra.forward_model.aij._read_epoch_spectra_rows',
        return_value=pd.DataFrame([_row()])
    )
    bp_library = _library(1.0)
    rp_library = _library(2.0)

    result = evaluate_aij('ignored.csv', {XpType.BP: bp_library, XpType.RP: rp_library})

    assert list(result.columns) == [
        'source_id', 'transit_id', 'bp_a_ij', 'bp_pwl_neighbour', 'rp_a_ij', 'rp_pwl_neighbour'
    ]
    assert result.loc[0, 'source_id'] == 123
    assert result.loc[0, 'transit_id'] == 456
    np.testing.assert_array_equal(result.loc[0, 'bp_a_ij'], np.full((2, 3), 1.0))
    np.testing.assert_array_equal(result.loc[0, 'rp_a_ij'], np.full((2, 3), 2.0))
    np.testing.assert_array_equal(result.loc[0, 'bp_pwl_neighbour'], [0.5, 1.5, 2.5])
    np.testing.assert_array_equal(result.loc[0, 'rp_pwl_neighbour'], [0.5, 1.5, 2.5])


def test_evaluate_aij_keeps_missing_photometer_as_none(mocker):
    mocker.patch(
        'gaiaxpy.xp_epoch_spectra.forward_model.aij._read_epoch_spectra_rows',
        return_value=pd.DataFrame([_row(rp=False)])
    )

    result = evaluate_aij('ignored.csv', {XpType.BP: _library(1.0)})

    assert result.loc[0, 'rp_a_ij'] is None
    assert result.loc[0, 'rp_pwl_neighbour'] is None


def test_evaluate_aij_requires_library_for_present_photometer(mocker):
    mocker.patch(
        'gaiaxpy.xp_epoch_spectra.forward_model.aij._read_epoch_spectra_rows',
        return_value=pd.DataFrame([_row(rp=False)])
    )

    with pytest.raises(ValueError, match='No calibration library provided for photometer BP'):
        evaluate_aij('ignored.csv', {})


def test_evaluate_aij_warns_and_continues_when_no_matching_calibration(mocker):
    row = _row(rp=False)
    row['transit_id'] = 86052746321597987
    row['bp_gate'] = 4
    mocker.patch(
        'gaiaxpy.xp_epoch_spectra.forward_model.aij._read_epoch_spectra_rows',
        return_value=pd.DataFrame([row])
    )
    library = _library(1.0)
    library.get_calibration_for_epoch_spectrum.return_value = None

    warning = mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.aij._warning')
    result = evaluate_aij('ignored.csv', {XpType.BP: library})

    assert result.loc[0, 'bp_a_ij'] is None
    assert result.loc[0, 'bp_pwl_neighbour'] is None
    library.model.evaluate.assert_not_called()
    warning.assert_called_once()
    message = warning.call_args.args[0]
    for detail in ('transit 86052746321597987', 'BP', 'FoV=', 'CCD row=', 'window class=', 'gate='):
        assert detail in message


def test_evaluate_aij_non_nominal_missing_calibration_warns_and_returns_none_by_default(mocker):
    mocker.patch(
        'gaiaxpy.xp_epoch_spectra.forward_model.aij._read_epoch_spectra_rows',
        return_value=pd.DataFrame([_row(rp=False) | {'transit_id': 86052746321597987}])
    )
    warning = mocker.patch(
        'gaiaxpy.xp_epoch_spectra.forward_model.aij._warning'
    )

    library = _library(1.0)
    library.get_calibration_for_epoch_spectrum.return_value = None

    result = evaluate_aij('ignored.csv', {XpType.BP: library})

    warning.assert_called_once()
    message = warning.call_args.args[0]
    assert 'No instrument calibration is available for non-nominal transit' in message
    assert 'Set recover_non_nominal=True' in message

    assert result.loc[0, 'bp_a_ij'] is None
    assert result.loc[0, 'bp_pwl_neighbour'] is None
    library.get_calibration.assert_not_called()
    library.model.evaluate.assert_not_called()


def test_evaluate_aij_recovers_non_nominal_with_corresponding_2d_calibration(mocker):
    mocker.patch(
        'gaiaxpy.xp_epoch_spectra.forward_model.aij._read_epoch_spectra_rows',
        return_value=pd.DataFrame([_row(rp=False) | {'transit_id': 86052746321597987}])
    )
    library = _library(1.0)
    library.get_calibration_for_epoch_spectrum.return_value = None
    recovered_calibration = object()
    library.get_calibration.return_value = recovered_calibration

    result = evaluate_aij(
        'ignored.csv', {XpType.BP: library}, recover_non_nominal=True
    )

    library.get_calibration.assert_called_once()
    selectors = library.get_calibration.call_args.kwargs
    assert selectors == {
        'obmt': 134457416127488000,
        'fov': 0,
        'row': 1,
        'window_class': 1,
        'gate': 0,
    }
    library.model.evaluate.assert_called_once()
    assert library.model.evaluate.call_args.args[0] is recovered_calibration
    np.testing.assert_array_equal(result.loc[0, 'bp_a_ij'], np.full((2, 3), 1.0))


def test_evaluate_aij_uses_exact_non_nominal_calibration_when_available(mocker):
    mocker.patch(
        'gaiaxpy.xp_epoch_spectra.forward_model.aij._read_epoch_spectra_rows',
        return_value=pd.DataFrame([_row(rp=False) | {'transit_id': 86052746321597987}])
    )
    library = _library(1.0)

    evaluate_aij(
        'ignored.csv', {XpType.BP: library}, recover_non_nominal=True
    )

    library.get_calibration_for_epoch_spectrum.assert_called_once()
    library.get_calibration.assert_not_called()


def test_evaluate_aij_does_not_recover_other_missing_calibration_combinations(mocker):
    row = _row(rp=False)
    row['transit_id'] = 86052746321597987
    row['bp_gate'] = 4
    mocker.patch(
        'gaiaxpy.xp_epoch_spectra.forward_model.aij._read_epoch_spectra_rows',
        return_value=pd.DataFrame([row])
    )
    library = _library(1.0)
    library.get_calibration_for_epoch_spectrum.return_value = None

    warning = mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.aij._warning')
    result = evaluate_aij('ignored.csv', {XpType.BP: library}, recover_non_nominal=True)

    assert result.loc[0, 'bp_a_ij'] is None
    assert result.loc[0, 'bp_pwl_neighbour'] is None
    warning.assert_called_once()
    library.get_calibration.assert_not_called()


def test_evaluate_aij_missing_bp_preserves_rp_and_later_transits(mocker):
    first = _row() | {'transit_id': 86052746321597987, 'bp_gate': 4}
    second = _row() | {'transit_id': 86052746321597988, 'bp_gate': 4}
    mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.aij._read_epoch_spectra_rows',
                 return_value=pd.DataFrame([first, second]))
    bp_library = _library(1.0)
    bp_library.get_calibration_for_epoch_spectrum.side_effect = [None, object()]
    rp_library = _library(2.0)
    warning = mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.aij._warning')

    result = evaluate_aij('ignored.csv', {XpType.BP: bp_library, XpType.RP: rp_library})

    assert list(result['transit_id']) == [86052746321597987, 86052746321597988]
    assert result.loc[0, 'bp_a_ij'] is None
    assert result.loc[0, 'bp_pwl_neighbour'] is None
    np.testing.assert_array_equal(result.loc[0, 'rp_a_ij'], np.full((2, 3), 2.0))
    np.testing.assert_array_equal(result.loc[1, 'bp_a_ij'], np.full((2, 3), 1.0))
    np.testing.assert_array_equal(result.loc[1, 'rp_a_ij'], np.full((2, 3), 2.0))
    assert bp_library.model.evaluate.call_count == 1
    assert rp_library.model.evaluate.call_count == 2
    warning.assert_called_once()
