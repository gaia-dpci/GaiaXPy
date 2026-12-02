from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from gaiaxpy.core.satellite import BANDS
from gaiaxpy.xp_epoch_spectra import evaluate_aij, evaluate_design, load_epoch_spectra
from tests.test_metadata.test_aij_output_metadata import epoch_frame, libraries


@pytest.fixture
def mixed_rows(epoch_frame):
    original = epoch_frame.iloc[0].to_dict()
    rows = []
    for source_id, offset, bands in [(10, 0, []), (123, 0, list(BANDS)), (123, 1, []),
                                     (99, 0, [BANDS.rp]), (123, 2, [])]:
        row = dict(original, source_id=source_id, transit_id=int(original['transit_id']) + offset)
        for band in list(BANDS):
            if band not in bands:
                for field in ('pseudo_wavelength', 'flux', 'flux_error'):
                    row[f'{band}_{field}'] = None
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize('full', [False, True])
def test_loaded_evaluation_preserves_empty_transits_and_original_row_order(mocker, mixed_rows, libraries, full):
    expected = evaluate_aij(mixed_rows, libraries)
    loaded = load_epoch_spectra(mixed_rows)
    keys = tuple(zip(mixed_rows.source_id, mixed_rows.transit_id))
    assert loaded.transit_keys == keys
    assert loaded[10] == []
    assert len(loaded) == 3  # Sources, including one with no available spectra.
    assert sum(len(epochs) for epochs in loaded.values()) == 3
    reader = mocker.patch('gaiaxpy.input_reader.input_reader.InputReader.read',
                          side_effect=AssertionError('Loaded input must remain local.'))
    actual = evaluate_aij(loaded, libraries, full=full)
    pd.testing.assert_frame_equal(actual[expected.columns], expected)
    assert actual.attrs == expected.attrs
    assert len(actual) == len(mixed_rows) == 5
    assert tuple(zip(actual.source_id, actual.transit_id)) == keys
    for row in [0, 2, 4]:
        for column in ['bp_a_ij', 'bp_pwl_neighbour', 'rp_a_ij', 'rp_pwl_neighbour']:
            assert actual.loc[row, column] is None
        if full:
            assert actual.loc[row, 'bp_epoch_spectrum'] is None
            assert actual.loc[row, 'rp_epoch_spectrum'] is None
    reader.assert_not_called()
    design = evaluate_design(actual)
    assert len(design) == len(mixed_rows)
    for row in [0, 2, 4]:
        assert design.loc[row, 'bp_design'] is None
        assert design.loc[row, 'rp_design'] is None
    assert loaded.transit_keys == keys


def test_all_empty_transits_do_not_require_calibration_libraries(mixed_rows, mocker):
    for band in list(BANDS):
        mixed_rows[f'{band}_pseudo_wavelength'] = None
        mixed_rows[f'{band}_flux'] = None
        mixed_rows[f'{band}_flux_error'] = None
    loaded = load_epoch_spectra(mixed_rows)
    expected = evaluate_aij(mixed_rows, {})
    mocker.patch('gaiaxpy.input_reader.input_reader.InputReader.read', side_effect=AssertionError)
    result = evaluate_aij(loaded, {})
    pd.testing.assert_frame_equal(result, expected)
    assert len(result) == 5
    assert result.attrs['gaiaxpy_metadata']['evaluated_bands'] == []


def test_source_selection_preserves_only_selected_empty_and_nonempty_rows(mixed_rows):
    loaded = load_epoch_spectra(mixed_rows, source_ids=[10, 123])
    expected = mixed_rows[mixed_rows.source_id.isin([10, 123])]
    assert set(loaded) == {10, 123}
    assert loaded.transit_keys == tuple(zip(expected.source_id, expected.transit_id))


@pytest.mark.parametrize('copy_method', ['copy', 'deepcopy'])
def test_collection_copies_retain_empty_transits(mixed_rows, libraries, copy_method):
    loaded = load_epoch_spectra(mixed_rows)
    copied = loaded.copy() if copy_method == 'copy' else deepcopy(loaded)
    assert copied.transit_keys == loaded.transit_keys
    pd.testing.assert_frame_equal(evaluate_aij(copied, libraries), evaluate_aij(loaded, libraries))
    copied._record_transit(10, 999)
    assert copied.transit_keys != loaded.transit_keys


def test_removing_a_source_does_not_restore_it_from_bookkeeping(mixed_rows, libraries):
    loaded = load_epoch_spectra(mixed_rows)
    del loaded[123]
    result = evaluate_aij(loaded, libraries)
    assert result.source_id.tolist() == [10, 99]


def test_csv_route_retains_empty_rows(tmp_path, mixed_rows, libraries):
    path = tmp_path / 'empty transits.csv'
    csv = mixed_rows.copy()
    for column in csv:
        csv[column] = [repr(tuple(value.tolist())) if isinstance(value, np.ndarray) else value
                       for value in csv[column]]
    csv.to_csv(path, index=False)
    expected = evaluate_aij(path, libraries)
    loaded = load_epoch_spectra(path)
    actual = evaluate_aij(loaded, libraries)
    pd.testing.assert_frame_equal(actual, expected)
    assert len(actual) == 5


def test_get_transit_finds_spectra_and_empty_transits(mixed_rows):
    loaded = load_epoch_spectra(mixed_rows)
    transit_id = int(mixed_rows.iloc[0].transit_id)
    source_id, spectra = loaded.get_transit(transit_id)
    assert source_id == 123  # First matching non-empty transit
    assert {s.xp.name for s in spectra} == {'BP', 'RP'}
    assert all(s.transit_id == transit_id for s in spectra)
    empty_id = transit_id + 2
    assert loaded.get_transit(empty_id) == (123, [])
    assert loaded.get_transit(-1) is None
    del loaded[123]
    assert loaded.get_transit(empty_id) is None


def test_get_transit_reflects_mapping_changes(mixed_rows):
    loaded = load_epoch_spectra(mixed_rows)
    transit_id = int(mixed_rows.iloc[0].transit_id)
    source_id, spectra = loaded.get_transit(transit_id)
    loaded[source_id].remove(spectra[0])
    assert len(loaded.get_transit(transit_id)[1]) == 1
