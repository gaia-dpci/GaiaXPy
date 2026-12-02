import numpy as np
import pandas as pd
import pytest

from gaiaxpy.core.satellite import BANDS
from gaiaxpy.xp_epoch_spectra import evaluate_aij, load_epoch_spectra
from tests.test_metadata.test_aij_output_metadata import epoch_frame, libraries
from tests.test_xp_epoch_spectra.test_forward_model.test_empty_epoch_transits import mixed_rows


@pytest.mark.parametrize('remove_missing', [False, True])
def test_filter_retains_one_band_and_preserves_order_and_matrix_values(mixed_rows, libraries, remove_missing):
    loaded = load_epoch_spectra(mixed_rows, remove_missing=remove_missing)
    expected_rows = mixed_rows.iloc[[1, 3]].reset_index(drop=True) if remove_missing else mixed_rows
    assert loaded.transit_keys == tuple(zip(expected_rows.source_id, expected_rows.transit_id))
    assert set(loaded) == ({123, 99} if remove_missing else {10, 123, 99})
    actual = evaluate_aij(loaded, libraries)
    expected = evaluate_aij(expected_rows, libraries)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.attrs == expected.attrs
    assert actual.loc[actual.source_id == 99, 'bp_a_ij'].iloc[0] is None
    assert actual.loc[actual.source_id == 99, 'rp_a_ij'].iloc[0] is not None


@pytest.mark.parametrize('band', list(BANDS))
def test_filter_retains_transit_with_only_one_available_band(epoch_frame, band):
    other = next(value for value in BANDS if value != band)
    for field in ('pseudo_wavelength', 'flux', 'flux_error'):
        epoch_frame[f'{other}_{field}'] = None
    loaded = load_epoch_spectra(epoch_frame, remove_missing=True)
    assert len(loaded.transit_keys) == 1
    assert len(loaded[123]) == 1
    assert loaded[123][0].xp.name.lower() == band


@pytest.mark.parametrize('remove_missing', [False, True])
def test_all_empty_sources_and_source_selection(mixed_rows, remove_missing):
    loaded = load_epoch_spectra(mixed_rows, source_ids=10, remove_missing=remove_missing)
    assert dict(loaded) == ({} if remove_missing else {10: []})
    assert len(loaded.transit_keys) == (0 if remove_missing else 1)
    loaded = load_epoch_spectra(mixed_rows, source_ids=[10, 99], remove_missing=remove_missing)
    assert set(loaded) == ({99} if remove_missing else {10, 99})


def test_default_is_equivalent_to_remove_missing_false(mixed_rows):
    default = load_epoch_spectra(mixed_rows)
    explicit = load_epoch_spectra(mixed_rows, remove_missing=False)
    assert set(default) == set(explicit)
    assert default.transit_keys == explicit.transit_keys
    assert len(default.transit_keys) == len(mixed_rows)


@pytest.mark.parametrize('remove_missing', [False, True])
def test_csv_and_dataframe_filter_identically(tmp_path, mixed_rows, libraries, remove_missing):
    csv = mixed_rows.copy()
    for column in csv:
        csv[column] = [repr(tuple(value.tolist())) if isinstance(value, np.ndarray) else value
                       for value in csv[column]]
    path = tmp_path / 'missing epochs.csv'
    csv.to_csv(path, index=False)
    from_file = load_epoch_spectra(path, remove_missing=remove_missing)
    from_frame = load_epoch_spectra(mixed_rows, remove_missing=remove_missing)
    assert from_file.transit_keys == from_frame.transit_keys
    pd.testing.assert_frame_equal(evaluate_aij(from_file, libraries), evaluate_aij(from_frame, libraries))


@pytest.mark.parametrize('remove_missing', [False, True])
def test_archive_input_uses_same_filter_after_reading(mocker, mixed_rows, remove_missing):
    read = mocker.patch('gaiaxpy.xp_epoch_spectra.spectra.archive_file_loader._read_epoch_spectra_rows',
                        return_value=mixed_rows)
    loaded = load_epoch_spectra([10, 123, 99], username='example', remove_missing=remove_missing)
    assert len(loaded.transit_keys) == (2 if remove_missing else 5)
    assert read.call_args.kwargs['username'] == 'example'
    assert 'remove_missing' not in read.call_args.kwargs


@pytest.mark.parametrize('invalid', [None, 'false', 0, 1, [], np.array([True])])
def test_invalid_filter_argument_fails_before_reading(mocker, invalid):
    read = mocker.patch('gaiaxpy.xp_epoch_spectra.spectra.archive_file_loader._read_epoch_spectra_rows')
    with pytest.raises(TypeError, match='remove_missing must be a boolean'):
        load_epoch_spectra('not read.csv', remove_missing=invalid)
    read.assert_not_called()


def test_numpy_boolean_is_supported(mixed_rows):
    loaded = load_epoch_spectra(mixed_rows, remove_missing=np.bool_(True))
    assert len(loaded.transit_keys) == 2


def test_filter_does_not_hide_invalid_present_spectrum(epoch_frame):
    epoch_frame['bp_flux'] = None
    with pytest.raises(ValueError, match='Flux cannot be'):
        load_epoch_spectra(epoch_frame, remove_missing=True)
