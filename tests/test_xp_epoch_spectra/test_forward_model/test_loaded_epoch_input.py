import json
from collections import UserDict
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from gaiaxpy.core.output_metadata import OUTPUT_METADATA_KEY
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.xp_epoch_spectra import XpType, evaluate_aij, evaluate_design, load_epoch_spectra
from gaiaxpy.xp_epoch_spectra.spectra.archive_file_loader import _read_epoch_spectra_rows
from gaiaxpy.xp_epoch_spectra.spectra.epoch_spectra import EpochSpectra
from tests.test_metadata.test_aij_output_metadata import epoch_frame, libraries
from tests.test_xp_epoch_spectra.test_forward_model.test_aij import _library


def forbid_reader(mocker):
    return mocker.patch('gaiaxpy.input_reader.input_reader.InputReader.read',
                        side_effect=AssertionError('Loaded/invalid inputs must not contact the Archive.'))


@pytest.mark.parametrize('band', [BANDS.bp, BANDS.rp, None])
@pytest.mark.parametrize('full', [False, True])
def test_load_then_evaluate_matches_dataframe_and_never_rereads(mocker, epoch_frame, libraries, band, full):
    if band:
        other = BANDS.rp if band == BANDS.bp else BANDS.bp
        for column in ('pseudo_wavelength', 'flux', 'flux_error'):
            epoch_frame[f'{other}_{column}'] = None
    expected = evaluate_aij(epoch_frame, libraries)
    loaded = load_epoch_spectra(epoch_frame)
    assert isinstance(loaded, dict)
    assert isinstance(loaded, EpochSpectra)
    original = {key: list(value) for key, value in loaded.items()}
    reader = forbid_reader(mocker)
    actual = evaluate_aij(loaded, libraries, full=full)
    pd.testing.assert_frame_equal(actual[expected.columns], expected)
    assert actual.attrs == expected.attrs
    assert dict(loaded) == original
    assert reader.call_count == 0
    if full:
        for xp in (XpType.BP, XpType.RP):
            epoch = next((e for e in loaded[123] if e.xp == xp), None)
            assert actual.loc[0, f'{xp.name.lower()}_epoch_spectrum'] is epoch
    else:
        assert list(actual.columns) == list(expected.columns)
    design = evaluate_design(actual)
    assert len(design) == len(actual)
    json.dumps(design.attrs[OUTPUT_METADATA_KEY], allow_nan=False)


def test_local_csv_then_loaded_spectra_matches_direct_file(tmp_path, mocker, epoch_frame, libraries):
    path = tmp_path / 'local spectra.csv'
    csv = epoch_frame.copy()
    for column in csv:
        csv[column] = [repr(tuple(value.tolist())) if isinstance(value, np.ndarray) else value
                       for value in csv[column]]
    csv.to_csv(path, index=False)
    expected = evaluate_aij(path, libraries)
    loaded = load_epoch_spectra(path)
    forbid_reader(mocker)
    actual = evaluate_aij(loaded, libraries)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.attrs == expected.attrs


def test_loaded_objects_preserve_observed_ars_and_group_nonadjacent_bands(mocker, epoch_spectrum):
    bp = replace(epoch_spectrum, xp=XpType.BP, obs_ars=31.25)
    rp = replace(epoch_spectrum, xp=XpType.RP, obs_ars=28.5)
    later = replace(bp, transit_id=bp.transit_id + 1)
    loaded = UserDict({np.int64(123): [bp, later, rp], 456: [rp]})
    bp_lib, rp_lib = _library(1.), _library(2.)
    forbid_reader(mocker)
    actual = evaluate_aij(loaded, {XpType.BP: bp_lib, XpType.RP: rp_lib})
    assert list(zip(actual.source_id, actual.transit_id)) == [(123, bp.transit_id),
                                                              (123, later.transit_id), (456, rp.transit_id)]
    assert bp_lib.model.evaluate.call_args_list[0].kwargs['al_ce'] == 1.25
    assert rp_lib.model.evaluate.call_args_list[0].kwargs['al_ce'] == -1.5
    assert actual.loc[1, 'rp_a_ij'] is None
    np.testing.assert_array_equal(actual.loc[0, 'bp_a_ij'], np.full((2, 3), 1.))
    np.testing.assert_array_equal(actual.loc[0, 'rp_a_ij'], np.full((2, 3), 2.))


@pytest.mark.parametrize('loaded', [{}, {123: []}])
@pytest.mark.parametrize('full', [False, True])
def test_empty_loaded_input_is_local(mocker, loaded, full):
    forbid_reader(mocker)
    actual = evaluate_aij(loaded, {}, full=full)
    assert actual.empty
    assert list(actual.columns[:6]) == ['source_id', 'transit_id', 'bp_a_ij', 'bp_pwl_neighbour',
                                        'rp_a_ij', 'rp_pwl_neighbour']
    assert actual.attrs[OUTPUT_METADATA_KEY]['evaluated_bands'] == []


@pytest.mark.parametrize('bad, message', [({'123': []}, 'integer source ID'),
                                          ({True: []}, 'integer source ID'),
                                          ({123: None}, 'list or tuple'),
                                          ({123: [1]}, 'EpochSpectrum objects'),
                                          ({123: ['bad']}, 'EpochSpectrum objects')])
def test_invalid_mappings_fail_before_reader_or_evaluation(mocker, bad, message):
    forbid_reader(mocker)
    evaluate = mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.aij._evaluate_epoch_aij')
    with pytest.raises(TypeError, match=message):
        evaluate_aij(bad, {})
    evaluate.assert_not_called()


def test_duplicate_band_for_transit_is_not_silently_overwritten(mocker, epoch_spectrum):
    forbid_reader(mocker)
    evaluate = mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.aij._evaluate_epoch_aij')
    with pytest.raises(ValueError, match='Duplicate BP spectrum'):
        evaluate_aij({1: [epoch_spectrum], 2: [epoch_spectrum, epoch_spectrum]}, {})
    evaluate.assert_not_called()


@pytest.mark.parametrize('bad', [{123: []}, ['invalid'], [1.5], [True], True, np.bool_(True)])
def test_reader_rejects_invalid_archive_selections_before_reading(mocker, bad):
    reader = mocker.patch('gaiaxpy.xp_epoch_spectra.spectra.archive_file_loader.InputReader')
    with pytest.raises(TypeError):
        _read_epoch_spectra_rows(bad)
    reader.assert_not_called()


@pytest.mark.parametrize('sources', [['9007199254740993', 7], ('9007199254740993', '7')])
def test_epoch_reader_normalises_string_selections(mocker, sources):
    reader = mocker.patch('gaiaxpy.xp_epoch_spectra.spectra.archive_file_loader.InputReader')
    frame = pd.DataFrame({'source_id': [9007199254740993, 7]})
    reader.return_value.read.return_value = (frame, 'csv', 'dr4')
    assert _read_epoch_spectra_rows(sources, disable_info=True) is frame
    assert reader.call_args.args[0] == [9007199254740993, 7]


def test_plain_list_of_epochs_is_not_an_archive_selection(mocker, epoch_spectrum):
    reader = mocker.patch('gaiaxpy.xp_epoch_spectra.spectra.archive_file_loader.InputReader')
    with pytest.raises(TypeError, match='source ID selection must contain only integers'):
        evaluate_aij([epoch_spectrum], {})
    reader.assert_not_called()


def test_collection_display_is_bounded_without_formatting_spectra():
    class CannotDisplay:
        def __repr__(self):
            raise AssertionError('Collection display must not format the spectra.')

    data = EpochSpectra({source: [CannotDisplay()] for source in range(25_000)})
    assert repr(data) == 'EpochSpectra(n_sources=25000, source_ids=[0, 1, 2, ...])'
    assert len(data) == 25_000
    assert data[123] is data.get(123)
    assert repr(EpochSpectra()) == 'EpochSpectra(n_sources=0, source_ids=[])'


def test_ipython_uses_compact_collection_display(epoch_spectrum):
    pretty = pytest.importorskip('IPython.lib.pretty')
    data = EpochSpectra({123: [epoch_spectrum]})
    assert repr(data) == 'EpochSpectra(n_sources=1, source_ids=[123])'
    assert pretty.pretty(data) == repr(data)


def test_large_source_ids_are_preserved(mocker, epoch_spectrum):
    source_id = 8_000_000_000_000_000_001
    forbid_reader(mocker)
    result = evaluate_aij({source_id: [epoch_spectrum]}, {epoch_spectrum.xp: _library(1.)})
    assert int(result.loc[0, 'source_id']) == source_id


def test_avro_loader_returns_collection_accepted_locally(tmp_path, mocker):
    from gaiaxpy.xp_epoch_spectra.spectra import load_epoch_spectra_from_avro
    from tests.test_xp_epoch_spectra.test_spectra.test_avro_loader import _spec, _write_avro

    path = _write_avro(tmp_path / 'epochs.avro', [
        {'sourceId': 123, 'type': BANDS.bp.upper(), 'spec': [_spec(456, wc='TwoD')]},
        {'sourceId': 123, 'type': BANDS.rp.upper(), 'spec': [_spec(456, wc='TwoD')]},
    ])
    loaded = load_epoch_spectra_from_avro(path)
    assert isinstance(loaded, EpochSpectra)
    forbid_reader(mocker)
    result = evaluate_aij(loaded, {XpType.BP: _library(1.), XpType.RP: _library(2.)})
    assert len(result) == 1
    assert result.loc[0, 'transit_id'] == 456
    np.testing.assert_array_equal(result.loc[0, 'bp_a_ij'], np.full((2, 3), 1.))


def test_gbin_loader_keeps_dictionary_access_and_closes_reader(mocker, epoch_spectrum):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from gaiaxpy.xp_epoch_spectra.spectra import load_epoch_spectra_from_gbin

    iterator = Mock()
    iterator.__iter__ = Mock(return_value=iter([SimpleNamespace(sourceId=123)]))
    mocker.patch.dict(sys.modules, {'GbinReader': SimpleNamespace(read_gbin=lambda path: iterator)})
    mocker.patch('gaiaxpy.xp_epoch_spectra.spectra.gbin_loader._convert_transit',
                 return_value=[epoch_spectrum])
    loaded = load_epoch_spectra_from_gbin('local.gbin')
    assert isinstance(loaded, EpochSpectra)
    assert loaded[123] == [epoch_spectrum]
    iterator.close.assert_called_once()
    forbid_reader(mocker)
    result = evaluate_aij(loaded, {epoch_spectrum.xp: _library(1.)})
    assert len(result) == 1
