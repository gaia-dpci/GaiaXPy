from pathlib import Path
from typing import Any

import fastavro
import numpy as np
import pytest

from gaiaxpy.xp_epoch_spectra import CcdGate, XpType, XpWindowClass
from gaiaxpy.xp_epoch_spectra.spectra import load_epoch_spectra_from_avro

# Minimal schema covering exactly the fields load_epoch_spectra_from_avro reads, confirmed against
# a real SourceCcdSpectra.avro file's writer schema (see gaiaxpy.xp_epoch_spectra.spectra.avro_loader).
SCHEMA = fastavro.parse_schema(
    {
        'type': 'record',
        'name': 'TestSourceCcdSpectra',
        'fields': [
            {'name': 'sourceId', 'type': 'long'},
            {'name': 'type', 'type': {'type': 'enum', 'name': 'XpType', 'symbols': ['BP', 'RP']}},
            {
                'name': 'spec',
                'type': [
                    'null',
                    {
                        'type': 'array',
                        'items': {
                            'type': 'record',
                            'name': 'CcdSpectrum',
                            'fields': [
                                {'name': 'transitId', 'type': 'long'},
                                {'name': 'acCentringError', 'type': 'double'},
                                {'name': 'acRate', 'type': 'double'},
                                {'name': 'wc',
                                 'type': {'type': 'enum', 'name': 'WindowClass', 'symbols': ['TwoD', 'OneD']}},
                                {
                                    'name': 'obsArs',
                                    'type': {
                                        'type': 'record',
                                        'name': 'DoubleValue',
                                        'fields': [{'name': 'uncertainty', 'type': 'double'},
                                                   {'name': 'value', 'type': 'double'}],
                                    },
                                },
                                {
                                    'name': 'refPos',
                                    'type': {
                                        'type': 'record',
                                        'name': 'RefPos',
                                        'fields': [
                                            {'name': 'values', 'type': {'type': 'array', 'items': 'double'}},
                                            {'name': 'errors', 'type': {'type': 'array', 'items': 'double'}},
                                        ],
                                    },
                                },
                                {'name': 'values', 'type': {'type': 'array', 'items': 'double'}},
                                {'name': 'errors', 'type': {'type': 'array', 'items': 'double'}},
                                {
                                    'name': 'acq',
                                    'type': {
                                        'type': 'record',
                                        'name': 'Acq',
                                        'fields': [
                                            {
                                                'name': 'window',
                                                'type': {
                                                    'type': 'record',
                                                    'name': 'Window',
                                                    'fields': [{'name': 'acWinCen', 'type': 'double'}],
                                                },
                                            },
                                            {
                                                'name': 'gate',
                                                'type': {
                                                    'type': 'record',
                                                    'name': 'GateInfo',
                                                    'fields': [
                                                        {
                                                            'name': 'gate',
                                                            'type': {
                                                                'type': 'enum',
                                                                'name': 'Gate',
                                                                'symbols': ['None', 'Gate05', 'Gate07', 'Gate09',
                                                                            'Gate11'],
                                                            },
                                                        }
                                                    ],
                                                },
                                            },
                                        ],
                                    },
                                },
                            ],
                        },
                    },
                ],
                'default': None,
            },
            {
                'name': 'masks',
                'type': [
                    'null',
                    {
                        'type': 'array',
                        'items': {
                            'type': 'record',
                            'name': 'Mask',
                            'fields': [
                                {'name': 'transitId', 'type': 'long'},
                                {'name': 'maskedSamples', 'type': {'type': 'array', 'items': 'int'}},
                            ],
                        },
                    },
                ],
                'default': None,
            },
        ],
    }
)


def _spec(transit_id: int, n_samples: int = 5, gate: str = 'None', wc: str = 'OneD') -> dict[str, Any]:
    return {
        'transitId': transit_id,
        'acCentringError': 0.01,
        'acRate': 0.0,
        'wc': wc,
        'obsArs': {'uncertainty': 0.001, 'value': 30.0},
        'refPos': {'values': list(np.arange(n_samples, dtype=float)), 'errors': [0.0] * n_samples},
        'values': list(np.ones(n_samples)),
        'errors': list(np.full(n_samples, 0.1)),
        'acq': {'window': {'acWinCen': 0.1}, 'gate': {'gate': gate}}
    }


def _write_avro(path: Path, records: list[dict[str, Any]]) -> Path:
    with open(path, 'wb') as f:
        fastavro.writer(f, SCHEMA, records)
    return path


def test_basic_field_mapping(tmp_path: Path) -> None:
    records = [{'sourceId': 111, 'type': 'BP', 'spec': [_spec(transit_id=1, gate='Gate05', wc='TwoD')]}]
    path = _write_avro(tmp_path / 'test.avro', records)

    result = load_epoch_spectra_from_avro(path)

    assert list(result.keys()) == [111]
    epochs = result[111]
    assert len(epochs) == 1
    epoch = epochs[0]
    assert epoch.transit_id == 1
    assert epoch.xp == XpType.BP
    assert epoch.window_class == XpWindowClass.TWO_D
    assert epoch.gate == CcdGate.GATE05
    assert epoch.ac_win_centre == pytest.approx(0.1)
    assert epoch.ac_ce == pytest.approx(0.01)
    assert epoch.ac_rate == pytest.approx(0.0)
    assert epoch.obs_ars == pytest.approx(30.0)
    np.testing.assert_allclose(epoch.pwl, np.arange(5.0))
    np.testing.assert_allclose(epoch.flux, np.ones(5))
    np.testing.assert_allclose(epoch.flux_error, np.full(5, 0.1))
    assert epoch.masked_samples is None


def test_masks_are_joined_by_transit_id(tmp_path: Path) -> None:
    records = [{'sourceId': 222,
                'type': 'RP',
                'spec': [_spec(transit_id=1), _spec(transit_id=2)],
                'masks': [{'transitId': 1, 'maskedSamples': [0, 2]}]}]
    path = _write_avro(tmp_path / 'test.avro', records)

    result = load_epoch_spectra_from_avro(path)
    epochs = {e.transit_id: e for e in result[222]}

    np.testing.assert_array_equal(epochs[1].masked_samples, [0, 2])
    assert epochs[2].masked_samples is None


def test_no_masks_field_at_all(tmp_path: Path) -> None:
    # Some exports of this avro type omit the 'masks' field entirely.
    records = [{'sourceId': 333, 'type': 'BP', 'spec': [_spec(transit_id=1)]}]
    path = _write_avro(tmp_path / 'test.avro', records)

    result = load_epoch_spectra_from_avro(path)

    assert result[333][0].masked_samples is None


def test_multiple_top_level_records_merge_under_same_source(tmp_path: Path) -> None:
    records = [
        {'sourceId': 444, 'type': 'BP', 'spec': [_spec(transit_id=1)]},
        {'sourceId': 444, 'type': 'RP', 'spec': [_spec(transit_id=1)]}
    ]
    path = _write_avro(tmp_path / 'test.avro', records)

    result = load_epoch_spectra_from_avro(path)

    assert {e.xp for e in result[444]} == {XpType.BP, XpType.RP}


def test_source_ids_filter(tmp_path: Path) -> None:
    records = [
        {'sourceId': 111, 'type': 'BP', 'spec': [_spec(transit_id=1)]},
        {'sourceId': 222, 'type': 'BP', 'spec': [_spec(transit_id=2)]}
    ]
    path = _write_avro(tmp_path / 'test.avro', records)

    result = load_epoch_spectra_from_avro(path, source_ids=[111])

    assert list(result.keys()) == [111]
