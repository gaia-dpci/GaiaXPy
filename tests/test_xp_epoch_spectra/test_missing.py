from pathlib import Path

import numpy as np
import pytest

from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.xp_epoch_spectra import load_epoch_spectra, XpType
from tests.conftest import _row, _write_csv

pytestmark = pytest.mark.epoch


def test_missing_masked_samples_is_none(mocker, tmp_path: Path) -> None:
    mocker.patch('gaiaxpy.input_reader.input_reader.get_release_from_data', return_value=RELEASES.dr4)

    row = _row(source_id=111, transit_id=1, bp_masked_samples=None)
    path = _write_csv(tmp_path / "test.csv", [row])

    result = load_epoch_spectra(path)
    bp = next(e for e in result[111] if e.xp == XpType.BP)

    assert bp.masked_samples is None


def test_row_with_no_photometer_spectra_produces_no_epochs(mocker, tmp_path: Path) -> None:
    mocker.patch('gaiaxpy.input_reader.input_reader.get_release_from_data', return_value=RELEASES.dr4)

    row = _row(source_id=111, transit_id=1, n_bp_samples=None, n_rp_samples=None)
    path = _write_csv(tmp_path / "test.csv", [row])

    result = load_epoch_spectra(path)

    assert result[111] == []


def test_missing_photometer_ignores_scalar_metadata(mocker, tmp_path: Path) -> None:
    mocker.patch('gaiaxpy.input_reader.input_reader.get_release_from_data', return_value=RELEASES.dr4)

    row = _row(source_id=111, transit_id=1, n_bp_samples=None)

    # These values may still be populated in archive output even though there is no BP spectrum.
    row["bp_gate"] = "4"
    row["bp_ac_window_centre"] = "999.0"
    row["bp_ac_ce"] = "123.0"
    row["bp_ac_rate"] = "456.0"

    path = _write_csv(tmp_path / "test.csv", [row])

    result = load_epoch_spectra(path)

    assert {epoch.xp for epoch in result[111]} == {XpType.RP}


@pytest.mark.parametrize(("masked_samples", "expected"),
                         [(None, None), ('(0)', np.array([0])), ('(0, 2)', np.array([0, 2]))])
def test_masked_samples_semantics(mocker, tmp_path: Path, masked_samples, expected) -> None:
    mocker.patch('gaiaxpy.input_reader.input_reader.get_release_from_data', return_value=RELEASES.dr4)

    row = _row(source_id=111, transit_id=1, bp_masked_samples=masked_samples)
    path = _write_csv(tmp_path / "test.csv", [row])

    result = load_epoch_spectra(path)
    bp = next(e for e in result[111] if e.xp == XpType.BP)

    if expected is None:
        assert bp.masked_samples is None
    else:
        np.testing.assert_array_equal(bp.masked_samples, expected)
