from pathlib import Path

import numpy as np
import pytest

from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.xp_epoch_spectra import CcdGate, XpType, XpWindowClass, load_epoch_spectra
from tests.conftest import _row, _row_loader, _write_csv
from tests.files.epoch import (ARCHIVE_EPOCH_SPECTRA_FILES, EPOCH_INPUT, EPOCH_SOLUTION, EPOCH_SPECTRA_SOLUTION,
                               SECOND_STELLAR_SOURCE_ID, STELLAR_SOURCE_ID)

pytestmark = pytest.mark.epoch

for private_path in [EPOCH_INPUT, EPOCH_SOLUTION]:
    if not private_path.exists():
        pytest.skip("XP epoch spectra test data are not available", allow_module_level=True)


def _assert_epoch_spectra_match_solution(result, expected_source_ids) -> None:
    with np.load(EPOCH_SPECTRA_SOLUTION, allow_pickle=False) as solution:
        assert set(result) == set(expected_source_ids)

        for source_id in expected_source_ids:
            indices = np.flatnonzero(solution["source_id"] == source_id)
            epochs = result[source_id]

            assert len(epochs) == len(indices)

            for epoch, i in zip(epochs, indices):
                assert epoch.transit_id == solution["transit_id"][i]
                assert epoch.xp.value == solution["xp"][i]
                assert (epoch.window_class.value == solution["window_class"][i])
                assert epoch.gate.value == solution["gate"][i]

                assert type(epoch.pwl) is np.ndarray
                assert type(epoch.flux) is np.ndarray
                assert type(epoch.flux_error) is np.ndarray

                np.testing.assert_allclose(epoch.ac_win_centre, solution["ac_win_centre"][i], rtol=1e-7, atol=0)
                np.testing.assert_allclose(epoch.ac_ce, solution["ac_ce"][i], rtol=1e-7, atol=0)
                np.testing.assert_allclose(epoch.ac_rate, solution["ac_rate"][i], rtol=1e-7, atol=0)
                np.testing.assert_allclose(epoch.obs_ars, solution["obs_ars"][i], rtol=1e-7, atol=0)

                np.testing.assert_allclose(epoch.pwl, solution["pwl"][i], rtol=1e-7, atol=0)
                np.testing.assert_allclose(epoch.flux, solution["flux"][i], rtol=1e-7, atol=0)
                np.testing.assert_allclose(epoch.flux_error, solution["flux_error"][i], rtol=1e-7, atol=0)

                if solution["masked_samples_is_none"][i]:
                    assert epoch.masked_samples is None
                else:
                    length = solution["masked_samples_length"][i]
                    expected_masked_samples = solution["masked_samples"][i, :length]
                    assert type(epoch.masked_samples) is np.ndarray

                    np.testing.assert_array_equal(epoch.masked_samples, expected_masked_samples)


def test_load_epoch_spectra_rejects_explicit_dr3_release():
    with pytest.raises(ValueError, match='only available for DR4'):
        load_epoch_spectra([777], release=RELEASES.dr3)


def test_load_epoch_spectra_rejects_local_data_detected_as_dr3(mocker, tmp_path: Path) -> None:
    # Mock fake case in which the data is detected as DR3
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr3)
    path = _write_csv(tmp_path / "test.csv", [_row_loader(source_id=111, transit_id=1)])

    with pytest.raises(ValueError, match="selected release is 'dr4'.*identified as 'dr3'"):
        load_epoch_spectra(path)


def test_basic_field_mapping(mocker, tmp_path: Path) -> None:
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr4)

    row = _row_loader(source_id=111, transit_id=1, bp_gate="0")
    path = _write_csv(tmp_path / "test.csv", [row])

    result = load_epoch_spectra(path)

    assert list(result.keys()) == [111]
    epochs = {e.xp: e for e in result[111]}
    assert set(epochs) == {XpType.BP, XpType.RP}

    bp = epochs[XpType.BP]
    assert bp.transit_id == 1
    assert bp.window_class == XpWindowClass.ONE_D
    assert bp.gate == CcdGate.GATE05
    assert bp.ac_win_centre == pytest.approx(850.5)
    assert bp.ac_ce == pytest.approx(-0.01)
    assert bp.ac_rate == pytest.approx(0.0)
    np.testing.assert_allclose(bp.pwl, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(bp.flux, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(bp.flux_error, [0.1, 0.1, 0.1])
    assert bp.masked_samples is None

    rp = epochs[XpType.RP]
    assert rp.gate == CcdGate.NONE
    np.testing.assert_allclose(rp.flux, [2.0, 2.0, 2.0])


def test_missing_photometer_is_skipped(mocker, tmp_path: Path) -> None:
    # Real archive rows for a transit with no BP spectrum still populate bp_gate (e.g. '0'),
    # but leave the list-valued bp_* columns empty. This should be treated the same as gbin's
    # bpSpec being None, not as an invalid zero-length spectrum.
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr4)

    row = _row_loader(source_id=222, transit_id=1, n_bp_samples=None)
    path = _write_csv(tmp_path / "test.csv", [row])

    result = load_epoch_spectra(path)

    assert {e.xp for e in result[222]} == {XpType.RP}


def test_present_spectrum_with_missing_flux_raises(mocker, tmp_path: Path) -> None:
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr4)

    row = _row_loader(source_id=222, transit_id=1)
    row["bp_flux"] = None
    path = _write_csv(tmp_path / "test.csv", [row])

    with pytest.raises(ValueError, match="Flux cannot be NaN"):
        load_epoch_spectra(path)


def test_single_element_masked_samples(mocker, tmp_path: Path) -> None:
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr4)

    row = _row_loader(source_id=333, transit_id=1, bp_masked_samples=[1])
    path = _write_csv(tmp_path / "test.csv", [row])

    result = load_epoch_spectra(path)
    bp = next(e for e in result[333] if e.xp == XpType.BP)

    np.testing.assert_array_equal(bp.masked_samples, [1])


def test_multi_element_masked_samples(mocker, tmp_path: Path) -> None:
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr4)

    row = _row_loader(source_id=444, transit_id=1, bp_masked_samples=[0, 2])
    path = _write_csv(tmp_path / "test.csv", [row])

    result = load_epoch_spectra(path)
    bp = next(e for e in result[444] if e.xp == XpType.BP)

    np.testing.assert_array_equal(bp.masked_samples, [0, 2])


def test_multiple_rows_merge_under_same_source(mocker, tmp_path: Path) -> None:
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr4)

    rows = [_row_loader(source_id=555, transit_id=1), _row_loader(source_id=555, transit_id=2)]
    path = _write_csv(tmp_path / "test.csv", rows)

    result = load_epoch_spectra(path)

    assert {e.transit_id for e in result[555]} == {1, 2}


def test_source_ids_filter(mocker, tmp_path: Path) -> None:
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr4)

    rows = [_row_loader(source_id=111, transit_id=1), _row_loader(source_id=222, transit_id=2)]
    path = _write_csv(tmp_path / "test.csv", rows)

    result = load_epoch_spectra(path, source_ids=[111])

    assert list(result.keys()) == [111]


def test_source_ids_filter_returns_empty_dict_for_unknown_source(mocker, tmp_path: Path) -> None:
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr4)

    rows = [_row_loader(source_id=111, transit_id=1), _row_loader(source_id=222, transit_id=2)]
    path = _write_csv(tmp_path / "test.csv", rows)

    result = load_epoch_spectra(path, source_ids=999)

    assert result == {}


@pytest.mark.parametrize("input_file", ARCHIVE_EPOCH_SPECTRA_FILES,
                         ids=["csv", "ecsv", "fits", "xml-plain", "xml-binary", "parquet"])
@pytest.mark.parametrize(("source_ids", "expected_source_ids"), [(None, [STELLAR_SOURCE_ID, SECOND_STELLAR_SOURCE_ID]),
                                                                 (STELLAR_SOURCE_ID, [STELLAR_SOURCE_ID]),
                                                                 ([STELLAR_SOURCE_ID, SECOND_STELLAR_SOURCE_ID],
                                                                  [STELLAR_SOURCE_ID, SECOND_STELLAR_SOURCE_ID])],
                         ids=["all-sources", "single-source", "source-list"])
def test_load_epoch_spectra_matches_reference_solution(input_file, source_ids,
                                                       expected_source_ids, anonymised_dr4_solution_id) -> None:
    result = load_epoch_spectra(input_file, source_ids=source_ids)

    _assert_epoch_spectra_match_solution(result, expected_source_ids)


def test_present_spectrum_with_missing_flux_error_raises(mocker, tmp_path: Path) -> None:
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr4)

    row = _row_loader(source_id=222, transit_id=1)
    row["bp_flux_error"] = None
    path = _write_csv(tmp_path / "test.csv", [row])

    with pytest.raises(ValueError, match=r"flux_error must be a 1D array"):
        load_epoch_spectra(path)


def test_archive_datalink_string_arrays_are_normalised_by_input_reader(mocker) -> None:
    """DataLink tuple-like strings are normalised before reaching the epoch loader."""
    import pandas as pd

    row = _row(source_id=777, transit_id=1)
    data = pd.DataFrame([row])
    mocker.patch("gaiaxpy.input_reader.input_reader.IterableReader.read", return_value=(data, None))
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr4)

    result = load_epoch_spectra([777], username="user")
    epochs = {epoch.xp: epoch for epoch in result[777]}

    np.testing.assert_allclose(epochs[XpType.BP].pwl, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(epochs[XpType.BP].flux, [10.0, 20.0, 30.0])
    np.testing.assert_allclose(epochs[XpType.BP].flux_error, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(epochs[XpType.RP].pwl, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(epochs[XpType.RP].flux, [10.0, 20.0, 30.0])
    np.testing.assert_allclose(epochs[XpType.RP].flux_error, [0.1, 0.2, 0.3])


def test_archive_datalink_row_with_no_photometers_is_ignored(mocker) -> None:
    """A DataLink transit with both BP and RP arrays missing must not create spectra."""
    import pandas as pd

    empty_row = _row(source_id=777, transit_id=1, n_bp_samples=None, n_rp_samples=None)
    for prefix in ("bp", "rp"):
        for field in ("pseudo_wavelength", "flux", "flux_error", "masked_samples"):
            empty_row[f"{prefix}_{field}"] = np.nan

    populated_row = _row(source_id=777, transit_id=2)
    data = pd.DataFrame([empty_row, populated_row])
    mocker.patch("gaiaxpy.input_reader.input_reader.IterableReader.read", return_value=(data, None))
    mocker.patch("gaiaxpy.input_reader.input_reader.get_release_from_data", return_value=RELEASES.dr4)

    result = load_epoch_spectra([777], username="user")

    assert len(result[777]) == 2
    assert {epoch.transit_id for epoch in result[777]} == {2}
    assert {epoch.xp for epoch in result[777]} == {XpType.BP, XpType.RP}
