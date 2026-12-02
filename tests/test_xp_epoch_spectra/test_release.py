import pytest

from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.xp_epoch_spectra import load_epoch_spectra


def test_load_epoch_spectra_rejects_dr3():
    with pytest.raises(ValueError, match='only available for DR4'):
        load_epoch_spectra([1], release=RELEASES.dr3)


def test_epoch_spectra_unknown_solution_id_is_not_overridden_by_dr4(mocker):
    import pandas as pd

    from gaiaxpy.xp_epoch_spectra.spectra.archive_file_loader import _read_epoch_spectra_rows

    parsed = pd.DataFrame({'source_id': [1], 'solution_id': ['unknown'],
                           'bp_n_parameters': [51], 'rp_n_parameters': [55]})
    mocker.patch('gaiaxpy.input_reader.input_reader.DataFrameReader.read', return_value=(parsed, 'csv'))

    with pytest.raises(ValueError, match='do not correspond to a known data release'):
        _read_epoch_spectra_rows(parsed)


def test_epoch_spectra_rejects_locally_detected_dr3(mocker):
    import pandas as pd

    from gaiaxpy.core.generic_variables import release_solution_id
    from gaiaxpy.xp_epoch_spectra.spectra.archive_file_loader import _read_epoch_spectra_rows

    parsed = pd.DataFrame({'source_id': [1], 'solution_id': [release_solution_id[RELEASES.dr3][0]]})
    mocker.patch('gaiaxpy.input_reader.input_reader.DataFrameReader.read', return_value=(parsed, 'csv'))

    with pytest.raises(ValueError, match="selected release is 'dr4'.*identified as 'dr3'"):
        _read_epoch_spectra_rows(parsed)


def test_epoch_spectra_defaults_to_dr4_without_release_columns(mocker):
    import pandas as pd

    from gaiaxpy.xp_epoch_spectra.spectra.archive_file_loader import _read_epoch_spectra_rows

    parsed = pd.DataFrame({'source_id': [1]})
    mocker.patch('gaiaxpy.input_reader.input_reader.DataFrameReader.read', return_value=(parsed, 'csv'))

    result = _read_epoch_spectra_rows(parsed)

    pd.testing.assert_frame_equal(result, parsed)
