from unittest.mock import Mock

import pandas as pd
import pytest

from gaiaxpy import convert
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.server import gaia_server, get_release_for_archive, get_mean_spec_retrieval_type_for_archive
from gaiaxpy.input_reader.archive_reader import ArchiveReader


def _reader(release, user=None, password=None, retrieval_type=None, credentials_file=None):
    return ArchiveReader(convert, False, user, password, release=release,
                         retrieval_type=retrieval_type, credentials_file=credentials_file)


def _authenticated_gaia():
    gaia = Mock()
    gaia._TapPlus__isLoggedIn = True
    gaia._GaiaClass__gaiadata._TapPlus__isLoggedIn = True
    return gaia


def test_dr3_archive_configuration():
    assert _reader(RELEASES.dr3)._get_archive_server() == gaia_server
    assert get_release_for_archive(RELEASES.dr3) == 'Gaia DR3'
    assert get_mean_spec_retrieval_type_for_archive(RELEASES.dr3) == 'XP_CONTINUOUS'
    assert _reader(RELEASES.dr3).retrieval_type == 'XP_CONTINUOUS'


def test_dr4_archive_configuration():
    assert _reader(RELEASES.dr4)._get_archive_server() == gaia_server
    assert get_release_for_archive(RELEASES.dr4) == 'Gaia DR4'
    assert get_mean_spec_retrieval_type_for_archive(RELEASES.dr4) == 'MEAN_SPECTRUM_XP'
    assert _reader(RELEASES.dr4, user='user').retrieval_type == 'MEAN_SPECTRUM_XP'


def test_explicit_retrieval_type_is_preserved():
    reader = _reader(RELEASES.dr4, user='user', retrieval_type='EPOCH_SPECTRUM_XP')
    assert reader.retrieval_type == 'EPOCH_SPECTRUM_XP'


def test_result_key_uses_retrieval_type():
    reader = _reader(RELEASES.dr4, user='user')
    result = {'MEAN_SPECTRUM_XP-Gaia DR4_RC3 4040367411499007616.csv': object()}
    assert reader._get_result_key(result) == next(iter(result))


def test_epoch_result_key_uses_retrieval_type():
    reader = _reader(RELEASES.dr4, user='user', retrieval_type='EPOCH_SPECTRUM_XP')
    result = {'EPOCH_SPECTRUM_XP-Gaia DR4_RC3 4040367411499007616.csv': object()}
    assert reader._get_result_key(result) == next(iter(result))


def test_empty_result_has_no_key():
    assert _reader(RELEASES.dr4, user='user')._get_result_key({}) is None


def test_dr4_username_only_prompts_for_hidden_password(mocker):
    gaia = _authenticated_gaia()
    mocker.patch('gaiaxpy.input_reader.authentication._can_prompt', return_value=True)
    prompt = mocker.patch('gaiaxpy.input_reader.authentication.getpass.getpass', return_value='password')
    _reader(RELEASES.dr4, user='user')._login(gaia)
    prompt.assert_called_once()
    gaia.login.assert_called_once_with(user='user', password='password')


def test_dr4_logs_in_with_credentials():
    gaia = _authenticated_gaia()
    _reader(RELEASES.dr4, 'user', 'password')._login(gaia)
    gaia.login.assert_called_once_with(user='user', password='password')


def test_dr4_logs_in_with_credentials_file(tmp_path):
    path = tmp_path / 'credentials.txt'
    path.write_text('user\npassword\n')
    gaia = _authenticated_gaia()
    _reader(RELEASES.dr4, credentials_file=path)._login(gaia)
    gaia.login.assert_called_once_with(credentials_file=str(path))


@pytest.mark.parametrize('user,password', [('user', None), (None, 'password'), ('user', 'password')])
def test_credentials_file_is_mutually_exclusive_with_user_credentials(user, password):
    gaia = Mock()
    with pytest.raises(ValueError, match='credentials_file cannot be used together'):
        _reader(RELEASES.dr4, user=user, password=password, credentials_file='credentials.txt')._login(gaia)
    gaia.login.assert_not_called()


class _FakeTable:
    def __init__(self, data):
        self._data = data

    def to_pandas(self):
        return pd.DataFrame(self._data)


def test_all_matching_archive_results_are_combined():
    reader = _reader(RELEASES.dr4, user='user', retrieval_type='EPOCH_SPECTRUM_XP')
    result = {
        'EPOCH_SPECTRUM_XP-Gaia DR4_RC3 1.csv': [_FakeTable({'source_id': [1]})],
        'EPOCH_SPECTRUM_XP-Gaia DR4_RC3 2.csv': [_FakeTable({'source_id': [2]})],
    }
    data = reader._get_result_data(result)
    assert data['source_id'].tolist() == [1, 2]
