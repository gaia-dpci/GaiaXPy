import builtins
import getpass
import sys
import warnings
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from astropy.table import Table
from requests.exceptions import ConnectionError, HTTPError, Timeout

from gaiaxpy import convert
from gaiaxpy.core.custom_errors import ArchiveAuthenticationError
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.input_reader.archive_reader import ArchiveReader
from gaiaxpy.input_reader.authentication import _can_prompt, verify_login
from gaiaxpy.input_reader.list_reader import IterableReader
from gaiaxpy.input_reader.query_reader import QueryReader
from tests.test_metadata.test_aij_output_metadata import epoch_frame


def reader(release=RELEASES.dr4, user=None, password=None, credentials_file=None, disable_info=True):
    return ArchiveReader(convert, False, user, password, release=release,
                         credentials_file=credentials_file, disable_info=disable_info)


def gaia_client(tap=True, data=True):
    client = Mock()
    client._TapPlus__isLoggedIn = tap
    client._GaiaClass__gaiadata._TapPlus__isLoggedIn = data
    return client


@pytest.fixture
def no_prompt(mocker):
    mocker.patch('gaiaxpy.input_reader.authentication._can_prompt', return_value=False)
    username = mocker.patch('builtins.input', side_effect=AssertionError('Unexpected username prompt'))
    password = mocker.patch('gaiaxpy.input_reader.authentication.getpass.getpass',
                            side_effect=AssertionError('Unexpected password prompt'))
    return username, password


@pytest.fixture
def interactive(mocker):
    mocker.patch('gaiaxpy.input_reader.authentication._can_prompt', return_value=True)
    return mocker.patch('gaiaxpy.input_reader.authentication.getpass.getpass', return_value='example-secret')


@pytest.fixture
def astroquery_mock(mocker):
    module = ModuleType('astroquery.gaia')
    module.GaiaClass = Mock(return_value=gaia_client())
    mocker.patch.dict(sys.modules, {'astroquery.gaia': module})
    return module.GaiaClass


@pytest.mark.parametrize('release', [RELEASES.dr3, RELEASES.dr4])
def test_username_only_prompts_for_password(release, interactive, capsys, mocker):
    username = mocker.patch('builtins.input', side_effect=AssertionError('Unexpected username prompt'))
    client = gaia_client()
    archive = reader(release, user='supplied-user')
    archive._login(client)
    username.assert_not_called()
    interactive.assert_called_once_with('Cosmos password: ')
    client.login.assert_called_once_with(user='supplied-user', password='example-secret')
    assert 'example-secret' not in capsys.readouterr().out
    assert archive.password is None


@pytest.mark.parametrize('release', [RELEASES.dr3, RELEASES.dr4])
def test_explicit_credentials_never_prompt(release, no_prompt):
    client = gaia_client()
    reader(release, 'user', 'secret')._login(client)
    client.login.assert_called_once_with(user='user', password='secret')


@pytest.mark.parametrize('release', [RELEASES.dr3, RELEASES.dr4])
def test_archive_client_uses_public_server_anonymously_without_credentials(release, mocker, astroquery_mock):
    can_prompt = mocker.patch('gaiaxpy.input_reader.authentication._can_prompt',
                              side_effect=AssertionError('Unexpected login prompt'))
    astroquery_mock.return_value = gaia_client(tap=False, data=False)
    client = reader(release)._get_archive_client()
    astroquery_mock.assert_called_once_with(gaia_tap_server='https://gea.esac.esa.int/',
                                            gaia_data_server='https://gea.esac.esa.int/',
                                            show_server_messages=False)
    can_prompt.assert_not_called()
    client.login.assert_not_called()


@pytest.mark.parametrize('release', [RELEASES.dr3, RELEASES.dr4])
def test_noninteractive_missing_password_raises_actionable_error_before_client_creation(release, no_prompt,
                                                                                        astroquery_mock):
    with pytest.raises(ArchiveAuthenticationError, match='Interactive login is unavailable') as error:
        reader(release, user='provided-user')._get_archive_client()
    assert 'credentials_file=' in str(error.value)
    assert 'username and password' in str(error.value)
    astroquery_mock.assert_not_called()


@pytest.mark.parametrize('user,password', [(None, 'secret'), ('', None), ('  ', None), (3, 'secret'),
                                           ('user', ''), ('user', 42)])
def test_invalid_explicit_credentials_fail_before_client_creation(user, password, no_prompt, astroquery_mock):
    with pytest.raises(ValueError):
        reader(user=user, password=password)._get_archive_client()
    astroquery_mock.assert_not_called()


@pytest.mark.parametrize('user,password', [('user', None), (None, 'secret'), ('user', 'secret'), ('', None)])
def test_file_and_explicit_credentials_are_mutually_exclusive(user, password, no_prompt, astroquery_mock):
    with pytest.raises(ValueError, match='cannot be used together'):
        reader(user=user, password=password, credentials_file='missing.txt')._get_archive_client()
    astroquery_mock.assert_not_called()


@pytest.mark.parametrize('release', [RELEASES.dr3, RELEASES.dr4])
def test_credentials_file_with_spaces_is_validated_and_passed_to_astroquery(tmp_path, release, no_prompt):
    path = tmp_path / 'credentials file.txt'
    path.write_text('user\nsecret\n', encoding='utf-8')
    client = gaia_client()
    reader(release, credentials_file=path)._login(client)
    client.login.assert_called_once_with(credentials_file=str(path))


@pytest.mark.parametrize('contents', ['', 'user\n', '\nsecret\n', 'user\n\n', 'user\nsecret\nextra-secret\n'])
def test_malformed_files_fail_before_client_creation_without_exposing_contents(tmp_path, contents, no_prompt,
                                                                               astroquery_mock):
    path = tmp_path / 'credentials.txt'
    path.write_text(contents)
    with pytest.raises(ValueError, match='first line.*second line') as error:
        reader(credentials_file=path)._get_archive_client()
    assert 'extra-secret' not in str(error.value)
    astroquery_mock.assert_not_called()


def test_missing_file_remains_a_file_error(tmp_path, no_prompt, astroquery_mock):
    with pytest.raises(FileNotFoundError):
        reader(credentials_file=tmp_path / 'missing.txt')._get_archive_client()
    astroquery_mock.assert_not_called()


def test_unreadable_file_remains_a_permission_error(tmp_path, mocker, no_prompt, astroquery_mock):
    mocker.patch.object(Path, 'open', side_effect=PermissionError('Cannot read credentials file'))
    with pytest.raises(PermissionError):
        reader(credentials_file=tmp_path / 'credentials.txt')._get_archive_client()
    astroquery_mock.assert_not_called()


def test_non_text_credentials_file_is_rejected(tmp_path, no_prompt, astroquery_mock):
    path = tmp_path / 'credentials.txt'
    path.write_bytes(b'\xff\xfe')
    with pytest.raises(ValueError, match='UTF-8 text'):
        reader(credentials_file=path)._get_archive_client()
    astroquery_mock.assert_not_called()


@pytest.mark.parametrize('error_type', [EOFError, KeyboardInterrupt])
def test_cancelled_prompt_never_creates_client(interactive, astroquery_mock, error_type):
    interactive.side_effect = error_type
    with pytest.raises(ArchiveAuthenticationError, match='cancelled or input was unavailable'):
        reader(user='user')._get_archive_client()
    astroquery_mock.assert_not_called()


def test_empty_password_prompt_answer_does_not_attempt_login(interactive, astroquery_mock):
    interactive.return_value = ' '
    with pytest.raises(ArchiveAuthenticationError, match='no password'):
        reader(user='user')._get_archive_client()
    astroquery_mock.assert_not_called()


def test_password_entry_never_falls_back_to_visible_input(interactive, astroquery_mock):
    def insecure_prompt(*args, **kwargs):
        warnings.warn('Cannot control echo', getpass.GetPassWarning)
        raise AssertionError('Execution must stop before visible fallback')

    interactive.side_effect = insecure_prompt
    with pytest.raises(ArchiveAuthenticationError, match='Hidden password input is unavailable'):
        reader(user='user')._get_archive_client()
    astroquery_mock.assert_not_called()


@pytest.mark.parametrize('tap,data', [(False, False), (True, False), (False, True)])
def test_swallowed_login_failure_stops_both_readers_before_retrieval(astroquery_mock, no_prompt, tap, data):
    client = gaia_client(tap=tap, data=data)
    astroquery_mock.return_value = client
    for archive in [IterableReader([123], convert, False, 'user', 'secret', release=RELEASES.dr4),
                    QueryReader('select source_id from example', convert, False,
                                user='user', password='secret', release=RELEASES.dr4)]:
        with pytest.raises(ArchiveAuthenticationError, match='authentication did not complete') as error:
            archive.read()
        assert 'secret' not in str(error.value)
    client.launch_job_async.assert_not_called()
    client.load_data.assert_not_called()


def test_rejected_file_credentials_do_not_trigger_replacement_prompts(tmp_path, astroquery_mock, no_prompt):
    path = tmp_path / 'credentials.txt'
    path.write_text('user\nwrong-secret\n')
    astroquery_mock.return_value = gaia_client(tap=False, data=False)
    with pytest.raises(ArchiveAuthenticationError) as error:
        reader(credentials_file=path)._get_archive_client()
    assert 'wrong-secret' not in str(error.value)


@pytest.mark.parametrize('status', [401, 403])
def test_raised_authentication_http_errors_are_explained_without_echoing_secrets(status, no_prompt):
    client = gaia_client()
    client.login.side_effect = HTTPError('upstream secret', response=SimpleNamespace(status_code=status))
    with pytest.raises(ArchiveAuthenticationError) as error:
        reader(user='user', password='secret')._login(client)
    assert 'secret' not in str(error.value)
    assert error.value.__suppress_context__


@pytest.mark.parametrize('exception', [ConnectionError('offline'), Timeout('timeout'),
                                       HTTPError('service unavailable', response=SimpleNamespace(status_code=503))])
def test_network_and_raised_service_errors_are_not_relabelled_as_wrong_passwords(exception, no_prompt):
    client = gaia_client()
    client.login.side_effect = exception
    with pytest.raises(type(exception)) as error:
        reader(user='user', password='secret')._login(client)
    assert error.value is exception


@pytest.mark.parametrize('tty', [False, True])
def test_terminal_prompt_detection(monkeypatch, tty):
    monkeypatch.delattr(builtins, 'get_ipython', raising=False)
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: tty))
    assert _can_prompt() is tty


@pytest.mark.parametrize('allow_stdin', [False, True])
def test_notebook_prompt_detection_respects_kernel_input_permission(monkeypatch, allow_stdin):
    shell = SimpleNamespace(kernel=SimpleNamespace(_allow_stdin=allow_stdin))
    monkeypatch.setattr(builtins, 'get_ipython', lambda: shell, raising=False)
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: False))
    assert _can_prompt() is allow_stdin


def test_absent_stdin_does_not_prompt(monkeypatch):
    monkeypatch.delattr(builtins, 'get_ipython', raising=False)
    monkeypatch.setattr(sys, 'stdin', None)
    assert _can_prompt() is False


def test_successful_list_and_query_reads_use_common_login_flow(astroquery_mock, no_prompt, epoch_frame):
    client = astroquery_mock.return_value
    table = Mock()
    table.to_pandas.return_value = epoch_frame
    client.load_data.return_value = {'EPOCH_SPECTRUM_XP-example.csv': [table]}
    client.launch_job_async.return_value.get_results.return_value = Table({'source_id': [123]})
    for archive in [IterableReader([123], 'load_epoch_spectra', False, 'user', 'secret', release=RELEASES.dr4,
                                   retrieval_type='EPOCH_SPECTRUM_XP'),
                    QueryReader('select source_id from example', 'load_epoch_spectra', False,
                                user='user', password='secret', release=RELEASES.dr4,
                                retrieval_type='EPOCH_SPECTRUM_XP')]:
        result, _ = archive.read()
        assert result.source_id.tolist() == [123]
    assert client.login.call_count == 2
    assert client.load_data.call_count == 2
    assert client.launch_job_async.call_count == 1


@pytest.mark.parametrize('data_has_cookie', [False, True])
def test_verification_uses_actual_astroquery_authentication_state(data_has_cookie):
    from astroquery.utils.tap.core import TapPlus

    def service(has_cookie):
        connection = Mock()
        connection.check_launch_response_status.return_value = False
        connection.find_all_headers.return_value = ['SESSION=test; Path=/'] if has_cookie else []
        response = Mock(status=200)
        response.getheaders.return_value = []
        connection.execute_secure.return_value = response
        client = TapPlus(url='https://example.invalid', connhandler=connection)
        # A normal return alone does not prove that the server supplied a session cookie.
        assert client.login(user='user', password='test-secret') is None
        return client

    client = service(True)
    client._GaiaClass__gaiadata = service(data_has_cookie)
    if data_has_cookie:
        verify_login(client, RELEASES.dr4)
    else:
        with pytest.raises(ArchiveAuthenticationError, match='authentication did not complete'):
            verify_login(client, RELEASES.dr4)


@pytest.mark.parametrize('closed_error', [OSError('closed'), ValueError('closed')])
def test_unusable_stdin_does_not_prompt(monkeypatch, closed_error):
    monkeypatch.delattr(builtins, 'get_ipython', raising=False)
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=Mock(side_effect=closed_error)))
    assert _can_prompt() is False


def test_local_file_dataframe_and_loaded_spectra_do_not_enter_authentication(tmp_path, mocker, no_prompt,
                                                                             epoch_frame):
    from gaiaxpy import evaluate_aij, load_epoch_spectra
    import numpy as np

    mocker.patch.object(ArchiveReader, '_get_archive_client', side_effect=AssertionError('Unexpected Archive access'))
    frame = epoch_frame.copy()
    # Empty transits are enough to check local routing without requiring instrument libraries.
    for band in ('bp', 'rp'):
        for field in ('pseudo_wavelength', 'flux', 'flux_error'):
            frame[f'{band}_{field}'] = None
    csv = frame.copy()
    for column in csv:
        csv[column] = [repr(tuple(value.tolist())) if isinstance(value, np.ndarray) else value
                       for value in csv[column]]
    path = tmp_path / 'local.csv'
    csv.to_csv(path, index=False)
    for input_data in (path, frame):
        loaded = load_epoch_spectra(input_data)
        assert len(loaded.transit_keys) == 1
        assert len(evaluate_aij(input_data, {})) == 1
        assert len(evaluate_aij(loaded, {})) == 1
