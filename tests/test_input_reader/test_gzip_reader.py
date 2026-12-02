import gzip
from shutil import copyfileobj

import pandas.testing as pdt
import pytest

from gaiaxpy import convert
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.file_parser.parse_generic import GenericParser, InvalidExtensionError
from gaiaxpy.input_reader.input_reader import InputReader
from tests.files.continuous import (dr3_with_missing_bp_csv_file, dr3_with_missing_bp_ecsv_file,
                                    dr3_with_missing_bp_fits_file, dr3_with_missing_bp_xml_plain_file,
                                    dr3_with_missing_bp_xml_binary_file)

INPUT_FILES = [dr3_with_missing_bp_csv_file, dr3_with_missing_bp_ecsv_file,
               dr3_with_missing_bp_fits_file, dr3_with_missing_bp_xml_plain_file,
               dr3_with_missing_bp_xml_binary_file]


def compress(source, destination):
    with source.open('rb') as input_stream, gzip.open(destination, 'wb') as output_stream:
        copyfileobj(input_stream, output_stream)
    return destination


@pytest.mark.parametrize('source', INPUT_FILES, ids=['csv', 'ecsv', 'fits', 'xml-plain', 'xml-binary'])
@pytest.mark.parametrize('uppercase', [False, True], ids=['lowercase', 'uppercase'])
@pytest.mark.parametrize('as_string', [False, True], ids=['path', 'str'])
def test_gzip_matches_uncompressed(source, uppercase, as_string, tmp_path):
    filename = source.name + '.gz'
    compressed = compress(source, tmp_path / (filename.upper() if uppercase else filename))
    additional_columns = {'measurements': ['bp_n_measurements']}

    def read(path):
        return InputReader(path, convert, truncation=True, input_correction=False,
                           additional_columns=additional_columns, disable_info=True).read()

    expected, expected_extension, expected_release = read(source)
    actual, extension, release = read(str(compressed) if as_string else compressed)
    pdt.assert_frame_equal(actual, expected)
    assert extension == expected_extension == source.suffix.lstrip('.')
    assert release == expected_release == RELEASES.dr3
    assert set(tmp_path.iterdir()) == {compressed}


@pytest.mark.parametrize('source', INPUT_FILES, ids=['csv', 'ecsv', 'fits', 'xml-plain', 'xml-binary'])
def test_gzip_release_mismatch(source, tmp_path):
    compressed = compress(source, tmp_path / (source.name + '.gz'))
    with pytest.raises(ValueError, match="selected release is 'dr4'.*identified as 'dr3'"):
        InputReader(compressed, convert, truncation=False, input_correction=False,
                    release='dr4', disable_info=True).read()


@pytest.mark.parametrize('source', INPUT_FILES[:4], ids=['csv', 'ecsv', 'fits', 'xml'])
def test_gzip_default_output_format(source, tmp_path):
    compressed = compress(source, tmp_path / (source.name + '.gz'))
    convert(compressed, output_path=tmp_path, output_file='converted', disable_info=True,
            input_correction=False)
    assert (tmp_path / ('converted' + source.suffix)).is_file()
    assert not list(tmp_path.glob('converted*.gz'))


def test_unsupported_gzip_format(tmp_path):
    compressed = tmp_path / 'spectra.unknown.gz'
    with gzip.open(compressed, 'wb') as stream:
        stream.write(b'not a supported format')
    with pytest.raises(InvalidExtensionError):
        GenericParser().parse_file(compressed, disable_info=True)


@pytest.mark.parametrize('suffix', ['csv', 'ecsv'])
def test_gzip_epoch_input(suffix, tmp_path, anonymised_dr4_solution_id):
    from tests.conftest import _row, _write_csv

    row = _row()
    row['solution_id'] = 123456789
    source = _write_csv(tmp_path / ('epochs.' + suffix), [row])
    compressed = compress(source, tmp_path / (source.name + '.gz'))

    def read(path):
        return InputReader(path, 'load_epoch_spectra', truncation=False, input_correction=False,
                           release='dr4', disable_info=True).read()

    expected, _, expected_release = read(source)
    actual, extension, release = read(compressed)
    pdt.assert_frame_equal(actual, expected)
    assert extension == suffix
    assert release == expected_release == RELEASES.dr4


@pytest.mark.parametrize('uppercase', [False, True], ids=['lowercase', 'uppercase'])
@pytest.mark.parametrize('as_string', [False, True], ids=['path', 'str'])
def test_gzip_parquet_matches_uncompressed(uppercase, as_string, tmp_path, anonymised_dr4_solution_id):
    from tests.files.continuous import dr4_mean_spectra_parquet_file

    source = dr4_mean_spectra_parquet_file
    name = 'spectra.PARQUET.GZ' if uppercase else 'spectra.parquet.gz'
    compressed = compress(source, tmp_path / name)

    def read(path, release=RELEASES.dr4):
        return InputReader(path, convert, truncation=True, input_correction=False,
                           additional_columns={'measurements': ['bp_n_measurements']},
                           release=release, disable_info=True).read()

    expected, _, expected_release = read(source)
    actual, extension, release = read(str(compressed) if as_string else compressed)
    pdt.assert_frame_equal(actual, expected)
    assert extension == 'parquet'
    assert release == expected_release == RELEASES.dr4
    assert set(tmp_path.iterdir()) == {compressed}
    with pytest.raises(ValueError, match="selected release is 'dr3'.*identified as 'dr4'"):
        read(compressed, release=RELEASES.dr3)


def test_gzip_parquet_default_output_format(tmp_path, anonymised_dr4_solution_id):
    from tests.files.continuous import dr4_mean_spectra_parquet_file

    compressed = compress(dr4_mean_spectra_parquet_file, tmp_path / 'spectra.parquet.gz')
    convert(compressed, output_path=tmp_path, output_file='converted', disable_info=True,
            input_correction=False, release=RELEASES.dr4)
    assert (tmp_path / 'converted.parquet').is_file()
    assert not list(tmp_path.glob('converted*.gz'))
