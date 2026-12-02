"""Choose an input reader, check the data release and apply input corrections."""

from os.path import isfile
from pathlib import Path

import numpy as np
import pandas as pd

from .dataframe_reader import DataFrameReader
from .file_reader import FileParserSelector
from .hdfs_reader import HDFSReader
from .input_correction import prepare_corrections, correct_coefficients
from .list_reader import IterableReader
from .local_file_reader import LocalFileReader
from .normalisation import normalise_input_data
from .query_reader import QueryReader
from .utils import read_correction_file, get_correction_file_path
from .zip_reader import ZipReader
from ..core.custom_errors import InvalidReleaseError
from ..core.generic_functions import get_function_name
from ..core.generic_variables import RELEASES, NON_ARCHIVE_FUNCTIONS
from ..core.release_resolution import is_release_redundant, get_release_from_data
from ..core.satellite import BANDS

default_extension = 'csv'


class InputReader:
    """Input reading class for a GaiaXPy operation.

    Reading is deferred until :meth:`read` is called. Column requirements and file
    parsers depend on the requested operation. Archive inputs require an explicit
    release; local data are checked against any release supplied by the caller.
    """

    def __init__(self, content, function, truncation, input_correction, additional_columns=None, selector=None,
                 disable_info=False, user=None, password=None, release=None, retrieval_type=None,
                 data_release=None, result_key=None, archive_server=None, credentials_file=None):
        """Store the input and options used by :meth:`read`.

        Args:
            content (str, pathlib.Path, pandas.DataFrame, pandas.Series, list or tuple): Local
                filename, DataFrame, single spectrum row as a Series, ADQL query
                beginning with SELECT, or source IDs.
                Local ZIP downloads are also accepted. Supported input types depend
                on the operation.
            function (str or callable): GaiaXPy operation that will use the data.
            truncation (bool): Whether subsequent calculations use the recommended
                number of basis functions for each source and photometer. When True,
                this reader includes bp_n_relevant_bases and rp_n_relevant_bases.
                When False, calculations use all available basis functions.
            input_correction (bool): Apply the input coefficient correction to DR4
                data after reading. This correction does not apply to DR3 data and
                therefore, this data are returned without this correction.
            additional_columns (dict or None): Extra columns to retain, keyed by
                output name. File mappings specify the input field or nested path.
            selector (object or None): Selection passed to the file parser. DataFrame
                and Archive readers reject a non-None selector.
            disable_info (bool): Suppress routine reading messages. Authentication
                prompts, warnings and errors may still appear.
            user (str or None): Cosmos username for Archive access.
            password (str or None): Cosmos password. Requires a username.
            release (str or None): Gaia release, such as 'dr3' or 'dr4'. Required for
                ADQL queries and source ID selections.
            retrieval_type (str or None): Override the Archive data product.
            data_release (str or None): Override the Archive data-release label.
            result_key (str or None): Fallback text for locating DataLink results
                when no key starts with the retrieval type.
            archive_server (str or None): Override the Archive server URL.
            credentials_file (str or pathlib.Path or None): UTF-8 file containing
                the Cosmos username and password on separate lines. Cannot be
                combined with user or password.

        Raises:
            ValueError: additional_columns is not a dictionary.
            TypeError: input_correction is not a bool.

        Notes:
            File access, Archive login and data validation happen during read().
            ``applied_correction_files`` records files used by the input correction.
        """
        if additional_columns is None:
            additional_columns = dict()
        self.additional_columns = additional_columns
        if not isinstance(self.additional_columns, dict):
            raise ValueError(f'Additional columns is {type(self.additional_columns).__name__}.')
        self.selector = selector if selector is None else selector
        self.content = content
        self.function = function
        self.truncation = truncation
        if not isinstance(input_correction, bool):
            raise TypeError(f'input_correction should be a bool, not {type(input_correction).__name__}.')
        self.input_correction = input_correction
        self.disable_info = disable_info
        self.user = user
        self.password = password
        self.credentials_file = credentials_file
        self.release = release
        self.retrieval_type = retrieval_type
        self.data_release = data_release
        self.result_key = result_key
        self.archive_server = archive_server
        self.applied_correction_files = []

    def correct_data(self, parsed_data):
        """Apply the requested DR4 coefficient correction and record its file.
        This correction does not apply to DR3 data.

        Args:
            parsed_data (pandas.DataFrame): Normalised input containing BP and RP
                coefficient columns when DR4 correction is enabled.

        Returns:
            pandas.DataFrame: A copy with corrected coefficient arrays for DR4, or
            the original DataFrame when correction is disabled or the release is DR3.
            Missing coefficient arrays remain missing.

        Raises:
            InvalidReleaseError: Correction is enabled for an unsupported release.

        Notes:
            The correction-file record is reset on each call. Covariance and other
            columns are retained without modification.
        """
        self.applied_correction_files = []
        if not self.input_correction:
            return parsed_data

        release = self.release

        if release == RELEASES.dr3:
            return parsed_data

        if release != RELEASES.dr4:
            raise InvalidReleaseError(release)

        corrections_by_band = self._prepare_corrections()
        corrected_data = parsed_data.copy()

        for xp in BANDS:
            column = f'{xp}_coefficients'
            corrected_data[column] = [self._correct_coefficients(
                coeff, corrections_by_band[xp], xp) for coeff in parsed_data[column]]

        if any(isinstance(coeff, np.ndarray) for xp in BANDS for coeff in parsed_data[f'{xp}_coefficients']):
            self.applied_correction_files.append(get_correction_file_path())
        return corrected_data

    @staticmethod
    def _prepare_corrections():
        """Read and group the bundled DR4 coefficient corrections by photometer."""
        return prepare_corrections(read_correction_file())

    @staticmethod
    def _correct_coefficients(coeff, corrections, xp):
        """Return corrected coefficients for one photometer, preserving missing data."""
        return correct_coefficients(coeff, corrections, xp)

    def read(self):
        """Read the input, normalise array fields and check the data release.

        Returns:
            tuple[pandas.DataFrame, str, str or None]: Parsed data, underlying input
            extension without a dot, and resolved release. DataFrame and Archive
            inputs use 'csv' as the default output extension. The release may be
            None for operations that do not need it.

        Raises:
            FileNotFoundError: A filename does not identify an existing file.
            ValueError: The input type is unsupported, an Archive release is
                missing, or the detected and requested releases disagree.

        Notes:
            The selected reader may also raise errors for unsupported formats,
            missing columns, invalid data or Archive access. The resolved release
            is stored on this reader before the requested correction is applied.
        """
        content = self.content
        function = self.function
        truncation = self.truncation
        disable_info = self.disable_info
        additional_columns = self.additional_columns
        selector = self.selector
        release = self.release
        function_name = get_function_name(function)
        if function_name in NON_ARCHIVE_FUNCTIONS:
            is_query = (isinstance(content, str) and not isfile(content)
                        and content.lstrip().lower().startswith('select'))
            if isinstance(content, (list, tuple)) or is_query:
                raise ValueError(f"Function '{function_name}' does not support Archive inputs.")
        # Input data directly provided by the user
        if isinstance(content, pd.Series):
            content = pd.DataFrame([content.tolist()], columns=content.index)
        if isinstance(content, pd.DataFrame):
            reader = DataFrameReader(content, function, truncation, additional_columns=additional_columns,
                                     selector=selector, disable_info=disable_info)
        elif isinstance(content, Path) or isinstance(content, str):
            if isfile(content):
                parser = FileParserSelector(function)
                if Path(content).suffix.lower() == '.zip':
                    reader = ZipReader(parser, content, truncation, additional_columns=additional_columns,
                                       selector=selector, disable_info=disable_info)
                else:
                    reader = LocalFileReader(parser, content, truncation, additional_columns=additional_columns,
                                             selector=selector, disable_info=disable_info)
            elif isinstance(content, str) and content.lstrip().lower().startswith('select'):
                release = InputReader._require_archive_release(release)
                reader = QueryReader(content, function, truncation, user=self.user, password=self.password,
                                     credentials_file=self.credentials_file,
                                     additional_columns=additional_columns, selector=selector,
                                     disable_info=disable_info, release=release, retrieval_type=self.retrieval_type,
                                     data_release=self.data_release, result_key=self.result_key,
                                     archive_server=self.archive_server)
            else:
                raise FileNotFoundError(f'File {content} does not exist')
        # Actual input data got from the Archive
        elif isinstance(content, (list, tuple)):
            release = InputReader._require_archive_release(release)
            reader = IterableReader(content, function, truncation, user=self.user, password=self.password,
                                    credentials_file=self.credentials_file,
                                    additional_columns=additional_columns, selector=selector, disable_info=disable_info,
                                    release=release, retrieval_type=self.retrieval_type,
                                    data_release=self.data_release, result_key=self.result_key,
                                    archive_server=self.archive_server)
        elif isinstance(content, str) and content.lower().startswith('hdfs://'):
            parser = FileParserSelector(function)
            reader = HDFSReader(parser, content, truncation, additional_columns=additional_columns, selector=selector,
                                disable_info=disable_info)
        else:
            raise ValueError(f'The input provided does not match any of the expected input types. The input type is'
                             f' {type(content).__name__}.')
        parsed_data, extension = reader.read()
        parsed_data = normalise_input_data(parsed_data, function)
        self.release = self.check_releases_match(parsed_data)
        parsed_data = self.correct_data(parsed_data)
        extension = default_extension if extension is None else extension
        return parsed_data, extension, self.release

    @staticmethod
    def _require_archive_release(release) -> str:
        """Require an explicit release for an Archive query or source ID selection.

        This checks that a value was supplied; it does not validate the release label.
        """
        if release is None:
            raise ValueError("The 'release' parameter must be specified when querying the Gaia Archive "
                             "or providing a list/tuple of source IDs. Use 'dr3' or 'dr4'.")
        return release

    def check_releases_match(self, parsed_data):
        """Resolve the release and compare it with the caller's selection.

        Args:
            parsed_data (pandas.DataFrame): Input used by the release-detection rules
                for the selected operation.

        Returns:
            str or None: Detected release, or the supplied release when detection
            cannot determine one. None is allowed when the operation does not
            require a release.

        Raises:
            ValueError: A required release cannot be determined, or the detected
                release differs from the supplied release.
        """
        detected_release = get_release_from_data(parsed_data, self.function)
        if detected_release is None:
            if is_release_redundant(self.function):
                return self.release
            if self.release:
                return self.release
            raise ValueError("The release could not be determined from the input data. Please provide the "
                             "'release' parameter ('dr3' or 'dr4').")
        if not self.release:
            return detected_release
        if detected_release != self.release:
            raise ValueError(f"The selected release is '{self.release}', but the input data "
                             f"were identified as '{detected_release}'.")
        return detected_release
