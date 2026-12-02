"""Read tables containing externally calibrated sampled spectra.

The CSV reader converts the ``flux`` field to NumPy arrays when
present. FITS and VOTable readers preserve native array
columns, and column selection is applied after reading the table.
"""

from .parse_generic import GenericParser

# Columns that contain arrays (as strings)
array_columns = ['flux']


class ExternalParser(GenericParser):
    """Read externally calibrated sampled spectra into a DataFrame.

    Uses the shared format readers, with array-column defaults for CSV and ECSV.
    """

    def __init__(self, requested_columns=None, additional_columns=None, selector=None, **kwargs):
        """Set the requested output columns and parser options.

        Args:
            requested_columns (list[str] or None): Columns to retain after reading.
                None or an empty list keeps all columns. Defaults to None.
            additional_columns (dict or None): Stored for compatibility with the
                reader interface; this parser does not rename columns from it.
                Defaults to None.
            selector (callable or None): Stored for compatibility; this parser
                does not filter records using a selector. Defaults to None.
            **kwargs: Optional ``address`` and ``port`` values are stored for
                compatibility. They are not used by this parser's readers.
        """
        super().__init__()
        self.additional_columns = dict() if additional_columns is None else additional_columns
        self.requested_columns = requested_columns
        self.selector = selector
        if kwargs:
            self.address = kwargs.get('address', None)
            self.port = kwargs.get('port', None)

    def parse_file(self, file_path, disable_info=False):
        """Read a sampled-spectrum file and retain the requested columns.

        Args:
            file_path (str or pathlib.Path): Filename in a format supported by this
                parser. Supported gzip suffixes are handled by the base parser.
            disable_info (bool): If True, suppress reading-status messages.
                Defaults to False.

        Returns:
            tuple[pandas.DataFrame, str]: Selected data and its underlying
            lowercase extension without a dot.

        Raises:
            KeyError: A requested column is absent from the parsed table.

        Notes:
            File-reading and conversion errors are handled as described by
            :meth:`gaiaxpy.file_parser.parse_generic.GenericParser.parse_file`.
        """
        data, extension = super().parse_file(file_path, disable_info=disable_info)
        if self.requested_columns:
            data = data[self.requested_columns]
        return data, extension

    def _parse_ecsv(self, ecsv_file, _array_columns=None, _matrix_columns=None):
        """Read ECSV sampled spectra, including their header metadata and arrays.

        Arguments follow ``_parse_csv``. Header-declared arrays are read by
        Astropy; ``_array_columns`` also handles string-valued spectrum arrays.
        ``_matrix_columns`` is accepted for compatibility and is not used.
        Return a DataFrame before the selection made by ``parse_file``.
        """
        if _array_columns is None:
            _array_columns = array_columns
        return super()._parse_ecsv(ecsv_file, _array_columns=_array_columns)

    def _parse_csv(self, csv_file, _array_columns=None, _matrix_columns=None):
        """Read an externally calibrated sampled-spectrum table from CSV.

        Args:
            csv_file (str, pathlib.Path or file-like): Input filename or readable
                stream supported by the format reader.
            _array_columns (list[str] or None): Names to convert to NumPy arrays. None uses ```flux``.
            _matrix_columns (list[tuple[str, str]] or None): Accepted for
                compatibility; not used by this method.

        Returns:
            pandas.DataFrame: Table data before the output column selection made
            by ``parse_file``.
        """
        if _array_columns is None:
            _array_columns = array_columns
        return super()._parse_csv(csv_file, _array_columns)

    def _parse_fits(self, fits_file, _array_columns=None, _matrix_columns=None):
        """Read an externally calibrated sampled-spectrum table from FITS.

        Args:
            fits_file (str, pathlib.Path or file-like): Input filename or readable
                stream supported by the format reader.
            _array_columns (list[str] or None): Accepted for compatibility; Astropy reads native array
                columns.
            _matrix_columns (list[tuple[str, str]] or None): Accepted for
                compatibility; not used by this method.

        Returns:
            pandas.DataFrame: Table data before the output column selection made
            by ``parse_file``.
        """
        if _array_columns is None:
            _array_columns = array_columns
        return super()._parse_fits(fits_file, _array_columns=_array_columns)

    def _parse_xml(self, xml_file, _array_columns=None, _matrix_columns=None):
        """Read an externally calibrated sampled-spectrum table from XML/VOTable.

        Args:
            xml_file (str, pathlib.Path or file-like): Input filename or readable
                stream supported by the format reader.
            _array_columns (list[str] or None): Accepted for compatibility; Astropy reads native array
                columns.
            _matrix_columns (list[tuple[str, str]] or None): Accepted for
                compatibility; not used by this method.

        Returns:
            pandas.DataFrame: Table data before the output column selection made
            by ``parse_file``.
        """
        if _array_columns is None:
            _array_columns = array_columns
        return super()._parse_xml(xml_file, _array_columns=_array_columns)
