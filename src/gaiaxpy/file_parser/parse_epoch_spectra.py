"""Read epoch-spectrum tables with BP and RP sample arrays.

``ARRAY_COLUMNS`` lists the pseudo-wavelength, flux, flux-error and masked-sample
columns for both bands. Text arrays in CSV/ECSV and Parquet inputs are
converted using these defaults; Astropy reads FITS and VOTable arrays.
"""

from gaiaxpy.file_parser.parse_generic import GenericParser

ARRAY_COLUMNS = ["bp_pseudo_wavelength", "bp_flux", "bp_flux_error", "bp_masked_samples",
                 "rp_pseudo_wavelength", "rp_flux", "rp_flux_error", "rp_masked_samples"]


class EpochSpectrumParser(GenericParser):
    """Read epoch-spectrum rows using the shared table readers.

    This parser prepares array-valued columns. Building epoch-spectrum objects
    and handling their observation information take place in
    :mod:`gaiaxpy.xp_epoch_spectra`.
    """

    def __init__(self, requested_columns=None, additional_columns=None, selector=None, **kwargs):
        """Store reader options and the optional column names.

        Args:
            requested_columns (list[str] or None): Stored for compatibility with
                the reader interface. This class does not apply this selection;
                individual reader calls can use ``_usecols``. Defaults to None.
            additional_columns (dict or None): Stored for compatibility; this
                class does not rename columns from this mapping. Defaults to None.
            selector (callable or None): Stored for compatibility; not applied by
                this parser. Defaults to None.
            **kwargs: ``optional_columns`` provides names to include when present
                alongside an explicit ``_usecols`` selection. ``address`` and
                ``port`` are stored when supplied but are not used by these readers.
        """
        super().__init__()
        self.optional_columns = kwargs.get('optional_columns', [])
        self.additional_columns = {} if additional_columns is None else additional_columns
        self.requested_columns = requested_columns
        self.selector = selector

        if kwargs:
            self.address = kwargs.get("address")
            self.port = kwargs.get("port")

    def _parse_ecsv(self, ecsv_file, _array_columns=None, _matrix_columns=None, _usecols=None):
        """Read epoch ECSV rows, retaining the header and converting sample arrays.

        Arguments follow ``_parse_csv``. Header-declared arrays are read by
        Astropy; unspecified array columns default to ``ARRAY_COLUMNS``.
        Return a DataFrame with the requested conversions and column selection.
        """
        if _array_columns is None:
            _array_columns = ARRAY_COLUMNS
        return super()._parse_ecsv(ecsv_file, _array_columns=_array_columns,
                                   _matrix_columns=_matrix_columns, _usecols=_usecols)

    def _parse_csv(self, csv_file, _array_columns=None, _matrix_columns=None, _usecols=None):
        """Read epoch-spectrum rows from CSV.

        Args:
            csv_file (str, pathlib.Path or file-like): Input filename or readable
                stream supported by the format reader.
            _array_columns (list[str] or None): Columns to convert to NumPy arrays. None uses
                ``ARRAY_COLUMNS``; an empty list disables those conversions.
            _matrix_columns (list[tuple[str, str]] or None): Pairs of size-column and packed-value-column names
                for matrix expansion. Defaults to None.
            _usecols (list[str] or None): Explicit column selection. Available
                optional columns are included. None reads all columns.

        Returns:
            pandas.DataFrame: Parsed epoch-spectrum rows.
        """
        if _array_columns is None:
            _array_columns = ARRAY_COLUMNS

        return super()._parse_csv(csv_file, _array_columns=_array_columns, _matrix_columns=_matrix_columns,
                                  _usecols=_usecols)

    def _parse_fits(self, fits_file, _array_columns=None, _matrix_columns=None, _usecols=None):
        """Read epoch-spectrum rows from FITS.

        Args:
            fits_file (str, pathlib.Path or file-like): Input filename or readable
                stream supported by the format reader.
            _array_columns (list[str] or None): Accepted for compatibility; arrays are read directly
                by Astropy.
            _matrix_columns (list[tuple[str, str]] or None): Accepted for compatibility; not used by this method.
            _usecols (list[str] or None): Explicit column selection. Available
                optional columns are included. None reads all columns.

        Returns:
            pandas.DataFrame: Parsed epoch-spectrum rows.
        """
        if _array_columns is None:
            _array_columns = ARRAY_COLUMNS

        return super()._parse_fits(fits_file, _array_columns=_array_columns, _usecols=_usecols)

    def _parse_parquet(self, parquet_file, _array_columns=None, _matrix_columns=None, _usecols=None):
        """Read epoch-spectrum rows from Parquet.

        Args:
            parquet_file (str, pathlib.Path or file-like): Input filename or readable
                stream supported by the format reader.
            _array_columns (list[str] or None): Columns to convert to NumPy arrays. None uses
                ``ARRAY_COLUMNS``; an empty list disables those conversions.
            _matrix_columns (list[tuple[str, str]] or None): Pairs of size-column and packed-value-column names
                for matrix expansion. Defaults to None.
            _usecols (list[str] or None): Explicit column selection. Available
                optional columns are included. None reads all columns.

        Returns:
            pandas.DataFrame: Parsed epoch-spectrum rows.
        """
        if _array_columns is None:
            _array_columns = ARRAY_COLUMNS

        return super()._parse_parquet(parquet_file, _array_columns=_array_columns,
                                      _matrix_columns=_matrix_columns, _usecols=_usecols)

    def _parse_xml(self, xml_file, _array_columns=None, _matrix_columns=None, _usecols=None):
        """Read epoch-spectrum rows from XML/VOTable.

        Args:
            xml_file (str, pathlib.Path or file-like): Input filename or readable
                stream supported by the format reader.
            _array_columns (list[str] or None): Accepted for compatibility; arrays are read directly
                by Astropy.
            _matrix_columns (list[tuple[str, str]] or None): Accepted for compatibility; not used by this method.
            _usecols (list[str] or None): Explicit column selection. Available
                optional columns are included. None reads all columns.

        Returns:
            pandas.DataFrame: Parsed epoch-spectrum rows.
        """
        if _array_columns is None:
            _array_columns = ARRAY_COLUMNS

        return super()._parse_xml(xml_file, _array_columns=_array_columns, _usecols=_usecols)
