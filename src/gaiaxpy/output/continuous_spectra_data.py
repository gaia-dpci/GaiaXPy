"""Save simulated continuous-spectrum coefficients and error columns."""

import numpy as np
from numpy import ndarray

from gaiaxpy.core.generic_functions import standardise_extension
from gaiaxpy.core.generic_variables import VALID_EXTENSIONS
from gaiaxpy.core.output_metadata import OUTPUT_METADATA_KEY
from gaiaxpy.input_reader.required_columns import CORR_INPUT_COLUMNS
from gaiaxpy.output.metadata import (FITS_METADATA_KEY, encode_output_metadata, escape_xml_metadata,
                                     save_csv_metadata)
from gaiaxpy.output.output_data import OutputData
from gaiaxpy.output.utils import _array_to_standard, _load_header_dict, _prepare_output_path


class ContinuousSpectraData(OutputData):
    """Write simulator results in the six supported output formats.

    Coefficient and error arrays are already computed before this writer is
    created. SIM_CORR_OUTPUT_COLUMNS identifies the columns saved as arrays. CSV
    uses a metadata companion; other formats embed the GaiaXPy metadata.
    """
    SIM_CORR_OUTPUT_COLUMNS = CORR_INPUT_COLUMNS + ['bp_coefficients', 'rp_coefficients']

    def __init__(self, data):
        """Copy the simulator result table and its DataFrame attrs.

        Args:
            data (pandas.DataFrame): Simulator output with source_id, parameter
                counts, scalar statistics, coefficient arrays and uncertainty arrays.
        """
        super().__init__(data, None)

    @classmethod
    def validate_output_format(cls, output_format, extension, save_file=True, output_file='simulator_output'):
        """Resolve and validate the simulator's output format before writing.

        Args:
            output_format (str or None): Selected format, or None to use extension.
            extension (str): Underlying input format used as the fallback.
            save_file (bool): If False, return without validating output options.
            output_file (str): Filename stem. None is rejected when saving is enabled.

        Returns:
            str or None: Normalised supported extension, or None when saving is off.

        Raises:
            ValueError: The filename is None, the extension cannot be parsed, or
                the selected format is unsupported.
        """
        if not save_file:
            return None
        if output_file is None:
            raise ValueError('output_file cannot be None.')
        selected_format = standardise_extension(output_format or extension)
        if selected_format not in VALID_EXTENSIONS:
            raise ValueError(f"Simulator output format '{selected_format}' is not supported. "
                             f"Supported formats: {', '.join(VALID_EXTENSIONS)}.")
        return selected_format

    def save(self, save_file, output_path, output_file, output_format, extension, *, disable_info=False,
             overwrite="yes"):
        """Validate the simulator output options and use the shared saving dispatcher.

        Arguments and return value follow OutputData.save. Unsupported simulator
        formats raise ValueError during validation, before any writer is called.
        """
        output_format = self.validate_output_format(output_format, extension, save_file, output_file)
        return super().save(save_file, output_path, output_file, output_format, extension,
                            disable_info=disable_info, overwrite=overwrite)

    @staticmethod
    def _is_array_column(column):
        """Return whether a column is a coefficient or error array in simulator output."""
        return column in ContinuousSpectraData.SIM_CORR_OUTPUT_COLUMNS

    def _to_table(self):
        """Convert simulator columns to an Astropy table for ECSV, FITS or VOTable.

        Returns:
            astropy.table.Table: source_id and parameter counts as int64; recognised
            array columns and other scalar columns as float64. Descriptions and
            UCDs are copied from the bundled column definitions where available.

        Notes:
            Array columns must have compatible shapes for conversion to NumPy arrays.
            GaiaXPy output metadata is attached separately by the format writer.
        """
        from astropy.table import Table

        table = Table()
        headers = _load_header_dict()
        for column in self.data.columns:
            values = self.data[column]
            if ContinuousSpectraData._is_array_column(column):
                table[column] = np.asarray(values.tolist(), dtype=np.float64)
            elif column == 'source_id' or column.endswith('_n_parameters'):
                table[column] = np.asarray(values, dtype=np.int64)
            else:
                table[column] = np.asarray(values, dtype=np.float64)
            metadata = headers.get(column, {})
            table[column].description = metadata.get('description')
            if metadata.get('meta'):
                table[column].meta['ucd'] = metadata['meta']
        return table

    def _save_avro(self, output_path, output_file):
        """Write simulator records with native double-precision Avro arrays.
        Avro support is intended for internal use only.

        Args:
            output_path (str or pathlib.Path): Destination directory.
            output_file (str): Filename stem without the format extension.

        Notes:
            source_id and parameter counts use long integers. Recognised array
            fields contain double values; other scalar fields use double precision.
            GaiaXPy metadata is stored in the container header when present.
        """
        from fastavro import parse_schema, writer

        metadata_json = encode_output_metadata(self.data)
        fields = []
        for column in self.data.columns:
            if self._is_array_column(column):
                field_type = {'type': 'array', 'items': 'double'}
            elif column == 'source_id' or column.endswith('_n_parameters'):
                field_type = 'long'
            else:
                field_type = 'double'
            fields.append({'name': column, 'type': field_type})
        schema = parse_schema({'type': 'record', 'name': 'SimulatorSpectrum',
                               'namespace': 'gaiaxpy.simulator', 'fields': fields})
        records = self.data.to_dict('records')
        for record in records:
            for column in self.data.columns:
                if self._is_array_column(column):
                    record[column] = np.asarray(record[column], dtype=np.float64).tolist()
        path = _prepare_output_path(output_path, output_file, 'avro')
        with path.open('wb') as output:
            writer(output, schema, records,
                   metadata={OUTPUT_METADATA_KEY: metadata_json} if metadata_json is not None else None)

    def _save_csv(self, output_path, output_file):
        """Write simulator coefficients as CSV with optional metadata companion.

        Args:
            output_path (str or pathlib.Path): Destination directory.
            output_file (str): Filename stem without the format extension.

        Notes:
            NumPy array cells use tuple text. GaiaXPy metadata is written to
            <output_file>_metadata.csv when present; an old companion is removed when
            metadata is absent.
        """
        metadata_json = encode_output_metadata(self.data)
        output_location = _prepare_output_path(output_path, output_file, 'csv')
        modified_data = self.data.map(lambda x: _array_to_standard(x) if isinstance(x, ndarray) else x)
        with output_location.open('w', encoding='utf-8', newline='') as stream:
            modified_data.to_csv(stream, index=False)
        save_csv_metadata(output_location, metadata_json)

    def _save_ecsv(self, output_path, output_file):
        """Write simulator columns as ECSV using the types from _to_table.

        Args:
            output_path (str or pathlib.Path): Destination directory.
            output_file (str): Filename stem without the format extension.

        Notes:
            GaiaXPy metadata is included in table metadata when present. Arrays use
            float64 values; source IDs and parameter counts use int64.
        """
        metadata_json = encode_output_metadata(self.data)
        table = self._to_table()
        if metadata_json is not None:
            table.meta[OUTPUT_METADATA_KEY] = metadata_json
        path = _prepare_output_path(output_path, output_file, 'ecsv')
        table.write(path, format='ascii.ecsv', delimiter=',', overwrite=True)

    def _save_fits(self, output_path, output_file):
        """Write simulator columns as a FITS binary table.

        Args:
            output_path (str or pathlib.Path): Destination directory.
            output_file (str): Filename stem without the format extension.

        Notes:
            The table uses _to_table's numeric types. GaiaXPy metadata is stored
            under GXPMETA in the primary header when present.
        """
        from astropy.io import fits

        metadata_json = encode_output_metadata(self.data)
        primary = fits.PrimaryHDU()
        if metadata_json is not None:
            primary.header[FITS_METADATA_KEY] = metadata_json
        hdul = fits.HDUList([primary, fits.table_to_hdu(self._to_table())])
        path = _prepare_output_path(output_path, output_file, 'fits')
        hdul.writeto(path, overwrite=True)

    def _save_xml(self, output_path, output_file):
        """Write simulator columns as an XML/VOTable.

        Args:
            output_path (str or pathlib.Path): Destination directory.
            output_file (str): Filename stem without the format extension.

        Notes:
            Column types and descriptions come from _to_table. GaiaXPy metadata is
            stored in a gaiaxpy_metadata PARAM when present.
        """
        from astropy.io.votable import from_table, writeto
        from astropy.io.votable.tree import Param

        metadata_json = encode_output_metadata(self.data)
        votable = from_table(self._to_table())
        if metadata_json is not None:
            votable.get_first_table().params.append(Param(
                votable, name=OUTPUT_METADATA_KEY, datatype='char', arraysize='*',
                value=escape_xml_metadata(metadata_json)))
        path = _prepare_output_path(output_path, output_file, 'xml')
        writeto(votable, str(path))

    def _save_parquet(self, output_path, output_file):
        """Write simulator output to Parquet without a DataFrame index column.

        Args:
            output_path (str or pathlib.Path): Destination directory.
            output_file (str): Filename stem without the format extension.

        Notes:
            GaiaXPy metadata is stored in its dedicated schema key and removed
            from the attrs copy used for pandas metadata. Array columns are converted
            by PyArrow from the supplied DataFrame.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        metadata_json = encode_output_metadata(self.data)
        data = self.data.copy()
        data.attrs = dict(data.attrs)
        data.attrs.pop(OUTPUT_METADATA_KEY, None)
        table = pa.Table.from_pandas(data, preserve_index=False)
        metadata = dict(table.schema.metadata or {})
        if metadata_json is not None:
            metadata[OUTPUT_METADATA_KEY.encode()] = metadata_json.encode('utf-8')
        path = _prepare_output_path(output_path, output_file, 'parquet')
        pq.write_table(table.replace_schema_metadata(metadata), path)
