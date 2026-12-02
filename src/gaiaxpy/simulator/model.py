"""Read the instrument metadata and parameter ensemble stored in Avro."""
import re

import numpy as np

from gaiaxpy.simulator.util.utils import _avro_to_list
from gaiaxpy.simulator.util.xp_ccd_type import XpCcdType


class InstrumentModel:
    """Load one photometer's instrument-model ensemble.

    Record fields become attributes with snake_case names. The xp field becomes
    band, using XpCcdType. Array-valued fields are converted to NumPy arrays;
    resp_wave_range remains a dictionary. Ensemble parameters are split into
    LSF, dispersion and response blocks by iter_parameters.
    """

    def __init__(self, file_path):
        """Read a single-record model file and prepare its attributes.

        Args:
            file_path (str or pathlib.Path): Avro file containing the model metadata
                and a parameters sequence of ensemble members.

        Raises:
            ValueError: The file does not contain exactly one record.
            KeyError: Required model fields are missing or xp is not a known band.
            FileNotFoundError: The model file does not exist.
        """
        self.file_path = file_path
        record = self.get_data(self.file_path)
        # Convert all list values (except 'parameters') to NumPy arrays
        record = {key: np.array(value) if key != 'parameters' and isinstance(value, list) else value
                  for key, value in record.items()}
        # Convert 'parameters' to NumPy arrays, but keep None values intact
        record['parameters'] = [np.array(val) if val is not None else None for val in record['parameters']]
        # Automatically convert and set snake_case attributes
        for key, value in record.items():
            if key == 'xp':
                key = 'band'
                value = XpCcdType[value]
            snake_case_key = self.camel_to_snake(key)
            setattr(self, snake_case_key, value)
        # Set remaining attributes
        self.resp_additive = record['respAdditive']
        self.nl = self.num_lsf_left_basis_functions * self.num_lsf_right_basis_functions
        self.nd = self.num_df_parameters
        self.nr = self.num_response_parameters

    @staticmethod
    def get_data(file_path):
        """Read the sole record from an Avro model file.

        Args:
            file_path (str or pathlib.Path): Model file to open.

        Returns:
            dict: The record as decoded by fastavro.

        Raises:
            ValueError: The file contains zero records or more than one record.
        """
        records = _avro_to_list(file_path)
        if len(records) != 1:
            raise ValueError('Invalid input model file: It should contain a single entry.')
        return records[0]

    @staticmethod
    def camel_to_snake(name: str) -> str:
        """Insert underscores before capitals and lowercase a field name.

        Args:
            name (str): Field name from the Avro record.

        Returns:
            str: Attribute name, for example 'respWave' becomes 'resp_wave'.
        """
        return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()

    def iter_parameters(self):
        """Split distinct ensemble members in their original order.

        Yields:
            tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: LSF, dispersion and
            response parameter vectors. None entries are skipped; repeated vectors
            are used once. Extra parameters preceding the dispersion and response
            blocks belong to the LSF block. Each call starts a fresh iteration.
        """
        seen = set()
        for parameters in self.parameters:
            if parameters is None:
                continue
            key = tuple(parameters)
            if key in seen:
                continue
            seen.add(key)
            parameters = np.array(key)
            n_extra = len(parameters) - (self.nl + self.nd + self.nr)
            lsf_end = self.nl + n_extra
            dispersion_end = lsf_end + self.nd
            yield parameters[:lsf_end], parameters[lsf_end:dispersion_end], parameters[dispersion_end:]
