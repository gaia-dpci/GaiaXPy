"""Locate and read the bundled DR4 input coefficient-correction table."""

import pandas as pd

from gaiaxpy.config.paths import config_path
from gaiaxpy.core.generic_functions import str_to_array
from gaiaxpy.core.pandas_compat import CSV_FLOAT_PRECISION_KWARGS


def get_correction_file_path():
    """Return the pathlib.Path of the bundled C5PPV-204 input correction CSV."""
    return config_path / 'input_correction' / 'C5PPV-204_corrections.csv'


def read_correction_file():
    """Read the DR4 coefficient-correction table and parse its correction arrays.

    Returns:
        pandas.DataFrame: Table read from the bundled CSV, with NumPy arrays
        in the corr column. The file is read on each call.

    Notes:
        File access, CSV parsing and array-conversion errors are passed back to
        the caller.
    """
    c5ppv204_file = get_correction_file_path()
    c5ppv204_corrections_df = pd.read_csv(c5ppv204_file, comment='#', **CSV_FLOAT_PRECISION_KWARGS,
                                          converters={'corr': lambda x: str_to_array(x)})
    return c5ppv204_corrections_df
