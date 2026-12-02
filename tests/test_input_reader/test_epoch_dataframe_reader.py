import pandas as pd

from gaiaxpy.input_reader.dataframe_reader import DataFrameReader
from gaiaxpy.input_reader.required_columns import MANDATORY_INPUT_COLS


def test_epoch_dataframe_does_not_require_coefficient_errors():
    columns = MANDATORY_INPUT_COLS['load_epoch_spectra']
    data = pd.DataFrame([{column: 0 for column in columns}])
    reader = DataFrameReader(data, 'load_epoch_spectra', truncation=False)
    assert reader.required_columns == columns
