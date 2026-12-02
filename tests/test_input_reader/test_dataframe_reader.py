import pandas as pd

from gaiaxpy import generate, PhotometricSystem
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.input_reader.input_reader import InputReader
from tests.files.continuous import dr4_spectra_sample


def test_dirty_index(anonymised_dr4_solution_id):
    input_df, _, _ = InputReader(dr4_spectra_sample, generate, truncation=False, input_correction=True,
                                 release=RELEASES.dr4).read()
    # The input data only contains two rows so we need to repeat them more times
    n = 4
    df = pd.concat([input_df] * n, ignore_index=True)
    # Verify that the index of df is clean
    assert len(df) == len(input_df) * n
    assert list(df.index) == list(range(len(df)))
    # Drop some rows to make the index dirty
    df_dirty_index = df.drop(index=[0, 1, 5, 6])
    assert list(df_dirty_index.index) == [2, 3, 4, 7]
    # If the index is dirty, either an error will be raised or the output will still have len(df) rows instead of
    # len(df_dirty_index) rows.
    output = generate(df_dirty_index, photometric_system=PhotometricSystem.DR4_JPLUS, save_file=False)
    assert len(output) == len(df_dirty_index)
