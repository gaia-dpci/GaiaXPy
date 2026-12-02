"""Read local tables, DataFrames and Gaia Archive selections for GaiaXPy.

The readers select the columns needed by each operation, convert array fields
and check the data release. InputReader also applies the DR4 coefficient
correction if requested. Use ``gaiaxpy.get_required_columns`` to inspect the
input columns expected by a public function.
"""
