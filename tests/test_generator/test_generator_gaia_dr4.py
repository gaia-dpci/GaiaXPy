import pandas as pd
import pytest

from gaiaxpy import PhotometricSystem, generate
from gaiaxpy.core.pandas_compat import CSV_FLOAT_PRECISION_KWARGS
from gaiaxpy.generator.generator import _generate
from tests.files.continuous import dr4_spectra_sample
from tests.files.generator import dr4_gaia_phot_solution_c5ppv200, dr4_gaia_phot_solution_c5ppv221, \
    dr4_generator_sol_path
from tests.utils.utils import assert_dfs_equal


@pytest.mark.parametrize('solution,c5ppv', [(dr4_gaia_phot_solution_c5ppv200, 'c5ppv200'),
                                            (dr4_gaia_phot_solution_c5ppv221, 'c5ppv221')])
def test_gaia_systems(solution, c5ppv, anonymised_dr4_solution_id):
    expected = pd.read_csv(solution, **CSV_FLOAT_PRECISION_KWARGS)
    ps = [PhotometricSystem.DR4_Gaia_AB, PhotometricSystem.DR4_Gaia_GAIA, PhotometricSystem.DR4_Gaia_Vega]
    output = _generate(dr4_spectra_sample, photometric_system=ps, save_file=False, _c5ppv_version=c5ppv)

    assert_dfs_equal(expected, output)


def test_check_c5ppv_diffs(anonymised_dr4_solution_id):
    """Ensure that only the Gaia columns change"""
    ps = [PhotometricSystem.DR4_SDSS_Std, PhotometricSystem.DR4_Gaia_Vega]
    output_200 = _generate(dr4_spectra_sample, photometric_system=ps, save_file=False, _c5ppv_version='c5ppv200')
    output_221 = _generate(dr4_spectra_sample, photometric_system=ps, save_file=False, _c5ppv_version='c5ppv221')
    diff_df = output_221.compare(output_200).columns
    diff_cols = set([c for c, _ in diff_df.to_list()])
    assert diff_cols == {'DR4_GaiaVega_flux_BP', 'DR4_GaiaVega_flux_G', 'DR4_GaiaVega_flux_RP',
                         'DR4_GaiaVega_flux_error_BP', 'DR4_GaiaVega_flux_error_G', 'DR4_GaiaVega_flux_error_RP',
                         'DR4_GaiaVega_mag_BP', 'DR4_GaiaVega_mag_G', 'DR4_GaiaVega_mag_RP'}


@pytest.mark.parametrize('disable_info', [False, True])
def test_generate_reports_bands_without_standardisation_range(anonymised_dr4_solution_id, capsys, disable_info):
    result = generate(dr4_spectra_sample, PhotometricSystem.DR4_HST_HUGS_Std, release='dr4',
                      save_file=False, input_correction=False, disable_info=disable_info)
    notice = ("DR4_HstHugsStd: The filter's standardisation rules apply no validity-range check to "
              "f438w, so this photometry has no within_range flag. "
              "This is expected behaviour.")
    captured = capsys.readouterr()
    assert captured.out.count(notice) == (0 if disable_info else 1)
    assert notice not in captured.err
    assert 'DR4_HstHugsStd_within_range_f438w' not in result
    assert 'DR4_HstHugsStd_within_range_f606w' in result
    assert 'DR4_HstHugsStd_within_range_f814w' in result


def test_std_systems_output(anonymised_dr4_solution_id):
    systems = ['DR4_DES', 'DR4_HST_HUGS', 'DR4_JKC', 'DR4_PanSTARRS1', 'DR4_SDSS']
    regular_ps = [PhotometricSystem[s] for s in systems]
    non_std_df = _generate(dr4_spectra_sample, photometric_system=regular_ps, error_correction=False, save_file=False,
                           release='dr4')

    systems = ['DR4_DES_Std', 'DR4_HST_HUGS_Std', 'DR4_JKC_Std', 'DR4_PanSTARRS1_Std', 'DR4_SDSS_Std']
    std_ps = [PhotometricSystem[s] for s in systems]
    std_df = _generate(dr4_spectra_sample, photometric_system=std_ps, error_correction=False, save_file=False,
                       release='dr4')

    non_std_solution = pd.read_csv(dr4_generator_sol_path / 'all_dr4_std_systems_not_standardised.csv',
                                   **CSV_FLOAT_PRECISION_KWARGS)
    std_solution = pd.read_csv(dr4_generator_sol_path / 'all_dr4_std_systems_standardised.csv',
                               **CSV_FLOAT_PRECISION_KWARGS)

    assert_dfs_equal(non_std_solution, non_std_df)
    assert_dfs_equal(std_solution, std_df)
