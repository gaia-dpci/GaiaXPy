import pytest

from gaiaxpy import generate
from gaiaxpy.input_reader.input_reader import InputReader
from tests.files.continuous import (dr3_mean_spectra_avro_file, dr3_mean_spectra_csv_file, dr3_mean_spectra_ecsv_file,
                                    dr3_mean_spectra_fits_file, dr3_mean_spectra_xml_binary_file,
                                    dr3_mean_spectra_xml_plain_file, dr4_spectra_sample)
from tests.utils.utils import assert_dfs_equal

input_files = [dr3_mean_spectra_avro_file, dr3_mean_spectra_csv_file, dr3_mean_spectra_ecsv_file,
               dr3_mean_spectra_fits_file,
               dr3_mean_spectra_xml_binary_file, dr3_mean_spectra_xml_plain_file]


@pytest.mark.parametrize("input_file", input_files)
def test_input_correction_dr3(input_file):
    """Input correction does not apply for DR3 data"""
    with_correction, _, _ = InputReader(input_file, generate, truncation=False, input_correction=True,
                                        release='dr3').read()
    without_correction, _, _ = InputReader(input_file, generate, truncation=False, input_correction=False,
                                           release='dr3').read()
    assert_dfs_equal(with_correction, without_correction, rtol=0, atol=1e-30)


def test_input_correction_dr4(anonymised_dr4_solution_id):
    with_correction, _, _ = InputReader(dr4_spectra_sample, generate, truncation=False, input_correction=True,
                                        release='dr4').read()
    without_correction, _, _ = InputReader(dr4_spectra_sample, generate, truncation=False, input_correction=False,
                                           release='dr4').read()
    assert list(with_correction.columns) == list(without_correction.columns)
    different_columns = ['bp_coefficients', 'rp_coefficients']
    equal_columns = [c for c in with_correction.columns if c not in different_columns]
    assert_dfs_equal(with_correction[equal_columns], without_correction[equal_columns], rtol=0, atol=1e-30)
    # Check different columns
    bp_diff = with_correction['bp_coefficients'] - without_correction['bp_coefficients']
    expected_bp_diff_0 = [0.9147855102059452, -0.5117971122256472, -0.3702096492628937, 0.14049940998893728,
                          0.038592696245491886, -0.19670868309209788, -0.08721392261800243, 0.12675584672563378,
                          0.24703918024669136, -0.4876678356620847, -0.036864337933268175, -0.18254562819744535,
                          -0.08757037226729293, 0.11461396837162541, -0.05353065631279197, 0.13406973399318467,
                          0.08215387955767195, -0.16221671212298916, 0.30112186512402866, -0.0585692106204021,
                          0.011935356362259605, -0.3420590750249086, -0.081551678378736, -0.11896329451472365,
                          0.10188649115980616, 0.01765373731617835, 0.018983828857785268, -0.029827762834503835,
                          0.023791018093941407, -0.0487946336036984, 0.020177556511370542, -0.010990243792992738,
                          -0.10909530632611908, 0.0446178159364069, 0.008927266666634272, -0.02599566046747276,
                          -0.01696590525074637, -0.0007385055182438371, -0.006680139873852409, 0.026799747250845773,
                          -0.001954555664564872, 0.013722152360678308, 0.00595698900140873, -0.010385075213485098,
                          -0.011281938200110142, 0.009417691787450055, -0.0015347506957302803, 0.024453412204850533,
                          0.017719158463763457, -0.0029368249577940986, 0.005445698831330045]
    assert list(bp_diff.iloc[0]) == expected_bp_diff_0
    rp_diff = with_correction['rp_coefficients'] - without_correction['rp_coefficients']
    expected_rp_diff_1 = [1.2067306392155963, -0.08664902965370991, 0.357522738823727, -0.020201967371944296,
                          -0.01192749280164862, -0.016978805039331135, 0.0035450746453360438, 0.02471045166861252,
                          0.006209051753672146, -0.0009064848686442528, 0.015363496727895998, 0.005705071045959187,
                          -0.0853580194000132, 0.018213171147007046, 0.1618070597421224, -0.01696196972795505,
                          -0.013571088830365952, -0.0113388039989204, 0.02672161132959386, -0.28287264262330325,
                          -0.03373977355617219, 0.2562127983204663, 0.0020894997778011515, 0.2577705123679017,
                          -0.04587206062192184, -0.19590066085898838, -0.19658786946527584, 0.1306110152571851,
                          -0.07774773884377617, 0.07528097036280057, 0.03342338100665308, -0.022112732549098124,
                          -0.02046734559527774, 0.02543681447429358, 0.10284527791789166, 0.10604345009843763,
                          0.00197555120632531, -0.08131283065578251, -0.014181236364232741, 0.023138026564678227,
                          0.01674784719677669, -0.0014421439035746733, -0.018898568478798394, 0.01858805319269763,
                          0.07565713487755582, -0.02158119724118779, -0.007897091306714565, -0.03259072657380796,
                          0.052818295261268994, 0.004355358904720441, -0.02488107055922903, -0.016545699668855995,
                          -0.01102359450615753, 0.016479636693455868, -0.003604730125940231]
    assert list(rp_diff.iloc[1]) == expected_rp_diff_1
