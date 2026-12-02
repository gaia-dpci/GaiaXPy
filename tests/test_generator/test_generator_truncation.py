import pandas as pd
import pandas.testing as pdt
import pytest

from gaiaxpy import generate
from gaiaxpy import load_additional_systems, remove_additional_systems
from tests.files.continuous import dr4_trunc_input
from tests.files.generator import generator_truncation_dir

# Solution
data = {
    'source_id': [9876543211, 9876543212, 9876543213, 9876543214, 9876543215, 9876543216, 9876543217, 9876543218,
                  9876543219, 9876543220, 9876543221, 9876543222, 9876543223, 9876543224, 9876543225, 9876543226,
                  9876543227, 9876543228, 9876543229, 9876543230, 9876543231, 9876543232, 9876543233, 9876543234,
                  9876543235, 9876543236, 9876543237, 9876543238, 9876543239, 9876543240],
    'synth_bp': [16.02474605927837, 7896844.30529891, 361076.47710989055, 5.487285793827075, 543568.0424974755,
                 5716.714239392889, 991.2983571055354, 3769525.7444547303, 2483993.4310260955, 145621.4316548542,
                 1249648.2968451553, 502796.92222208204, 12971.477542229566, 4521.115724682713, 1638018.9006144507,
                 88854.13523893339, 10599411.31725928, 161246.15980400416, 271948.6949846586, 8355482.3568904465,
                 38171299.44954957, 949426.9647771989, 32205.441202248378, 25540560.91422463, 1010200.2021410404,
                 5102645.831917911, 257.2431616318339, 1041357.1881351518, 1695742.1799273137, 75213.32510236598],
    'synth_trunc_bp': [68.50420887668125, 2158183.511208343, 630364.244421662, 44.81253156467705, -514542.29357598483,
                       10302.537854110997, 273.2715297507185, 917717.7864358134, 1024085.959254284, 630221.9138859881,
                       421947.4138963691, 485375.9782026344, 652.6243209749639, -3730.2379609737186, 174233.51038099866,
                       258996.68865060704, -119011.588226464, 136629.50882351032, -43704.64248228084,
                       -3321602.9867904885, 345335878.38335305, 318346.95656676363, 3490.445886371083,
                       -4589695.036995165, -8651.586456676501, 4894373.058824644, 249.97606209097893, 939312.9040850125,
                       17611290.115720753, 5692.020619987301]
}
solution = pd.DataFrame(data)


@pytest.fixture(autouse=True)
def remove_systems():
    yield
    remove_additional_systems()


def test_truncation_no_input_correction(anonymised_dr4_solution_id):
    _PhotometricSystem = load_additional_systems(generator_truncation_dir)

    no_trunc = generate(dr4_trunc_input, photometric_system=_PhotometricSystem.USER_DR4_GaiaC4Eps_v1, truncation=False,
                        save_file=False, input_correction=False)
    trunc = generate(dr4_trunc_input, photometric_system=_PhotometricSystem.USER_DR4_GaiaC4Eps_v1, truncation=True,
                     save_file=False, input_correction=False)

    columns_to_keep = ['source_id', 'USER_DR4_GaiaC4Eps_v1_flux_BP']

    no_trunc = no_trunc[columns_to_keep].sort_values(by=['source_id'], ignore_index=True).rename(
        columns={'USER_DR4_GaiaC4Eps_v1_flux_BP': 'synth_bp'})
    trunc = trunc[columns_to_keep].sort_values(by=['source_id'], ignore_index=True).rename(
        columns={'USER_DR4_GaiaC4Eps_v1_flux_BP': 'synth_trunc_bp'})

    merged_df = pd.merge(no_trunc, trunc, on='source_id', how='inner')
    pdt.assert_frame_equal(merged_df, solution, check_dtype=False)
