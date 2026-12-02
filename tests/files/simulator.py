"""Input and reference files used by simulator tests."""
from tests.files.paths import input_files_path, solution_path

sim_input_dir = input_files_path / 'simulator_input'
simulator_input = sim_input_dir / 'simulator_input.csv'
spss_1nm = sim_input_dir / 'SPSS_1nm_300_1200.csv'
spss_2nm = sim_input_dir / 'SPSS_2nm_300_1200.csv'
spss_01nm_full = sim_input_dir / 'SPSS_full_01nm_300_1200.csv'
spss_01nm_sample = sim_input_dir / 'SPSS_sample_01nm_300_1200.csv'
sed_01nm_370_1000 = sim_input_dir / 'sed_01nm_370_1000.csv'

simulator_solution = solution_path / 'simulator_solution'
sim_bp_solution = simulator_solution / 'solution_short_bp_model.csv'
sim_rp_solution = simulator_solution / 'solution_short_rp_model.csv'
sim_bp_solution_300_1200_1nm = simulator_solution / 'bp_3models_300_1200_1nm.csv'
sim_rp_solution_300_1200_1nm = simulator_solution / 'rp_3models_300_1200_1nm.csv'
sim_bp_solution_300_1200_01nm = simulator_solution / 'bp_3models_300_1200_01nm.csv'
sim_rp_solution_300_1200_01nm = simulator_solution / 'rp_3models_300_1200_01nm.csv'
sim_bp_solution_370_1000_01nm = simulator_solution / 'bp_1000models_370_1000_01nm.csv'
sim_rp_solution_370_1000_01nm = simulator_solution / 'rp_1000models_370_1000_01nm.csv'
