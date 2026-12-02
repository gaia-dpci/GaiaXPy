"""Locate bundled DR4 simulator model files relative to this package.

models_path is used by the simulator reference tests. Runtime model selection
is handled by SimulatorDispatcher.
"""
from pathlib import Path

# Directory paths
current_dir = Path(__file__).resolve().parent
simulator_config_dir = current_dir / Path('../../config/simulator_config/dr4')
models_path = simulator_config_dir / 'models'
