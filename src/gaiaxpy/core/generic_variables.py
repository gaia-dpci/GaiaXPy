from collections import namedtuple
from dataclasses import dataclass

from gaiaxpy.core.satellite import BANDS

pbar_colour = '#509faf'
pbar_message = {'calibrator': 'Calibrating data',
                'colour_eq': 'Applying colour equation',
                'converter': 'Converting data',
                'correction': 'Correcting systems',
                'design': 'Evaluating design matrices',
                'photometry': 'Generating photometry'}
pbar_units = {'calibrator': 'spec',
              'colour_eq': 'syst',
              'converter': 'spec',
              'correction': 'syst',
              'design': 'band',
              'photometry': 'spec'}

# Data releases
Releases = namedtuple('Releases', 'dr3 dr4')
RELEASES = Releases('dr3', 'dr4')

release_solution_id = {RELEASES.dr3: ['4545469030156206080', '4545469030156206081'],
                       RELEASES.dr4: ['4545785689505005568', '4545785689505005576',
                                      '4545785689505005595', '4545785689505005598',
                                      '4545785689505005569', '4545785689505005577']}

n_params_dict = {RELEASES.dr3: {BANDS.bp: 55, BANDS.rp: 55},
                 RELEASES.dr4: {BANDS.bp: 51, BANDS.rp: 55}}

# Generator
ADDITIONAL_SYSTEM_PREFIX = 'USER'

# BP/RP models
# Define allowed and default models per release
ALLOWED_MODELS = {
    RELEASES.dr3: {BANDS.bp: ['v375wi'], BANDS.rp: ['v142r']},
    RELEASES.dr4: {BANDS.bp: 'v461z-q15', BANDS.rp: 'v198u-q18'},
}

DEFAULT_MODELS = {
    RELEASES.dr3: {BANDS.bp: 'v375wi', BANDS.rp: 'v142r'},
    RELEASES.dr4: {BANDS.bp: 'v461z-q15', BANDS.rp: 'v198u-q18'}
}

Releases = namedtuple('CalibratorBasisTypes', 'basic value_added smooth')
INV_BASIS_TYPES = Releases('basic', 'value_added', 'smooth')

DR4_INV_BASIS_MODELS = {
    INV_BASIS_TYPES.value_added: {BANDS.bp: 'bp_dr4_v461z-t1.7e-02', BANDS.rp: 'rp_dr4_v198u-t4.2e-02'},
    INV_BASIS_TYPES.smooth: {BANDS.bp: 'bp_dr4_v461z-t4.2e-02', BANDS.rp: 'rp_dr4_v198u-t8.0e-02'}
}

YAML_EXTENSIONS = ('.yaml', '.yml')

# Functions for which the data release should not be inferred from the input data.
# Their release is determined by other function-specific inputs or configuration.
RELEASE_REDUNDANT_FUNCTIONS = ('apply_error_correction', 'simulate', '_simulate')
# Functions that don't connect to the Archive
NON_ARCHIVE_FUNCTIONS = ('simulate', '_simulate')


@dataclass(frozen=True)
class ModelPair:
    bp_model: str
    rp_model: str


VALID_EXTENSIONS = ['avro', 'csv', 'ecsv', 'fits', 'parquet', 'xml']
