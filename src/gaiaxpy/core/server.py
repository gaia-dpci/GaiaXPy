from gaiaxpy.core.generic_variables import RELEASES

gaia_server = 'https://gea.esac.esa.int/'


def get_server_for_archive():
    """Return the public Gaia Archive server used for both releases."""
    return gaia_server


def get_release_for_archive(release):
    """Return the Archive data-release label used for a GaiaXPy release."""
    return f'Gaia {release.upper()}'


def get_mean_spec_retrieval_type_for_archive(release):
    """Return the mean XP spectrum DataLink retrieval type for a Gaia data release."""
    if release == RELEASES.dr4:
        return 'MEAN_SPECTRUM_XP'
    return 'XP_CONTINUOUS'


def get_epoch_spec_retrieval_type_for_archive():
    """Return the epoch XP spectrum retrieval type."""
    return 'EPOCH_SPECTRUM_XP'
