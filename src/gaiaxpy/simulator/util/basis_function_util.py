"""Load the BP/RP projection bases from the simulator NPZ configuration."""
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

from gaiaxpy.simulator.util.utils import validate_band
from gaiaxpy.simulator.util.xp_ccd_type import XpCcdType


class BasisFunctionUtil:
    """Prepare B-spline bases and optional transformations for both photometers."""

    def __init__(self, config_file):
        """Load knots, spline orders and optional transformation matrices.

        Args:
            config_file (str or pathlib.Path): NPZ configuration with BP/RP entries
                under basisDefinition/spline. Stored order means degree + 1.

        Raises:
            ValueError: The path has no .npz extension, or array/spline dimensions
                are invalid.
            RuntimeError: The configured spline type is not 'BSpline'.
            KeyError: A required configuration entry is missing.
            FileNotFoundError: The configuration file does not exist.
        """
        if Path(config_file).suffix.lower() != '.npz':
            raise ValueError('Simulator basis configuration must be an NPZ file.')
        self.bases = {}
        with np.load(config_file, allow_pickle=False) as config:
            prefix = 'basisDefinition/spline'
            if config[f'{prefix}/type'].item() != 'BSpline':
                raise RuntimeError('Unrecognised type of spline bases.')
            for band in (XpCcdType.BP, XpCcdType.RP):
                key = f'{prefix}/{str(band).lower()}Config'
                knots = config[f'{key}/knots']
                order = int(config[f'{key}/order'].item())
                n_bases = len(knots) - order
                spline = BSpline(knots, np.eye(n_bases), order - 1, extrapolate=True)
                matrix_key = f'{key}/transformationMatrix'
                transform = (config[matrix_key].reshape(n_bases, n_bases).copy()
                             if matrix_key in config else None)
                self.bases[band] = spline, transform

    def get_configuration(self, band, density):
        """Build the sampled design matrix and return its pseudo-inverse.

        Args:
            band (XpCcdType): BP or RP. String labels are not accepted here.
            density (SampleDensity): Pseudo-wavelength grid density. simulate uses
                HALFPIX: 121 positions from 0 to 60 in steps of 0.5.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: Pseudo-wavelength positions and a
            pseudo-inverse with shape (n_coefficients, n_positions). Any configured
            transformation is applied before inversion, which uses rcond=1e-10.

        Raises:
            ValueError: band is not an XpCcdType member.
        """
        band = validate_band(band)
        sampling = density.get_default_sampling()
        spline, transform = self.bases[band]
        # Preserve the existing per-position multiplication order.
        design = np.array([transform @ spline(value) if transform is not None else spline(value)
                           for value in sampling])
        return sampling, np.linalg.pinv(design, rcond=1e-10)
