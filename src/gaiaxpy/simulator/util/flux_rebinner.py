"""Average an interpolated input spectrum over instrument wavelength bins."""
import numpy as np
from scipy.interpolate import interp1d


class FluxRebinner:
    """Rebin flux density using trapezoidal integration over wavelength bins.

    Bin edges lie halfway between target centres. The first and last bins extend
    half a neighbouring centre separation beyond the target grid. Input flux is
    linearly interpolated, with zero assigned outside the supplied wavelengths.
    """

    def __init__(self, wavelength):
        """Store target bin centres and calculate their edges.

        Args:
            wavelength (array-like): Increasing target wavelengths in nm, with at
                least two entries. The grid is expected to be one-dimensional.
        """
        size = len(wavelength)
        self.wavelength = np.asarray(wavelength)
        self.w_lo = np.empty(size)
        self.w_hi = np.empty(size)

        self.w_lo[1:] = 0.5 * (self.wavelength[1:] + self.wavelength[:-1])
        self.w_lo[0] = self.wavelength[0] - 0.5 * (self.wavelength[1] - self.wavelength[0])

        self.w_hi[:-1] = self.w_lo[1:]
        self.w_hi[-1] = self.wavelength[-1] + 0.5 * (self.wavelength[-1] - self.wavelength[-2])

    def __call__(self, wavelength, flux):
        """Rebin a spectrum using the arguments and return value of apply."""
        return self.apply(wavelength, flux)

    def apply(self, wavelength, flux):
        """Return the average flux density in each stored target bin.

        Args:
            wavelength (array-like): Increasing input wavelengths in nm, with at
                least two entries.
            flux (array-like): One-dimensional flux-density values matching wavelength.

        Returns:
            numpy.ndarray: One value per target bin, in the same flux-density units
            as the input. Integration uses input points and target bin edges, divided
            by each bin's width. A bin with fewer than two integration points gives zero.
        """
        wavelength = np.asarray(wavelength)
        flux = np.asarray(flux)

        # Interpolator for existing flux
        li = interp1d(wavelength, flux, kind='linear', bounds_error=False, fill_value=0.0)

        # Collect all needed points (original + new bin edges)
        new_points = np.unique(np.concatenate((wavelength, self.w_lo, self.w_hi)))
        new_flux = li(new_points)

        # Sort and prepare for integration
        idx = np.argsort(new_points)
        x = new_points[idx]
        y = new_flux[idx]

        # Precompute for fast search
        def find_bounds(lo, hi):
            """Return indices bracketing a bin, including both edge positions."""
            i1 = np.searchsorted(x, lo, side='left')
            i2 = np.searchsorted(x, hi, side='right')
            return i1, i2

        areas = []
        for lo, hi in zip(self.w_lo, self.w_hi):
            i1, i2 = find_bounds(lo, hi)
            if i2 - i1 < 2:  # Not enough points to integrate
                areas.append(0.0)
            else:
                try:
                    trap_f = np.trapezoid
                except AttributeError:
                    trap_f = np.trapz
                area = trap_f(y[i1:i2], x[i1:i2])
                areas.append(area / (hi - lo))  # Normalize by bin width

        return np.array(areas)
