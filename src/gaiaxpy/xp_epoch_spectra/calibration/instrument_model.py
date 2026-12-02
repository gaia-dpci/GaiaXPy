from __future__ import annotations

import numpy as np

from gaiaxpy.xp_epoch_spectra.bases import BSplineBasis, TopHatBasis
from gaiaxpy.xp_epoch_spectra.calibration.calibration import Calibration


def _round_half_up(x: float) -> int:
    """Java's Math.round rounds half-up (toward +infinity); Python's round() is banker's rounding."""
    return int(np.floor(x + 0.5))


class InstrumentModel:
    """
    Internal instrument calibration model: evaluates the matrix a_ij of Eq. 1 in 'De Angeli, F.,
    et al. (2026). Gaia Data Release 4: The BP/RP low-resolution spectral data' for a
    partially-calibrated epoch spectrum, given a fitted Calibration unit.

    The model combines a neighbour dependency (which neighbouring internally-calibrated samples
    contribute to a given partially-calibrated sample, represented with top-hat bases), an AL
    (pseudo-wavelength) dependency (represented with B-spline bases), and polynomial dependencies
    on AC coordinate, AL/AC centring error and AC rate.
    """

    def __init__(self, n_neighbour_samples_per_side: int, neighbour_sample_location_in_sample_width: np.ndarray,
                 neighbour_basis_knots: np.ndarray, al_basis_knots: np.ndarray, al_basis_order: int, ref_pwl: float,
                 ac_polynomial_degree: int, ref_ac_coord: float, al_flux_loss_ce_polynomial_degree: int,
                 ac_flux_loss_ce_polynomial_degree: int, ac_flux_loss_ac_rate_polynomial_degree: int,
                 ac_ce_clamping_min: float, ac_ce_clamping_max: float):
        """
        Args:
            n_neighbour_samples_per_side: number of neighbour samples on each side of the
                central sample
            neighbour_sample_location_in_sample_width: location, in units of sample width, of
                each neighbour sample on one side (shape (n_neighbour_samples_per_side,))
            neighbour_basis_knots: knots of the top-hat bases used for the neighbour dependency
            al_basis_knots: knots of the B-spline bases used for the AL dependency
            al_basis_order: order of the B-spline used for the AL dependency
            ref_pwl: reference pseudo-wavelength
            ac_polynomial_degree: polynomial degree of the AC coordinate dependency
            ref_ac_coord: reference AC coordinate
            al_flux_loss_ce_polynomial_degree: polynomial degree of the AL CE dependency
            ac_flux_loss_ce_polynomial_degree: polynomial degree of the AC CE dependency
            ac_flux_loss_ac_rate_polynomial_degree: polynomial degree of the AC rate dependency
            ac_ce_clamping_min: lower bound of the clamped range applied to the AC CE
            ac_ce_clamping_max: upper bound of the clamped range applied to the AC CE
        """
        self.n_neighbour_samples_per_side = n_neighbour_samples_per_side
        self.neighbour_sample_location_in_sample_width = np.asarray(neighbour_sample_location_in_sample_width,
                                                                    dtype=float)
        self.al_basis_knots = np.asarray(al_basis_knots, dtype=float)
        self.al_basis_order = al_basis_order
        self.ref_pwl = ref_pwl
        self.ac_polynomial_degree = ac_polynomial_degree
        self.ref_ac_coord = ref_ac_coord
        self.al_flux_loss_ce_polynomial_degree = al_flux_loss_ce_polynomial_degree
        self.ac_flux_loss_ce_polynomial_degree = ac_flux_loss_ce_polynomial_degree
        self.ac_flux_loss_ac_rate_polynomial_degree = ac_flux_loss_ac_rate_polynomial_degree
        self.ac_ce_clamping_min = ac_ce_clamping_min
        self.ac_ce_clamping_max = ac_ce_clamping_max

        self.al_bases = BSplineBasis(self.al_basis_knots - ref_pwl, al_basis_order - 1)
        self.neighbour_bases = TopHatBasis(neighbour_basis_knots)

        locations = self.neighbour_sample_location_in_sample_width
        if len(locations) < 2:
            raise ValueError('At least 2 neighbour sample locations are needed')
        self.smallest_step_in_sample_width = float(np.diff(locations).min())
        self.max_num_of_neighbours_in_one_sample_width = int(1 / self.smallest_step_in_sample_width)

        mirrored_locations = self._neighbour_sample_location_in_sample_width_mirrored()
        # Precomputed once: the neighbour bases evaluated at the (constant) mirrored locations. Java
        # recomputes this on every scalar evaluate() call even though it never changes; doing so here
        # would make a Python port pathologically slow, so it is cached at construction instead.
        self._nb_vals = self.neighbour_bases.evaluate(mirrored_locations).T  # shape (2M+1, n_neighbour_bases)

    def _neighbour_sample_location_in_sample_width_mirrored(self) -> np.ndarray:
        """
        Returns:
            the neighbour sample locations mirrored around 0, shape (2M+1,)
        """
        locations = self.neighbour_sample_location_in_sample_width
        return np.concatenate([-locations[::-1], [0.0], locations])

    def get_all_neighbour_samples_pwls(self, pwls: np.ndarray) -> np.ndarray:
        """
        Args:
            pwls: array of pwl coordinates corresponding to each row in the matrix returned by
                `evaluate`

        Returns:
            array containing the pwl coordinates corresponding to each column in the matrix
            returned by `evaluate`
        """
        m = self.n_neighbour_samples_per_side
        max_num = self.max_num_of_neighbours_in_one_sample_width
        n_pwls_in = len(pwls)

        pwl_step = (pwls[1] - pwls[0]) * self.smallest_step_in_sample_width
        edge_padding = 2 * (self.neighbour_sample_location_in_sample_width[m - 1] * max_num)
        n_pwls_out = _round_half_up((pwls[n_pwls_in - 1] - pwls[0]) / pwl_step + 1 + edge_padding)

        offset = self.neighbour_sample_location_in_sample_width[m - 1] * max_num
        return np.asarray(pwls[0] + (np.arange(n_pwls_out) - offset) * pwl_step)

    def get_neighbour_sample_index(self, n_samples: int) -> np.ndarray:
        """
        Args:
            n_samples: number of samples in the epoch spectrum (rows of the matrix returned by
                `evaluate`)

        Returns:
            for each sample and each neighbour offset j in [-M, M], the column index into the
            matrix returned by `evaluate`, shape (n_samples, 2M+1)
        """
        m = self.n_neighbour_samples_per_side
        max_num = self.max_num_of_neighbours_in_one_sample_width
        locations = self.neighbour_sample_location_in_sample_width

        offsets = np.arange(-m, m + 1)
        abs_offsets = np.abs(offsets)
        temp = np.where(abs_offsets == 0, 0.0, locations[np.clip(abs_offsets - 1, 0, m - 1)] * max_num)
        col_offset = locations[m - 1] * max_num + np.sign(offsets) * temp

        i = np.arange(n_samples)[:, np.newaxis]
        return np.asarray(np.rint(i * max_num + col_offset[np.newaxis, :]).astype(int))

    def evaluate(self, calibration: Calibration, pwls: np.ndarray, ac_pos: float, al_ce: float, ac_ce: float,
                 ac_rate: float) -> np.ndarray:
        """
        Evaluate the instrument calibration model for one epoch spectrum.

        Args:
            calibration: instrument calibration unit (LSQ solution) to evaluate
            pwls: pseudo-wavelength positions of the observed samples, shape (n_samples,)
            ac_pos: AC coordinate of the epoch spectrum
            al_ce: AL centring error (CE) of the epoch spectrum
            ac_ce: AC centring error (CE) of the epoch spectrum
            ac_rate: AC rate of the epoch spectrum

        Returns:
            matrix a_ij, shape (n_samples, n_all_neighbour_pwls) (see `get_all_neighbour_samples_pwls`
            for the pwl positions of the columns)
        """
        pwls = np.asarray(pwls, dtype=float)
        n_samples = len(pwls)

        n_nb = self.neighbour_bases.n_bases
        n_al = self.al_bases.n_bases
        n_k = self.ac_polynomial_degree + 1
        n_x = self.al_flux_loss_ce_polynomial_degree + 1
        n_y = self.ac_flux_loss_ce_polynomial_degree + 1
        n_z = self.ac_flux_loss_ac_rate_polynomial_degree + 1

        parameters = calibration.solution.parameters
        expected_n_parameters = n_nb * n_al * n_k * n_x * n_y * n_z
        if parameters.size != expected_n_parameters:
            raise ValueError(f'Expected {expected_n_parameters} calibration parameters, got {parameters.size}')
        # jlkxyzIndex in the Java reference implementation is exactly the row-major linear index of
        # this shape, so this is a plain reshape, not a reordering.
        params_tensor = parameters.reshape(n_nb, n_al, n_k, n_x, n_y, n_z)

        clamped_ac_ce = np.clip(ac_ce, self.ac_ce_clamping_min, self.ac_ce_clamping_max)
        ac_pow = (ac_pos - self.ref_ac_coord) ** np.arange(n_k)
        al_ce_pow = al_ce ** np.arange(n_x)
        ac_ce_pow = clamped_ac_ce ** np.arange(n_y)
        ac_rate_pow = ac_rate ** np.arange(n_z)

        # Coefficient matrix over (neighbour basis, AL basis), collapsing the polynomial
        # dependencies (which are scalar per epoch spectrum, not per-sample).
        coefficients = np.einsum('nakxyz,k,x,y,z->na', params_tensor, ac_pow, al_ce_pow, ac_ce_pow, ac_rate_pow)

        al_vals = self.al_bases.evaluate(pwls - self.ref_pwl).T  # shape (n_samples, n_al)
        neighbour_contribution = self._nb_vals @ coefficients  # shape (2M+1, n_al)
        result = al_vals @ neighbour_contribution.T  # shape (n_samples, 2M+1)

        all_neighbours_pwls = self.get_all_neighbour_samples_pwls(pwls)
        column_index = self.get_neighbour_sample_index(n_samples)
        a = np.zeros((n_samples, len(all_neighbours_pwls)))
        a[np.arange(n_samples)[:, np.newaxis], column_index] = result
        return a
