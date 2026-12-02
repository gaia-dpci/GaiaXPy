"""Evaluate the local S-spline weights used to reconstruct an LSF."""
import numpy as np


class SsplineDifferentiable:
    """Evaluate S-spline contributions on a knot grid spaced by 0.5.

    The S-spline is a 6th order (5th degree) B-Spline which is constructed as the sum of
    two 5th order (4th degree) splines on a regular (spacing 0.5) knot sequence.

    This class represents an S-Spline intended to be used as an efficient way to represent LSFs.
    """

    N_BSPLINES = 6

    def __init__(self, u_knot_max):
        """Set the knot-grid origin to -abs(u_knot_max).

        Args:
            u_knot_max (float): Coordinate scale used to set the left grid origin.
                XpLsfLeftInterpolator supplies beta + 2.5.
        """
        self.u0 = -abs(u_knot_max)

    def compute_basis_values(self, z):
        """Compute the six non-zero S-spline basis values.

        Args:
            z (float or numpy.ndarray): Scalar or one-dimensional offsets from the
                left knot, in the interval [0, 0.5].

        Returns:
            numpy.ndarray: Weights with shape (n_positions, 6).
        """
        z = np.asarray(z)

        # Initialise arrays
        bq0 = np.zeros((z.size, self.N_BSPLINES))
        delta_l = np.zeros((z.size, self.N_BSPLINES - 1))
        delta_r = np.zeros((z.size, self.N_BSPLINES - 1))
        bq0[:, 0] = 1.0

        # Precompute constant expressions
        half_vals = 0.5 * np.arange(1, 5)
        for i in range(4):
            delta_r[:, i] = half_vals[i] - z
            delta_l[:, i] = z + 0.5 * i

            s0 = np.zeros(z.size)
            for j in range(i + 1):
                aux = i - j
                delta_l_aux = delta_l[:, aux]
                delta_r_j = delta_r[:, j]
                delta = delta_r_j + delta_l_aux
                inv_delta = 1.0 / delta  # Avoid repeated division

                t0 = bq0[:, j] * inv_delta
                bq0[:, j] = s0 + delta_r_j * t0
                s0 = delta_l_aux * t0

            bq0[:, i + 1] = s0

        bq0[:, 5] = bq0[:, 4]

        # Cumulative sum
        bq0[:, 1:5] += bq0[:, :4]

        return bq0

    def get_value_batch(self, coordinate, r, column_indices, n_coef):
        """Evaluate positions using their selected wavelength coefficient rows.

        Args:
            coordinate (numpy.ndarray): One-dimensional coordinates relative to
                the dispersed image position.
            r (numpy.ndarray): Coefficient rows with shape (n_wavelengths, n_coef + 2).
                Only the first n_coef columns contribute to this spline calculation.
            column_indices (numpy.ndarray): Row of r to use for each coordinate.
            n_coef (int): Number of S-spline coefficients per wavelength.

        Returns:
            numpy.ndarray: One value per coordinate. Coefficient indices outside
            [0, n_coef) contribute zero.
        """
        coordinate = np.asarray(coordinate)
        column_indices = np.asarray(column_indices)

        # Knot immediately to the left of every coordinate.
        left = np.rint(2.0 * (coordinate - self.u0) - 0.5).astype(int)

        x_left = left / 2.0 + self.u0
        t = coordinate - x_left

        # Shape: (n_points, 6)
        bspl = self.compute_basis_values(t)

        indices = (left[:, np.newaxis] - np.arange(self.N_BSPLINES - 1, -1, -1))
        valid = (indices >= 0) & (indices < n_coef)
        safe_indices = np.clip(indices, 0, n_coef - 1)

        # Select the correct coefficient vector for every coordinate
        coeffs = r[column_indices[:, np.newaxis], safe_indices]
        coeffs = np.where(valid, coeffs, 0.0)

        return np.sum(coeffs * bspl, axis=1)
