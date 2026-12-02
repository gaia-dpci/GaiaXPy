"""Evaluate the smooth transition and inverse-square wings of an LSF tail."""
import numpy as np


class XpLsfTail:
    """This class represents the two tails functions defined for the LSF
    representation. A tail function is a function which is null for |x| < alpha
    and is a Lorentzian function (x = cost * x^-2) for |x| > beta.
    The function and its derivative are continuous everywhere.

    For a non-negative coordinate, the tail is zero below alpha, follows a smooth
    polynomial transition from alpha to beta and is proportional to x^-2 from
    beta onwards. XpLsf supplies absolute offsets to this function.
    """

    def __init__(self, alpha, beta):
        """Calculate tail constants for the transition boundaries.

        Args:
            alpha (float): Non-negative coordinate where the transition starts.
            beta (float): Coordinate where the inverse-square part starts.

        Raises:
            ValueError: beta is not greater than alpha.
        """
        if beta <= alpha:
            raise ValueError('Wrong tail parameters: beta must be greater than alpha')

        self.alpha = alpha
        self.beta = beta
        self.gamma = self.calc_tail_gamma_constants(alpha, beta)

    def tail(self, x):
        """Evaluate the tail and its first derivative with respect to the argument.

        Args:
            x (float or numpy.ndarray): Non-negative offset magnitude.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: Tail values and derivatives with
            the same shape as x. A scalar input produces zero-dimensional arrays.
            The caller uses the value component when reconstructing the LSF.
        """
        x = np.asarray(x)
        t = np.zeros_like(x, dtype=float)
        dt_du = np.zeros_like(x, dtype=float)

        # Condition 1: x < alpha
        mask1 = x < self.alpha
        t[mask1] = 0.0
        dt_du[mask1] = 0.0

        # Condition 2: alpha <= x < beta
        mask2 = (x >= self.alpha) & (x < self.beta)
        z = x[mask2] - self.alpha
        z2 = z ** 2
        gamma0, gamma1 = self.gamma[0], self.gamma[1]
        t[mask2] = z2 * z * (gamma0 + gamma1 * z)
        dt_du[mask2] = z2 * (3.0 * gamma0 + 4.0 * gamma1 * z)

        # Condition 3: x >= beta
        mask3 = x >= self.beta
        inv_x2 = 1 / x[mask3] ** 2
        t[mask3] = self.gamma[2] * inv_x2
        dt_du[mask3] = -2.0 * t[mask3] / x[mask3]

        # If x was originally a scalar, return scalars; otherwise, return arrays
        if np.isscalar(x):
            return t.item(), dt_du.item()
        return t, dt_du

    @staticmethod
    def calc_tail_gamma_constants(a, b):
        """Calculate the polynomial and inverse-square tail constants.

        Args:
            a (float): Tail onset coordinate alpha.
            b (float): Outer-tail coordinate beta, greater than a.

        Returns:
            list[float]: c1, c2 and c3. In the transition, the value is
            (x-a)^3 * (c1 + c2*(x-a)); in the outer tail it is c3/x^2.
        """
        s = b - a
        s2 = s ** 2
        s3 = s2 * s
        s4 = s3 * s
        q1, q2, q3, q4 = s3, s4, 3 * s2, 4 * s3
        r1, r2 = 1, -2 / b
        det = q1 * q4 - q2 * q3

        c = (q4 * r1 - q2 * r2) / det
        d = (-q3 * r1 + q1 * r2) / det
        norm = 1 / (b + s4 * (0.25 * c + 0.2 * s * d))

        c1 = norm * c
        c2 = norm * d
        c3 = norm * b * b

        return [c1, c2, c3]
