"""Evaluate Hermite or B-spline bases for response distortions."""
import numpy as np
from scipy.interpolate import BSpline, interp1d
from scipy.special import eval_hermite, gammaln

# Original model scaling table: basis count -> normalised coordinate half-width.
_HERMITE_WIDTHS = np.array([
    3.3276106e-11, 1.0, 1.5811, 2.0341, 2.4177, 2.7562, 3.0625, 3.3442, 3.6064, 3.8526, 4.0854,
    4.3067, 4.5182, 4.7209, 4.9159, 5.1041, 5.286, 5.4623, 5.6334, 5.7998, 5.9618, 6.1198, 6.274,
    6.4248, 6.5722, 6.7166, 6.8582, 6.997, 7.1332, 7.267, 7.3985, 7.5278, 7.655, 7.7802, 7.9036,
    8.0251, 8.1449, 8.263, 8.3795, 8.4944, 8.6079, 8.72, 8.8307, 8.9401, 9.0482, 9.1551, 9.2608,
    9.3654, 9.4688, 9.5711, 9.6724, 9.7727, 9.872, 9.9703, 10.0678, 10.1643, 10.2599, 10.3547,
    10.4486, 10.5417, 10.634, 10.7256, 10.8164, 10.9065, 10.9958, 11.0845, 11.1725, 11.2598,
    11.3464, 11.4324, 11.5178, 11.6026, 11.6868, 11.7704, 11.8534, 11.9358, 12.0177, 12.0991,
    12.1799, 12.2602, 12.34, 12.4193, 12.4981, 12.5765, 12.6543, 12.7317, 12.8086, 12.8851, 12.9612,
    13.0368, 13.112, 13.1867, 13.2611, 13.335, 13.4086, 13.4817, 13.5545, 13.6269, 13.6989, 13.7705
])
_HERMITE_WIDTH = interp1d(np.arange(1, len(_HERMITE_WIDTHS) + 1), _HERMITE_WIDTHS,
                          kind='linear', fill_value='extrapolate')


def evaluate_response_basis(kind, order, knots, positions):
    """Evaluate response basis functions at the supplied coordinates.

    Args:
        kind (str): 'Hermite' or 'Bspline', with the spelling used in the model.
        order (int): Number of Hermite functions, greater than one. B-spline
            evaluation uses degree 2 and derives its basis count from knots.
        knots (array-like or None): B-spline knot sequence; None uses the
            existing six-knot default. Ignored for Hermite functions.
        positions (numpy.ndarray): One-dimensional distortion coordinates.
            Hermite coordinates are scaled using the stored model-width table.

    Returns:
        numpy.ndarray: Shape (n_bases, n_positions). Hermite functions include
        Gaussian weighting and normalisation; B-splines allow extrapolation.

    Raises:
        ValueError: kind is unsupported, the Hermite count is <=1, or SciPy
            rejects the supplied knots.
    """
    positions = np.asarray(positions)
    if kind == 'Hermite':
        if order <= 1:
            raise ValueError('A set must contain more than one function')
        x = positions[np.newaxis, :] * _HERMITE_WIDTH(order)
        degrees = np.arange(order)[:, np.newaxis]
        normalisation = np.exp(-0.25 * np.log(np.pi)
                               - 0.5 * (degrees * np.log(2.0) + gammaln(degrees + 1)))
        return normalisation * eval_hermite(degrees, x) * np.exp(-0.5 * x * x)
    if kind == 'Bspline':
        if knots is None:
            knots = np.array([-1.6, -1.0, 1.0, 1.1, 1.3, 1.5])
        return BSpline(knots, np.eye(len(knots) - 3), 2, extrapolate=True)(positions).T
    raise ValueError(f'Function {kind} is not implemented.')
