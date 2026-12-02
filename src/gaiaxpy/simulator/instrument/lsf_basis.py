"""Evaluate stored wavelength-dependent LSF bases and the mean LSF coefficients."""
import numpy as np
from numpy.polynomial import Polynomial


def evaluate_right_bases(config, n_bases, wavelength):
    """Evaluate the configured piecewise polynomials at each wavelength.

    Args:
        config (dict): Right-basis configuration containing dim, pieces, order,
            knots and the flattened polynomial coeffs.
        n_bases (int): Number of leading bases to evaluate, no larger than dim.
        wavelength (numpy.ndarray): One-dimensional wavelengths in nm. Each
            position selects a knot interval and is measured from its left knot.

    Returns:
        numpy.ndarray: Basis values with shape (n_wavelengths, n_bases).

    Raises:
        RuntimeError: n_bases exceeds the configured dimension.

    Notes:
        The first or last interval is used outside the knot range. An exact knot
        selects the interval starting there, so input must not equal the final
        knot unless the stored coefficients provide that interval.
    """
    if n_bases > config['dim']:
        raise RuntimeError(f"Number of right LSF bases exceeds {config['dim']}")
    knots = config['knots']
    order = config['order']
    stride = config['pieces'] * config['dim']
    value = np.zeros((wavelength.size, n_bases))
    for j, wave in enumerate(wavelength):
        index = np.searchsorted(knots, wave)
        if index < len(knots) and knots[index] == wave:
            left = index
        elif index >= len(knots):
            left = len(knots) - 2
        else:
            left = max(index - 1, 0)
        t = wave - knots[left]
        buffer = np.zeros(order)
        power = 1.0
        for k in range(order - 1, -1, -1):
            buffer[k] = power
            power *= t
        i0 = config['dim'] * left
        for i in range(n_bases):
            for k in range(order):
                value[j, i] += config['coeffs'][k * stride + i0 + i] * buffer[k]
    return value


def evaluate_lsf_mean(config, n_bases, wavelength):
    """Combine left and right mean bases and append the two tail coefficients.

    Args:
        config (dict): Mean configuration with left and right entries. The left
            entry supplies dof, coeffs, tailPosCoeffs and tailNegCoeffs.
        n_bases (int): Number of mean bases used by the instrument model.
        wavelength (numpy.ndarray): One-dimensional wavelengths in nm.

    Returns:
        numpy.ndarray: Shape (n_wavelengths, dof + 2). The first dof columns
        contain S-spline coefficients; the last two contain the positive and
        negative tail coefficients. Tail polynomials use increasing powers.
    """
    left = config['left']
    n_coeff = left['dof']
    value = np.zeros((wavelength.size, n_coeff + 2))
    right = evaluate_right_bases(config['right'], n_bases, wavelength)
    left_coeffs = np.array(left['coeffs']).reshape(n_bases, n_coeff)
    value[:, :n_coeff] = np.dot(right, left_coeffs)
    value[:, n_coeff] = Polynomial(left['tailPosCoeffs'])(wavelength)
    value[:, n_coeff + 1] = Polynomial(left['tailNegCoeffs'])(wavelength)
    return value
