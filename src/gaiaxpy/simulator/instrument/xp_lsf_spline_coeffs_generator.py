"""Generate wavelength-dependent core and tail coefficients for the LSF."""
import numpy as np

from gaiaxpy.simulator.instrument.lsf_basis import evaluate_lsf_mean, evaluate_right_bases


class XpLsfSplineCoeffsGenerator:
    """Combine the mean LSF coefficients with a model member's basis weights."""

    def __init__(self, model, bases, w):
        """Evaluate fixed wavelength bases and retain the required coefficient subset.

        Args:
            model (InstrumentModel): Numbers of left, right and mean LSF bases.
            bases (dict): LSF configuration with mean and bases entries.
            w (numpy.ndarray): One-dimensional instrument wavelengths in nm.

        Notes:
            The configuration may contain more left bases than the model uses.
            Only the leading model.num_lsf_left_basis_functions entries are retained.
        """
        self.n_l = model.num_lsf_left_basis_functions
        self.n_r = model.num_lsf_right_basis_functions
        self.n_wave = w.size

        # The S-spline info for left GPCA matrix
        self.left = bases['bases']['left']

        # The right GPCA matrix interpolation
        self.right = evaluate_right_bases(bases['bases']['right'], self.n_r, w)

        self.mean = evaluate_lsf_mean(bases['mean'], model.num_lsf_mean_basis_functions, w)

        self.n_coeff = self.left['dof']

        # As a note: The bases file can contain more left basis functions than this particular model uses
        # The original implementation only used the first self.n_l of them
        self.left_coeffs = np.asarray(self.left['coeffs'], dtype=float)[:self.n_l * self.n_coeff].reshape(self.n_l,
                                                                                                          self.n_coeff)
        self.left_tail_pos_coeffs = np.asarray(self.left['tailPosCoeffs'], dtype=float)[:self.n_l]
        self.left_tail_neg_coeffs = np.asarray(self.left['tailNegCoeffs'], dtype=float)[:self.n_l]

        self.value = None

    def set_parameters(self, p):
        """Combine basis weights, add the mean and normalise each wavelength row.

        Args:
            p (numpy.ndarray): LSF parameter vector. Its leading n_r*n_l entries
                are reshaped to (n_r, n_l); additional entries are handled by XpLsf.

        Notes:
            Each row is divided by the sum of all its core and tail coefficients.
            A zero row sum is not explicitly rejected.
        """
        p_matrix = np.asarray(p[:self.n_r * self.n_l], dtype=float).reshape(self.n_r, self.n_l)
        weights = self.right @ p_matrix

        distortion = np.empty((self.n_wave, self.n_coeff + 2), dtype=float)
        distortion[:, :self.n_coeff] = (weights @ self.left_coeffs)
        distortion[:, self.n_coeff] = (weights @ self.left_tail_pos_coeffs)
        distortion[:, self.n_coeff + 1] = (weights @ self.left_tail_neg_coeffs)

        self.value = self.mean + distortion

        # Normalise LSF rows
        self.value /= np.sum(self.value, axis=1, keepdims=True)

    def get_value(self):
        """Return current core/tail coefficients, or None before set_parameters.

        Returns:
            numpy.ndarray or None: Shape (n_wavelengths, n_coeff + 2) when evaluated.
            The final two columns contain the positive and negative tail coefficients.
        """
        return self.value
