import numpy as np

from gaiaxpy.xp_epoch_spectra import BSplineBasis

# Real BP source-model knots/degree
BP_KNOTS = np.array([0.0, 0.0, 0.0, 0.0, 4.0, 8.0, 11.2, 13.450, 15.838, 18.133, 20.366, 22.553, 24.706, 26.833,
                     28.939, 31.028, 33.104, 35.167, 37.220, 39.265, 42.320, 44.348, 46.371, 48.390, 50.404, 52.495,
                     55.247, 56.624, 59.0, 59.0, 59.0, 59.0])
BP_DEGREE = 3


def test_n_bases() -> None:
    basis = BSplineBasis(BP_KNOTS, BP_DEGREE)
    assert basis.n_bases == len(BP_KNOTS) - BP_DEGREE - 1


def test_partition_of_unity() -> None:
    basis = BSplineBasis(BP_KNOTS, BP_DEGREE)
    pwl = np.linspace(0.0, 59.0, 200)
    values = basis.evaluate(pwl)
    assert values.shape == (basis.n_bases, len(pwl))
    np.testing.assert_allclose(values.sum(axis=0), 1.0)
    assert (values >= 0).all()


def test_out_of_range_extrapolates_instead_of_raising() -> None:
    # SourceUpdate relies on this: it evaluates source-model bases at PWLs shifted by the
    # instrument model's neighbour offsets, which routinely fall outside a sample's own range.
    basis = BSplineBasis(BP_KNOTS, BP_DEGREE)
    values = basis.evaluate(np.array([-1.0, 60.0]))
    assert np.isfinite(values).all()
    # Partition of unity holds even under extrapolation for a clamped B-spline.
    np.testing.assert_allclose(values.sum(axis=0), 1.0)


def test_quadratic_single_span_has_expected_values() -> None:
    basis = BSplineBasis(np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), degree=2)
    pwl = np.array([-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5])

    expected = np.vstack([(1.0 - pwl) ** 2, 2.0 * pwl * (1.0 - pwl), pwl ** 2, ])

    np.testing.assert_allclose(basis.evaluate(pwl), expected, rtol=0.0, atol=1e-14)
