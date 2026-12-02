from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.xp_epoch_spectra import (BSplineBasis, EpochScaledBasesModel, LinearSourceModel, ScaledBasis, SourceUpdate,
                                      XpType, evaluate_aij, load_epoch_spectra, load_calibration_libraries)
from tests.files.epoch import CALIBRATION_DIR, CALIBRATION_HDF5, EPOCH_CSV, EPOCH_GBIN, EPOCH_INPUT, STELLAR_SOURCE_ID

# These tests require the local epoch-spectrum and calibration test data.
pytestmark = pytest.mark.epoch

for required_path in [EPOCH_INPUT, CALIBRATION_DIR]:
    if not required_path.exists():
        pytest.skip("XpEpochSpectra test data are not available", allow_module_level=True)

try:
    from tests.files.xp_epoch_spectra_vars.vars import CSV_TRANSIT_0, SSO_SOURCE_ID
except ImportError:
    CSV_TRANSIT_0 = None
    SSO_SOURCE_ID = None

BP_KNOTS = np.array([0.0, 0.0, 0.0, 0.0, 4.0, 8.0, 11.2, 13.450, 15.838, 18.133, 20.366, 22.553,
                     24.706, 26.833, 28.939, 31.028, 33.104, 35.167, 37.220, 39.265, 42.320,
                     44.348, 46.371, 48.390, 50.404, 52.495, 55.247, 56.624, 59.0, 59.0, 59.0, 59.0])

RP_KNOTS = np.array([0.0, 0.0, 0.0, 0.0, 4.0, 7.4, 9.8, 11.8, 13.8, 15.8, 17.8, 19.8, 21.8, 23.8,
                     25.8, 27.8, 29.8, 31.8, 33.8, 35.8, 37.8, 39.8, 41.8, 43.8, 45.8, 47.8, 49.8,
                     51.8, 53.8, 56.0, 59.0, 59.0, 59.0, 59.0])

BASIS_DEGREE = 3


def _require(path: Path) -> Path:
    """Return a required input path, failing if it does not exist."""
    assert path.exists(), f"Required epoch input not found: {path}"
    return path


@pytest.fixture(scope="module")
def calibrations():
    return load_calibration_libraries(_require(CALIBRATION_HDF5))


@pytest.fixture
def stellar_epochs(anonymised_dr4_solution_id):
    return load_epoch_spectra(_require(EPOCH_CSV), source_ids=[STELLAR_SOURCE_ID])[STELLAR_SOURCE_ID]


def test_instrument_calibration_notebook_manual_reconstruction_matches_source_update(calibrations,
                                                                                     stellar_epochs) -> None:
    """From instrument_calibration_demo.ipynb."""
    epoch = next(e for e in stellar_epochs if e.xp == XpType.BP)
    library = calibrations[epoch.xp]

    calibration_explicit = library.get_calibration(obmt=epoch.obmt, fov=epoch.fov, row=epoch.row,
                                                   window_class=epoch.window_class, gate=epoch.gate)
    calibration_convenience = library.get_calibration_for_epoch_spectrum(epoch)

    assert calibration_explicit is not None
    assert calibration_convenience is not None

    assert ((calibration_explicit.obmt_min, calibration_explicit.obmt_max, calibration_explicit.fov,
             calibration_explicit.row, calibration_explicit.window_class, calibration_explicit.gate) ==
            (calibration_convenience.obmt_min, calibration_convenience.obmt_max, calibration_convenience.fov,
             calibration_convenience.row, calibration_convenience.window_class, calibration_convenience.gate))

    np.testing.assert_allclose(calibration_explicit.solution.parameters, calibration_convenience.solution.parameters,
                               rtol=0.0, atol=0.0)

    a_matrix = library.model.evaluate(calibration_explicit, epoch.pwl, ac_pos=epoch.ac_win_centre, al_ce=epoch.al_ce,
                                      ac_ce=epoch.ac_ce, ac_rate=epoch.ac_rate)
    neighbour_pwls = library.model.get_all_neighbour_samples_pwls(epoch.pwl)

    assert neighbour_pwls.shape[0] == a_matrix.shape[1]

    bp_epochs = [e for e in stellar_epochs if e.xp == XpType.BP]
    model = LinearSourceModel(ScaledBasis(BSplineBasis(BP_KNOTS, degree=BASIS_DEGREE)))

    source_data = SourceUpdate(bp_epochs, model, calibrations).solve()

    predicted_library = model.apply(source_data)

    basis_values = model.bases.evaluate(neighbour_pwls, epoch)
    design_rows_manual = a_matrix @ basis_values.T
    predicted_manual = design_rows_manual @ model.coefficients

    epoch_position = source_data.epochs.index(epoch)
    rows_for_epoch = source_data.epoch_index == epoch_position
    sample_positions = source_data.sample_index[rows_for_epoch]

    np.testing.assert_allclose(design_rows_manual[sample_positions], source_data.design_matrix[rows_for_epoch],
                               rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(predicted_manual[sample_positions], predicted_library[rows_for_epoch], rtol=1e-13,
                               atol=1e-13)


def test_evaluate_aij_matches_notebook_instrument_model_evaluation(calibrations, stellar_epochs) -> None:
    """The public a_ij API reproduces the direct instrument-model path used in the notebooks."""
    result = evaluate_aij(_require(EPOCH_CSV), calibrations)
    result = result[result["source_id"] == STELLAR_SOURCE_ID]

    assert not result.empty
    assert result["transit_id"].is_unique

    rows_by_transit = result.set_index("transit_id")

    for epoch in stellar_epochs:
        assert epoch.transit_id in rows_by_transit.index

        library = calibrations[epoch.xp]
        calibration = library.get_calibration_for_epoch_spectrum(epoch)
        assert calibration is not None

        # This is the direct route used by the instrument-calibration notebook:
        # select the calibration, evaluate the instrument model, and obtain the
        # pseudo-wavelength sampling corresponding to the columns of a_ij.
        expected_aij = library.model.evaluate(calibration, epoch.pwl, ac_pos=epoch.ac_win_centre, al_ce=epoch.al_ce,
                                              ac_ce=epoch.ac_ce, ac_rate=epoch.ac_rate)
        expected_neighbour_pwls = library.model.get_all_neighbour_samples_pwls(epoch.pwl)

        prefix = "bp" if epoch.xp == XpType.BP else "rp"
        actual_aij = rows_by_transit.loc[epoch.transit_id, f"{prefix}_a_ij"]
        actual_neighbour_pwls = rows_by_transit.loc[epoch.transit_id, f"{prefix}_pwl_neighbour"]

        assert actual_aij.shape == (epoch.pwl.size, actual_neighbour_pwls.size)

        np.testing.assert_allclose(actual_aij, expected_aij, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(actual_neighbour_pwls, expected_neighbour_pwls, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("prefix", "expected_values", "expected_pwl", "expected_min", "expected_max", "expected_norm"),
    [
        (
                "bp",
                {
                    (0, 22): -560268713950.4929,
                    (0, 23): 361732413893.06995,
                    (30, 82): -2.365142798262695,
                    (30, 83): 3.088808610128214,
                    (59, 141): 4.218711431776272,
                    (59, 147): -4.098345495439967,
                    (59, 166): 0.02087756963746835,
                },
                np.array([-13.761, 6.697999999999999, 27.655999999999995, 48.614, 69.073]),
                -560268713950.4929,
                361732413893.06995,
                785541221398.7906,
        ),
        (
                "rp",
                {
                    (0, 22): 17.348724112491325,
                    (0, 23): -18.596984690801325,
                    (30, 83): -4.5254695659734505,
                    (30, 84): 5.533236829892909,
                    (59, 138): 0.5615479918980051,
                    (59, 145): -0.5771175216615749,
                    (59, 166): 1.1741039911808259e-05,
                },
                np.array([-11.301, 9.199, 30.199, 51.199, 71.699]),
                -18.596984690801325,
                17.348724112491325,
                67.81193052798535,
        ),
    ],
)
def test_evaluate_aij_saved_numeric_results(mocker, calibrations, prefix,
                                            expected_values, expected_pwl,
                                            expected_min, expected_max, expected_norm) -> None:
    """Freeze representative a_ij values from the trusted DR4 epoch/calibration inputs."""
    mocker.patch('gaiaxpy.input_reader.input_reader.get_release_from_data', return_value=RELEASES.dr4)

    result = evaluate_aij(_require(EPOCH_CSV), calibrations)
    result = result[result["source_id"] == STELLAR_SOURCE_ID]

    row = result[result[f"{prefix}_a_ij"].notna()].iloc[0]
    if CSV_TRANSIT_0 is not None:
        assert row["transit_id"] == CSV_TRANSIT_0

    aij = row[f"{prefix}_a_ij"]
    neighbour_pwls = row[f"{prefix}_pwl_neighbour"]

    assert aij.shape == (60, 167)
    assert neighbour_pwls.shape == (167,)

    # Values deliberately sample the first, middle and final rows, including
    # the largest-magnitude entries. This makes the regression independent of
    # model.evaluate() while also detecting orientation/indexing changes.
    for (i, j), expected in expected_values.items():
        np.testing.assert_allclose(aij[i, j], expected, rtol=1e-12, atol=1e-14)

    np.testing.assert_allclose(neighbour_pwls[[0, 41, 83, 125, 166]], expected_pwl, rtol=0.0,
                               atol=1e-13)
    np.testing.assert_allclose(np.min(aij), expected_min, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.max(aij), expected_max, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(aij), expected_norm, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(("xp", "knots"), [(XpType.BP, BP_KNOTS), (XpType.RP, RP_KNOTS)])
def test_source_update_notebook_predictions_are_numerically_self_consistent(calibrations,
                                                                            stellar_epochs,
                                                                            xp: XpType, knots: np.ndarray) -> None:
    """From source_update_demo.ipynb, both photometers."""
    xp_epochs = [e for e in stellar_epochs if e.xp == xp]

    assert xp_epochs

    model = EpochScaledBasesModel(ScaledBasis(BSplineBasis(knots, degree=BASIS_DEGREE)))

    source_data = SourceUpdate(xp_epochs, model, calibrations).solve()

    predicted = model.apply(source_data)

    assert predicted.shape == source_data.target_flux.shape
    assert model.scales is not None
    assert model.coefficients is not None

    # Rebuild the model prediction explicitly from the fitted coefficients and per-epoch scales
    expected = (source_data.design_matrix @ model.coefficients) * model.scales[source_data.epoch_index]

    np.testing.assert_allclose(predicted, expected, rtol=1e-13, atol=1e-13, )

    # Reproduce the notebook's per-epoch curves and verify that all numerical model outputs are finite
    for i, epoch in enumerate(source_data.epochs):
        rows = source_data.epoch_index == i
        sample_positions = source_data.sample_index[rows]
        order = np.argsort(sample_positions)

        sampled = model.sample(epoch.pwl[sample_positions][order], epoch)

        # sample() is the intrinsic source spectrum at PWL, whereas the
        # fitted rows include convolution with the instrument model.
        assert np.all(np.isfinite(sampled))
        assert np.all(np.isfinite(predicted[rows][order]))

    residuals = predicted - source_data.target_flux

    assert np.all(np.isfinite(residuals))


def test_sso_source_update_notebook_saved_numeric_results(calibrations) -> None:
    """Reproduce the numerical summary saved in sso_source_update_demo.ipynb."""
    if SSO_SOURCE_ID is None:
        pytest.skip("Private SSO source ID is not available")

    gbin_path = _require(EPOCH_GBIN)

    try:
        from gaiaxpy.xp_epoch_spectra.spectra import load_epoch_spectra_from_gbin
    except ImportError as exc:  # pragma: no cover - private dependency
        pytest.skip(f"Gbin support is unavailable: {exc}")

    try:
        epochs = load_epoch_spectra_from_gbin(gbin_path, source_ids=[SSO_SOURCE_ID])[SSO_SOURCE_ID]
    except ImportError as exc:  # pragma: no cover - private dependency
        pytest.skip(f"Gbin support is unavailable: {exc}")

    assert len(epochs) == 12

    expected = {
        XpType.BP: {"n_rows": 307, "residual_mean": -0.04861792, "residual_std": 1.73091541, "target_mean": 0.58627286,
                    "target_std": 2.17697625, "knots": BP_KNOTS},
        XpType.RP: {"n_rows": 317, "residual_mean": -0.03047309, "residual_std": 1.91684345, "target_mean": 1.10514818,
                    "target_std": 2.49050287, "knots": RP_KNOTS}
    }

    for xp, reference in expected.items():
        xp_epochs = [e for e in epochs if e.xp == xp]

        model = EpochScaledBasesModel(ScaledBasis(BSplineBasis(reference["knots"], degree=BASIS_DEGREE)))

        source_data = SourceUpdate(xp_epochs, model, calibrations).solve()

        predicted = model.apply(source_data)
        residuals = predicted - source_data.target_flux

        assert len(source_data.target_flux) == reference["n_rows"]

        # The notebook saved these values to four decimal places. Half a
        # unit in the final printed decimal is therefore the tightest
        # meaningful tolerance for these particular reference values.
        atol = 5e-9

        assert np.isclose(residuals.mean(), reference["residual_mean"], rtol=0.0, atol=atol)
        assert np.isclose(residuals.std(), reference["residual_std"], rtol=0.0, atol=atol)
        assert np.isclose(source_data.target_flux.mean(), reference["target_mean"], rtol=0.0, atol=atol)
        assert np.isclose(source_data.target_flux.std(), reference["target_std"], rtol=0.0, atol=atol)
