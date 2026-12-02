from dataclasses import replace

import numpy as np
import pytest

from gaiaxpy.xp_epoch_spectra import (Calibration, CalibrationLibrary, CcdGate, EpochBasis, EpochScaledBasesModel,
                                      EpochSpectrum, InstrumentModel, LinearSourceModel, SourceUpdate, XpType,
                                      XpWindowClass)


class PolynomialBasis(EpochBasis):
    """Phi_k(pwl) = ((pwl - center) / scale)**k, k = 0..degree. Used to give the recovery tests a
    well-conditioned, easy-to-reason-about EpochBasis independent of the real B-spline knots."""

    def __init__(self, degree: int, center: float = 30.0, scale: float = 30.0):
        self.degree = degree
        self.center = center
        self.scale = scale

    @property
    def n_bases(self) -> int:
        return self.degree + 1

    def evaluate(self, pwl: np.ndarray, epoch: EpochSpectrum) -> np.ndarray:
        x = (pwl - self.center) / self.scale
        return np.vstack([x ** k for k in range(self.degree + 1)])


def _transit_id(obmt50_multiplier: int, fov_value: int = 1, row_value: int = 5) -> int:
    # See gaiaxpy.xp_epoch_spectra.satellite.transit_id / tests/conftest.py's SYNTHETIC_TRANSIT_ID: obmt50
    # must be a multiple of 4096 for a clean round trip.
    obmt50_value = obmt50_multiplier * 4096
    return (obmt50_value << 5) | (fov_value << 15) | (row_value << 12)


def _build_epoch(transit_id: int, pwl: np.ndarray, flux: np.ndarray, flux_error: np.ndarray | None = None,
                 **kwargs) -> EpochSpectrum:
    defaults = {'xp': XpType.BP, 'window_class': XpWindowClass.TWO_D, 'gate': CcdGate.NONE, 'ac_win_centre': 0.1,
                'ac_ce': 0.01, 'ac_rate': 0.0, 'obs_ars': 30.0}
    defaults.update(kwargs)
    return EpochSpectrum(transit_id=transit_id, pwl=pwl, flux=flux,
                         flux_error=flux_error if flux_error is not None else np.full(len(pwl), 0.1), **defaults)


def _design_rows(instrument_model: InstrumentModel, calibration: Calibration, bases: EpochBasis,
                 epoch: EpochSpectrum) -> np.ndarray:
    a = instrument_model.evaluate(calibration, epoch.pwl, ac_pos=epoch.ac_win_centre, al_ce=epoch.al_ce,
                                  ac_ce=epoch.ac_ce, ac_rate=epoch.ac_rate)
    all_pwls = instrument_model.get_all_neighbour_samples_pwls(epoch.pwl)
    phi = bases.evaluate(all_pwls, epoch)
    return a @ phi.T


def _simulate(instrument_model: InstrumentModel, calibration: Calibration, bases: EpochBasis, transit_id: int,
              true_coefficients: np.ndarray, n_samples: int = 60, scale: float = 1.0, ) -> EpochSpectrum:
    pwl = np.arange(n_samples, dtype=float)
    placeholder = _build_epoch(transit_id, pwl, flux=np.zeros(n_samples))
    rows = _design_rows(instrument_model, calibration, bases, placeholder)
    return replace(placeholder, flux=scale * (rows @ true_coefficients))


@pytest.fixture
def library(instrument_model: InstrumentModel, calibration: Calibration) -> dict[XpType, CalibrationLibrary]:
    return {XpType.BP: CalibrationLibrary(xp=XpType.BP, model=instrument_model, calibrations=[calibration])}


@pytest.mark.parametrize('weighted', [True, False])
def test_linear_source_model_recovers_known_coefficients(instrument_model: InstrumentModel, calibration: Calibration,
                                                         library: dict[XpType, CalibrationLibrary], weighted: bool) \
        -> None:
    bases = PolynomialBasis(degree=2)
    true_coefficients = np.array([1.0, 0.5, -0.2])
    epochs = [_simulate(instrument_model, calibration, bases, _transit_id(12345 + i), true_coefficients) for i
              in range(3)]

    model = LinearSourceModel(bases)
    source_update = SourceUpdate(epochs, model, library)
    source_data = source_update.solve(weighted=weighted)

    assert model.coefficients is not None
    np.testing.assert_allclose(model.coefficients, true_coefficients, atol=1e-8)
    np.testing.assert_allclose(model.apply(source_data), source_data.target_flux, atol=1e-8)
    assert source_update.get_source_data() is source_data


def test_linear_source_model_excludes_outlier_samples(instrument_model: InstrumentModel, calibration: Calibration,
                                                      library: dict[XpType, CalibrationLibrary]) -> None:
    bases = PolynomialBasis(degree=2)
    true_coefficients = np.array([1.0, 0.5, -0.2])
    epoch = _simulate(instrument_model, calibration, bases, _transit_id(12345), true_coefficients)

    # Corrupt one sample's flux and flag it as an outlier: it must not perturb the fit.
    corrupted_flux = epoch.flux.copy()
    corrupted_flux[10] = 1e6
    corrupted_epoch = replace(epoch, flux=corrupted_flux, masked_samples=np.array([10]))

    model = LinearSourceModel(bases)
    SourceUpdate([corrupted_epoch], model, library).solve()

    np.testing.assert_allclose(model.coefficients, true_coefficients, atol=1e-8)


def test_missing_calibration_epoch_is_skipped(instrument_model: InstrumentModel, calibration: Calibration,
                                              library: dict[XpType, CalibrationLibrary]) -> None:
    bases = PolynomialBasis(degree=2)
    true_coefficients = np.array([1.0, 0.5, -0.2])
    good_epoch = _simulate(instrument_model, calibration, bases, _transit_id(12345), true_coefficients)
    # row_value=1 has no matching Calibration in `library` (which only covers ROW5).
    unmatched_epoch = _simulate(instrument_model, calibration, bases, _transit_id(99, row_value=1), true_coefficients)

    model = LinearSourceModel(bases)
    source_data = SourceUpdate([good_epoch, unmatched_epoch], model, library).solve()

    assert source_data.epochs == [good_epoch]
    np.testing.assert_allclose(model.coefficients, true_coefficients, atol=1e-8)


def test_too_few_samples_per_epoch_is_skipped(instrument_model: InstrumentModel, calibration: Calibration,
                                              library: dict[XpType, CalibrationLibrary]) -> None:
    bases = PolynomialBasis(degree=2)
    true_coefficients = np.array([1.0, 0.5, -0.2])
    good_epoch = _simulate(instrument_model, calibration, bases, _transit_id(12345), true_coefficients)
    sparse_epoch = replace(
        _simulate(instrument_model, calibration, bases, _transit_id(23456), true_coefficients),
        masked_samples=np.arange(59)  # only 1 sample left
    )

    model = LinearSourceModel(bases)
    source_update = SourceUpdate([good_epoch, sparse_epoch], model, library, min_samples_per_epoch=5)
    source_data = source_update.solve()

    assert source_data.epochs == [good_epoch]


def test_too_few_surviving_epochs_raises(instrument_model: InstrumentModel, calibration: Calibration,
                                         library: dict[XpType, CalibrationLibrary]) -> None:
    bases = PolynomialBasis(degree=2)
    true_coefficients = np.array([1.0, 0.5, -0.2])
    epoch = _simulate(instrument_model, calibration, bases, _transit_id(12345), true_coefficients)

    model = LinearSourceModel(bases)
    source_update = SourceUpdate([epoch], model, library, min_num_epochs=2)
    with pytest.raises(ValueError, match='min_num_epochs'):
        source_update.solve()


def test_source_data_bookkeeping(instrument_model: InstrumentModel, calibration: Calibration,
                                 library: dict[XpType, CalibrationLibrary]) -> None:
    bases = PolynomialBasis(degree=2)
    true_coefficients = np.array([1.0, 0.5, -0.2])
    epoch0 = _simulate(instrument_model, calibration, bases, _transit_id(12345), true_coefficients)
    epoch1 = replace(_simulate(instrument_model, calibration, bases, _transit_id(23456), true_coefficients),
                     masked_samples=np.array([0, 1]))

    model = LinearSourceModel(bases)
    source_data = SourceUpdate([epoch0, epoch1], model, library).solve()

    assert source_data.epochs == [epoch0, epoch1]
    assert np.count_nonzero(source_data.epoch_index == 0) == 60
    assert np.count_nonzero(source_data.epoch_index == 1) == 58
    epoch1_samples = source_data.sample_index[source_data.epoch_index == 1]
    assert 0 not in epoch1_samples and 1 not in epoch1_samples


def test_epoch_scaled_bases_model_recovers_predicted_flux(instrument_model: InstrumentModel, calibration: Calibration,
                                                          library: dict[XpType, CalibrationLibrary]) -> None:
    bases = PolynomialBasis(degree=2)
    true_coefficients = np.array([1.0, 0.5, -0.2])
    true_scales = [1.0, 2.0, 0.5]
    epochs = [_simulate(instrument_model, calibration, bases, _transit_id(12345 + i), true_coefficients,
                        scale=true_scales[i]) for i in range(3)]

    model = EpochScaledBasesModel(bases)
    source_update = SourceUpdate(epochs, model, library)
    source_data = source_update.solve()

    assert model.n_epochs == 3
    assert model.epochs == epochs
    # Individual scales/coefficients are only defined up to a common scale factor; check the
    # (identifiable) predicted flux instead.
    np.testing.assert_allclose(model.apply(source_data), source_data.target_flux, atol=1e-6)

    # sample() should be internally consistent with the model's own (arbitrarily-scaled) fitted
    # state, per its documented formula.
    for i, epoch in enumerate(epochs):
        expected = model.scales[i] * (model.coefficients @ bases.evaluate(epoch.pwl, epoch))
        np.testing.assert_allclose(model.sample(epoch.pwl, epoch), expected, atol=1e-8)


def test_source_update_builds_expected_numeric_design_matrix(instrument_model: InstrumentModel,
                                                             calibration: Calibration,
                                                             library: dict[XpType, CalibrationLibrary]) -> None:
    """Check Eq. 2's design rows against values derived by hand for the simple instrument fixture."""
    bases = PolynomialBasis(degree=2)
    pwl = np.array([10.0, 11.0, 12.0])
    epoch = _build_epoch(_transit_id(12345), pwl, flux=np.array([100.0, 200.0, 300.0]),
                         flux_error=np.array([1.0, 2.0, 4.0]))
    model = LinearSourceModel(bases)
    source_update = SourceUpdate([epoch], model, library)

    source_data, flux_error = source_update._build_source_data()

    expected_design_matrix = np.array([[5.0, -10.0 / 3.0, 67.0 / 30.0],
                                       [5.0, -19.0 / 6.0, 121.0 / 60.0],
                                       [5.0, -3.0, 163.0 / 90.0]])
    np.testing.assert_allclose(source_data.design_matrix, expected_design_matrix, rtol=0.0, atol=1e-14)
    np.testing.assert_array_equal(source_data.target_flux, np.array([100.0, 200.0, 300.0]))
    np.testing.assert_array_equal(flux_error, np.array([1.0, 2.0, 4.0]))
    np.testing.assert_array_equal(source_data.epoch_index, np.array([0, 0, 0]))
    np.testing.assert_array_equal(source_data.sample_index, np.array([0, 1, 2]))
