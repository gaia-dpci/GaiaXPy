import numpy as np
import pytest

from gaiaxpy.xp_epoch_spectra import (EpochBasis, EpochScaledBasesModel, EpochSpectrum, LinearSourceModel, SourceModel)


class DummyEpochBasis(EpochBasis):
    """Minimal concrete EpochBasis used to exercise SourceModel implementations in tests."""

    def __init__(self, n_bases: int = 4):
        self._n_bases = n_bases

    @property
    def n_bases(self) -> int:
        return self._n_bases

    def evaluate(self, pwl: np.ndarray, epoch: EpochSpectrum) -> np.ndarray:
        return np.zeros((self._n_bases, len(pwl)))


def test_source_model_is_abstract() -> None:
    with pytest.raises(TypeError):
        SourceModel()  # type: ignore[abstract]


def test_linear_source_model_n_bases() -> None:
    model = LinearSourceModel(DummyEpochBasis(n_bases=5))
    assert model.n_bases == 5


def test_linear_source_model_raises_before_fit() -> None:
    model = LinearSourceModel(DummyEpochBasis(n_bases=5))
    with pytest.raises(ValueError, match='not been fitted'):
        model.apply(source_data=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='not been fitted'):
        model.sample(np.arange(5.0))


def test_epoch_scaled_bases_model_n_bases() -> None:
    model = EpochScaledBasesModel(DummyEpochBasis(n_bases=5), n_epochs=3)
    assert model.n_bases == 5


def test_epoch_scaled_bases_model_raises_before_fit() -> None:
    model = EpochScaledBasesModel(DummyEpochBasis(n_bases=5), n_epochs=3)
    with pytest.raises(ValueError, match='not been fitted'):
        model.apply(source_data=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='not been fitted'):
        model.sample(np.arange(5.0), epoch=None)


class LinearEpochBasis(EpochBasis):
    """Two simple basis functions: Phi_0=1 and Phi_1=pwl."""

    @property
    def n_bases(self) -> int:
        return 2

    def evaluate(self, pwl: np.ndarray, epoch: EpochSpectrum) -> np.ndarray:
        return np.vstack([np.ones(len(pwl)), pwl])


class ConstantEpochBasis(EpochBasis):
    @property
    def n_bases(self) -> int:
        return 1

    def evaluate(self, pwl: np.ndarray, epoch: EpochSpectrum) -> np.ndarray:
        return np.ones((1, len(pwl)))


def _source_data(design_matrix: np.ndarray, target_flux: np.ndarray, epochs: list[EpochSpectrum]):
    from gaiaxpy.xp_epoch_spectra.source_model.base import SourceEpochData

    n_rows = len(target_flux)
    return SourceEpochData(design_matrix=np.asarray(design_matrix, dtype=float),
                           target_flux=np.asarray(target_flux, dtype=float), epoch_index=np.zeros(n_rows, dtype=int),
                           sample_index=np.arange(n_rows), epochs=epochs)


def test_linear_source_model_basis_values_are_numeric(epoch_spectrum: EpochSpectrum) -> None:
    model = LinearSourceModel(LinearEpochBasis())
    pwl = np.array([0.0, 2.0, 5.0])
    expected = np.array([[1.0, 1.0, 1.0], [0.0, 2.0, 5.0], ])
    np.testing.assert_array_equal(model.basis_values(pwl, epoch_spectrum), expected)


def test_linear_source_model_fit_has_expected_coefficients(epoch_spectrum: EpochSpectrum) -> None:
    source_data = _source_data(design_matrix=np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]),
                               target_flux=np.array([2.0, 5.0, 8.0]), epochs=[epoch_spectrum])
    model = LinearSourceModel(LinearEpochBasis())

    model.fit(source_data)

    np.testing.assert_allclose(model.coefficients, np.array([2.0, 3.0]), rtol=0.0, atol=1e-14)


def test_linear_source_model_weighted_fit_uses_residual_weights(epoch_spectrum: EpochSpectrum) -> None:
    """For one constant coefficient, argmin sum((w_i*(b-y_i))**2) is 13/5 here."""
    source_data = _source_data(design_matrix=np.ones((2, 1)), target_flux=np.array([1.0, 3.0]), epochs=[epoch_spectrum])
    model = LinearSourceModel(ConstantEpochBasis())

    model.fit(source_data, weights=np.array([1.0, 2.0]))

    np.testing.assert_allclose(model.coefficients, np.array([13.0 / 5.0]), rtol=0.0, atol=1e-14)


def test_linear_source_model_apply_has_expected_flux(epoch_spectrum: EpochSpectrum) -> None:
    source_data = _source_data(design_matrix=np.array([[1.0, 2.0], [3.0, 4.0]]), target_flux=np.zeros(2),
                               epochs=[epoch_spectrum])
    model = LinearSourceModel(LinearEpochBasis(), coefficients=np.array([2.0, -1.0]))

    np.testing.assert_array_equal(model.apply(source_data), np.array([0.0, 2.0]))


def test_linear_source_model_sample_has_expected_flux(epoch_spectrum: EpochSpectrum) -> None:
    model = LinearSourceModel(LinearEpochBasis(), coefficients=np.array([2.0, 3.0]))
    pwl = np.array([0.0, 1.0, 4.0])

    np.testing.assert_array_equal(model.sample(pwl, epoch_spectrum), np.array([2.0, 5.0, 14.0]))


def test_epoch_scaled_bases_model_apply_has_expected_flux(epoch_spectrum: EpochSpectrum) -> None:
    from dataclasses import replace
    from gaiaxpy.xp_epoch_spectra.source_model.base import SourceEpochData

    second_epoch = replace(epoch_spectrum, transit_id=epoch_spectrum.transit_id + 1)
    source_data = SourceEpochData(design_matrix=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), target_flux=np.zeros(3),
                                  epoch_index=np.array([0, 1, 0]), sample_index=np.array([0, 0, 1]),
                                  epochs=[epoch_spectrum, second_epoch])
    model = EpochScaledBasesModel(LinearEpochBasis(), n_epochs=2, coefficients=np.array([2.0, -1.0]),
                                  scales=np.array([10.0, 0.5]))

    expected = np.array([0.0, 1.0, 40.0])
    np.testing.assert_array_equal(model.apply(source_data), expected)


def test_epoch_scaled_bases_model_sample_has_expected_flux(epoch_spectrum: EpochSpectrum) -> None:
    from dataclasses import replace

    second_epoch = replace(epoch_spectrum, transit_id=epoch_spectrum.transit_id + 1)
    model = EpochScaledBasesModel(LinearEpochBasis(), n_epochs=2, coefficients=np.array([2.0, 3.0]),
                                  scales=np.array([10.0, 0.5]), )
    model.epochs = [epoch_spectrum, second_epoch]
    pwl = np.array([0.0, 1.0, 4.0])

    np.testing.assert_array_equal(model.sample(pwl, second_epoch), np.array([1.0, 2.5, 7.0]), )
