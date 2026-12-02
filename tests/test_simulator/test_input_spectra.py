import numpy as np
import pytest

from gaiaxpy.simulator.data import iter_photon_spectra
from gaiaxpy.simulator.util.flux_rebinner import FluxRebinner
from gaiaxpy.spectrum.spectral_energy_distribution import SpectralEnergyDistribution


def test_photon_spectra_match_conversion_and_rebinning():
    sampling = np.array([400.0, 500.0, 600.0])
    instrument_sampling = np.array([425.0, 525.0, 625.0])

    flux = np.array([1.0, 2.0, 3.0])
    spectra = [SpectralEnergyDistribution(123, sampling, flux)]

    result = list(iter_photon_spectra(spectra, instrument_sampling))

    expected_converted = (flux * sampling) / 1.9864458571489287E-16
    expected_rebinned = FluxRebinner(instrument_sampling)(sampling, expected_converted)

    assert len(result) == 1
    assert result[0].source_id == 123

    np.testing.assert_allclose(result[0].photon_flux, expected_rebinned)


@pytest.mark.parametrize('source_ids', [[30, 10, 20],
                                        [9007199254740993, 9007199254740995, 9007199254740997]])
def test_photon_spectra_preserve_source_order_and_ids(source_ids):
    sampling = np.array([400.0, 500.0, 600.0])
    instrument_sampling = np.array([425.0, 525.0])

    flux_arrays = np.arange(1.0, 10.0).reshape(3, 3)
    spectra = [SpectralEnergyDistribution(source_id, sampling, flux)
               for source_id, flux in zip(source_ids, flux_arrays, strict=True)]

    result = list(iter_photon_spectra(spectra, instrument_sampling))

    assert [element.source_id for element in result] == source_ids
