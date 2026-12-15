"""Turn sampled energy-flux spectra into simulated DR4 XP coefficients.

Each instrument model maps photon flux through its response, dispersion and
line spread function (LSF), then projects the result onto the configured XP
bases. The ensemble supplies mean coefficients and their covariance. The
final table includes coefficient errors, correlations and provenance metadata.
"""
from pathlib import Path
from typing import Union, Optional, Any

import numpy as np
from numpy import dtype, ndarray

from gaiaxpy.core.config_dispatcher import SimulatorDispatcher
from gaiaxpy.core.custom_errors import InvalidBandError
from gaiaxpy.core.generic_functions import (cast_output, lower_correlation_from_covariance, parse_band,
                                            validate_simulator_sampling)
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.input_validator import validate_explicit_save_options, validate_overwrite
from gaiaxpy.core.nature import HC
from gaiaxpy.core.output_metadata import OUTPUT_METADATA_KEY
from gaiaxpy.core.release_resolution import parse_release
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.input_reader.input_correction import anti_correct_data
from gaiaxpy.input_reader.input_reader import InputReader
from gaiaxpy.output.continuous_spectra_data import ContinuousSpectraData
from gaiaxpy.simulator.data import iter_photon_spectra
from gaiaxpy.simulator.metadata import build_simulator_metadata
from gaiaxpy.simulator.miog_engine import MiogEngine
from gaiaxpy.simulator.model import InstrumentModel
from gaiaxpy.simulator.sample_density import SampleDensity
from gaiaxpy.simulator.util.basis_function_util import BasisFunctionUtil
from gaiaxpy.simulator.util.flux_rebinner import FluxRebinner
from gaiaxpy.simulator.util.utils import read_yaml
from gaiaxpy.simulator.wavelength_density import WavelengthDensity
from gaiaxpy.spectrum.spectral_energy_distribution import SpectralEnergyDistribution


def simulate(input_object: Union[Path, 'pd.DataFrame', 'pd.Series', str], sampling: 'np.ndarray',
             band: Optional[str] = None,
             output_path: Union[Path, str] = '.', output_file: str = 'simulator_output', output_format: str = None,
             save_file: bool = True, release: str = RELEASES.dr4, *, apply_coefficient_correction: bool = True,
             disable_info: bool = False, overwrite="yes"):
    """Simulate DR4 BP/RP coefficients from sampled energy-flux spectra.

    Each input spectrum is evaluated with an ensemble of instrument models.
    Their mean coefficients form the output; variation across the ensemble
    supplies the coefficient errors and correlations.

    See 'Montegriffo, P., et al. (2026). Gaia Data Release 4: External calibration of BP/RP
    low-resolution spectroscopic data' for reference.

    Args:
        input_object (str, pathlib.Path, pandas.DataFrame or pandas.Series): Table
            containing unique source_id values and a flux array per source, or
            a single spectrum row as a Series. Flux samples
            use W nm^-1 m^-2. Each flux array must be one-dimensional, contain
            real numbers and have the same length as sampling. Supported files include
            CSV, ECSV, FITS, XML/VOTable and Parquet, with the compressed inputs
            supported by InputReader. flux_error is not used. Source-ID lists,
            tuples and Archive queries are not supported by this operation.
        sampling (numpy.ndarray): One-dimensional wavelength grid in nm, with
            at least two strictly increasing positions in [300, 1200]. All input flux
            arrays use this grid. Input flux is rebinned onto the fixed model
            grids: 310–1000 nm for BP and 580–1200 nm for RP, both in 1 nm steps.
            The rebinner assigns zero to interpolation points outside the input
            wavelength range.
        band (str or None): 'bp' or 'rp', ignoring case. None simulates both
            photometers, with BP columns before RP columns.
        output_path (str or pathlib.Path): Destination directory when saving.
            Defaults to the current directory.
        output_file (str): Filename stem without an extension. Defaults to
            'simulator_output'. Existing output files are overwritten by default.
        output_format (str or None): 'csv', 'ecsv', 'fits', 'parquet' or 'xml'
            (VOTable), ignoring case and an initial dot. If omitted, use the
            underlying input format; .csv.gz input therefore selects CSV.
            DataFrame input defaults to CSV. Avro is available for internal use.
        overwrite (str): 'yes' or 'y' replaces existing files (default: 'yes').
            'no' or 'n' raises FileExistsError if any output exists. 'ask' prompts
            once before replacing existing files. Values are case-insensitive.
            Declining skips saving. With save_file=False, 'ask' emits a warning unless disable_info=True.
        save_file (bool): Save the coefficient table and metadata. Defaults to
            True. False returns the same calculated results without writing.
        release (str): Gaia release to simulate. Only 'dr4' is supported, which
            is also the default.
        apply_coefficient_correction (bool): Whether to subtract the coefficient
            corrections from the simulated XP coefficients, consistently with the
            corrections applied by :func:`~gaiaxpy.calibrator.calibrator.calibrate`,
            :func:`~gaiaxpy.converter.converter.convert` and
            :func:`~gaiaxpy.generator.generator.generate` in the opposite direction.
            If False, the simulated coefficients are returned without this adjustment.
            Defaults to True.
        disable_info (bool): Suppress routine reading, progress and saving
            messages. Defaults to False; warnings and errors remain visible.

    Returns:
        tuple[pandas.DataFrame, numpy.ndarray]: Simulated coefficients in input
        source order, and the supplied wavelength grid in nm. For each selected
        band, the table contains <band>_n_parameters, <band>_standard_deviation,
        <band>_coefficients, <band>_coefficient_errors and
        <band>_coefficient_correlations. Correlations contain the packed lower
        triangle, excluding the diagonal. The standard deviation is set to 1.0
        so that the coefficient errors and correlations reproduce the ensemble
        covariance. The gaiaxpy_metadata attr records configuration files, bands,
        the package version and the output correction.

    Raises:
        ValueError: Sampling is missing, out of order or outside the accepted
            range; source IDs repeat; the release is not DR4; or saving options
            are invalid. Input or model dimension errors may also raise ValueError.
        TypeError: sampling is not a NumPy array.
        InvalidBandError: A band label is not recognised.
        InvalidReleaseError: A release label is not recognised.
        FileNotFoundError: An input or required configuration file is missing.

    Notes:
        By default, before returning or saving, GaiaXPy subtracts the bundled DR4 coefficient
        correction. This approximates the inverse of InputReader's correction,
        with at most one retry if the estimated magnitude changes correction
        bin. The two operations may not cancel exactly near bin boundaries.
        Error columns and the standard deviation are retained during subtraction.
    """
    overwrite = validate_overwrite(overwrite)
    return _simulate(input_object, sampling, band=band, output_path=output_path, output_file=output_file,
                     output_format=output_format, save_file=save_file, release=release,
                     disable_info=disable_info, overwrite=overwrite,
                     apply_coefficient_correction=apply_coefficient_correction)


def compute_k_basis(sampling: np.ndarray, band: Optional[str] = None, release: str = RELEASES.dr4, *,
                    return_ensemble: bool = False, disable_info: bool = False):
    """Compute the linear mapping from sampled energy flux to DR4 XP coefficients.

    Args:
        sampling (numpy.ndarray): Input wavelengths in nm, as in
            :func:`~gaiaxpy.simulator.simulator.simulate`.
        band (str or None): 'bp' or 'rp', ignoring case; None selects both.
        release (str): Gaia release. Only 'dr4' is supported.
        return_ensemble (bool): Return individual model matrices instead of their mean.
            Defaults to False.
        disable_info (bool): Suppress model evaluation progress bars.

    Returns:
        dict[str, numpy.ndarray]: Matrices indexed by lower-case band. Each mean
        matrix has shape (n_coefficients, n_samples). With return_ensemble=True,
        the shape is (n_models, n_coefficients, n_samples), in distinct model order.
        Multiplication by an energy-flux vector (W nm^-1 m^-2) yields XP coefficients.

    Notes:
        The matrices reproduce simulate with apply_coefficient_correction=False,
        up to floating-point rounding. The magnitude-dependent additive correction
        is not part of this linear mapping.
    """
    band, release = validate_k_basis_params(band, release, return_ensemble, sampling)
    config_files = SimulatorDispatcher().build(release)
    basis_util = BasisFunctionUtil(config_files['basis_config'])
    bases = read_yaml(config_files['ext_bases'], key='extlsf')
    result = {}
    for selected_band in (BANDS if band is None else (band,)):
        model = InstrumentModel(config_files['model'][selected_band])
        model_sampling, xp_design = basis_util.get_configuration(model.band, SampleDensity.HALFPIX)
        wavelength = getattr(WavelengthDensity, f'{model.band}_WAVE').get_wavelength()
        engine = MiogEngine(model, bases, xp_design, (model_sampling, wavelength), False,
                            disable_info=disable_info)
        projection = engine.get_projection_matrix(model.band, return_ensemble)
        rebinning = FluxRebinner(wavelength).compute_rebinning_matrix(sampling)
        # Sparse multiplication acts on the final wavelength axis of each matrix.
        shape = projection.shape[:-1] + (sampling.size,)
        mapped = (rebinning.T @ projection.reshape(-1, wavelength.size).T).T.reshape(shape)
        result[str(selected_band).lower()] = mapped * (sampling / HC)
    return result


def validate_k_basis_params(band: str | None, release: str, return_ensemble: bool,
                            sampling: ndarray[tuple[Any, ...], dtype[Any]]) -> tuple[None | str | list, str]:
    validate_simulator_sampling(sampling)
    band = parse_band(band) if band else band
    if band is not None and band not in list(BANDS):
        raise InvalidBandError(band)
    release = parse_release(release)
    if release != RELEASES.dr4:
        raise ValueError('The simulator tool is only implemented for DR4 data')
    if not isinstance(return_ensemble, bool):
        raise TypeError("The value of 'return_ensemble' must be a boolean.")
    return band, release


def _simulate(input_object: Union[Path, 'pd.DataFrame', 'pd.Series', str], sampling: 'np.ndarray',
              input_model: Optional[Union[Path, str]] = None,
              band: Optional[str] = None, output_path: Union[Path, str] = '.', output_file: str = 'simulator_output',
              output_format: Optional[str] = None, save_file: bool = True, release: str = RELEASES.dr4,
              parallel: bool = True, disable_info: bool = False, overwrite="yes",
              apply_coefficient_correction: bool = True):
    """Run the simulator with optional model and execution overrides.

    Args:
        input_object (str, pathlib.Path, pandas.DataFrame or pandas.Series): Sampled spectra,
            as accepted by simulate.
        sampling (numpy.ndarray): Input wavelengths in nm, matching each flux
            array. Uses the same requirements as simulate.
        input_model (str, pathlib.Path or None): Single-record Avro instrument
            ensemble. Its band is used when band is None; an explicitly supplied
            band must agree. None selects the bundled model or models.
        band (str or None): 'bp', 'rp' or both through None. An input_model
            selects only the band stored in that file.
        output_path (str or pathlib.Path): Destination directory. Defaults to '.'.
        output_file (str): Filename stem. Defaults to 'simulator_output'.
        output_format (str or None): Output format, resolved as in simulate.
        save_file (bool): Save the result and metadata. Defaults to True.
        release (str): Requested release. Only 'dr4' is supported.
        parallel (bool): Evaluate ensemble members through joblib when True,
            or sequentially when False. Defaults to True.
        apply_coefficient_correction (bool): Subtract the bundled correction,
            as in :func:`~gaiaxpy.simulator.simulator.simulate`.
        disable_info (bool): Suppress routine messages and progress bars.

    Returns:
        tuple[pandas.DataFrame, numpy.ndarray]: The same coefficient table,
        metadata and input wavelength grid described by simulate.

    Raises:
        ValueError: An explicit band disagrees with input_model. Validation,
            reading, calculation and saving errors follow simulate.
    """
    band, overwrite, release = validate_simulate_params(apply_coefficient_correction, band, output_file, output_format,
                                                        overwrite, release, sampling, save_file)

    input_data, extension, release = InputReader(input_object, _simulate, truncation=False, input_correction=False,
                                                 release=release, disable_info=disable_info).read()

    output_format = ContinuousSpectraData.validate_output_format(output_format, extension, save_file, output_file)
    duplicated = input_data['source_id'].duplicated(keep=False)
    if duplicated.any():
        duplicate_ids = input_data.loc[duplicated, 'source_id'].unique().tolist()
        raise ValueError(f'Simulator input source_id values must be unique. Duplicate IDs: {duplicate_ids}')

    input_spectra = [SpectralEnergyDistribution(source_id, sampling, flux)
                     for source_id, flux in zip(input_data['source_id'], input_data['flux'])]

    config_files = SimulatorDispatcher().build(release)
    basis_util = BasisFunctionUtil(config_files['basis_config'])
    bases = read_yaml(config_files['ext_bases'], key='extlsf')

    if input_model:
        models = [input_model]
        model = InstrumentModel(models[0])
        model_band = str(model.band).lower()
        if band is None:
            pass
        elif model_band != band:
            raise ValueError(f'The band selected does not match the band of the input model for model band {model_band}'
                             f' and band {band}.')
    elif band:
        models = [config_files['model'][band]]
    else:
        models = [config_files['model'][BANDS.bp], config_files['model'][BANDS.rp]]

    from pandas import DataFrame as pdDf

    output_df = pdDf({'source_id': input_data['source_id']})
    processed_bands = []

    for model_path in models:
        model = InstrumentModel(model_path)
        model_band = model.band
        processed_bands.append(str(model_band).lower())

        model_sampling, xp_design = basis_util.get_configuration(model_band, SampleDensity.HALFPIX)

        model_attr = f'{model_band}_WAVE'
        instr_model_wavelength = getattr(WavelengthDensity, model_attr).get_wavelength()

        spd_data = iter_photon_spectra(input_spectra, instr_model_wavelength)

        engine = MiogEngine(model, bases, xp_design, (model_sampling, instr_model_wavelength), parallel,
                            disable_info=disable_info)

        results = list(engine.apply(spd_data, model_band))

        coefficients = [item.coefficients for item in results]
        covariances = [item.covariance for item in results]

        col_band = str(model_band).lower()
        # MIOG provides coefficients and their covariance matrix, but no independent least-squares standard deviation.
        # A stdev of 1.0 is used that the to preserve the MIOG covariance.
        output_df[f'{col_band}_n_parameters'] = [len(value) for value in coefficients]
        output_df[f'{col_band}_standard_deviation'] = 1.0
        output_df[f'{col_band}_coefficients'] = coefficients
        output_df[f'{col_band}_coefficient_errors'] = [np.sqrt(np.diag(covariance)) for covariance in covariances]
        output_df[f'{col_band}_coefficient_correlations'] = [lower_correlation_from_covariance(covariance) for
                                                             covariance in covariances]

    output_columns = ['source_id']
    for model_band in processed_bands:
        col_band = str(model_band).lower()
        output_columns.extend([f'{col_band}_n_parameters', f'{col_band}_standard_deviation'])
    output_columns.extend(f'{model_band}_coefficients' for model_band in processed_bands)
    for b in processed_bands:
        output_columns.extend([f'{b}_coefficient_errors', f'{b}_coefficient_correlations'])
    output_df = output_df[output_columns]

    applied_correction_files = []
    if apply_coefficient_correction:
        output_df = anti_correct_data(output_df, applied_files=applied_correction_files)
    output_df = cast_output(output_df)

    output_df.attrs[OUTPUT_METADATA_KEY] = build_simulator_metadata(
        release, config_files, models, processed_bands, applied_correction_files,
        apply_coefficient_correction=apply_coefficient_correction)

    output_data = ContinuousSpectraData(output_df)
    output_data.save(save_file=save_file, output_path=output_path, output_file=output_file, output_format=output_format,
                     extension=extension, disable_info=disable_info, overwrite=overwrite)

    return output_df, sampling


def validate_simulate_params(apply_coefficient_correction: bool, band: str | None, output_file: str,
                             output_format: str | None, overwrite: str, release: str,
                             sampling: ndarray[tuple[Any, ...], dtype[Any]], save_file: bool) -> tuple[
    None | str | list | Any, str | list | None | Any, str]:
    overwrite = validate_overwrite(overwrite)
    if not isinstance(apply_coefficient_correction, bool):
        raise TypeError(f"The value of 'apply_coefficient_correction' must be a boolean, but is {type(apply_coefficient_correction).__name__}")
    band = parse_band(band) if band else band
    if band is not None and band not in list(BANDS):
        raise InvalidBandError(band)

    release = parse_release(release)
    if release != RELEASES.dr4:
        raise ValueError('The simulator tool is only implemented for DR4 data')

    validate_simulator_sampling(sampling)
    validate_explicit_save_options(save_file, output_file, output_format)

    return band, overwrite, release
