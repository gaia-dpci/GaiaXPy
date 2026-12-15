"""Evaluate instrument ensembles and summarise coefficient vectors per source."""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from gaiaxpy.core.generic_variables import pbar_colour
from gaiaxpy.simulator.data import SimulatedSpectrum
from gaiaxpy.simulator.instrument.xp_engine import XpEngine


class MiogEngine:
    """Calculate mean coefficients and covariance across instrument models.

    Each ensemble member is applied to every source. Source order is restored
    when building the final list of SimulatedSpectrum objects.
    """

    def __init__(self, model, bases, xp_design, sampling_wavelength, parallel, *, disable_info=False):
        """Prepare the instrument engine and distinct parameter sets.

        Args:
            model (InstrumentModel): One photometer's ensemble and model metadata.
            bases (dict): LSF configuration containing mean and bases entries.
            xp_design (numpy.ndarray): Pseudo-inverse design matrix with shape
                (n_coefficients, n_pseudo_wavelengths).
            sampling_wavelength (tuple[numpy.ndarray, numpy.ndarray]): Pseudo-wavelength
                positions and instrument wavelengths in nm.
            parallel (bool): Use joblib for ensemble-member evaluation when True.
            disable_info (bool): Suppress the parameter progress bar.
        """
        self.engine = XpEngine(model, bases, xp_design, sampling_wavelength)
        self.parameters = list(model.iter_parameters())
        self.parallel = parallel
        self.disable_info = disable_info

    def get_projection_matrix(self, band, return_ensemble=False):
        """Return the mean or individual photon-flux projection matrices."""
        matrices = []
        total = None
        for params in tqdm(self.parameters, desc=f"Evaluating {str(band).lower()} models",
                           colour=pbar_colour, disable=self.disable_info):
            matrix = self.engine.set_parameters(params).get_projection_matrix()
            if return_ensemble:
                matrices.append(matrix)
            elif total is None:
                total = matrix
            else:
                total += matrix
        if not self.parameters:
            raise ValueError('The instrument ensemble contains no parameter sets.')
        return np.stack(matrices) if return_ensemble else total / len(self.parameters)

    def internal_apply(self, data, band):
        """Select parallel or sequential ensemble evaluation.

        Args:
            data (iterable of InputSpectrum): Rebinned spectra with unique source IDs.
            band (object): Photometer label used in the progress message.

        Returns:
            iterator: Pairs of source ID and a list of coefficient vectors, one per
            distinct ensemble member.
        """
        if self.parallel:
            return self.apply_parallel(data, band)
        else:
            return self.apply_sequential(data, band)

    def apply_parallel(self, data, band):
        """Evaluate ensemble members through joblib and group results by source.

        Args:
            data (iterable of InputSpectrum): Rebinned spectra with unique source IDs.
            band (object): Photometer label used in the progress message.

        Returns:
            iterator: Pairs of source ID and coefficient vectors in parameter order.

        Notes:
            Uses joblib's default process backend and n_jobs=-1. The instrument
            engine is mutable; this method is designed for process-based workers.
        """
        aux_dict = {}
        id_spd_list = [(element.source_id, element.photon_flux) for element in data]

        # Avoid passing self to joblib as in that case it will capture all of self
        engine = self.engine

        # Function to handle the inner loop (process id_spd_list for each parameter)
        def process_parameter(params, _id_spd_list):
            """Evaluate one parameter set for all supplied source/flux pairs."""
            engine.set_parameters(params)
            local_result = {}
            for __id, spd in _id_spd_list:
                if __id not in local_result:
                    local_result[__id] = []
                local_result[__id].append(engine.get_value(spd))
            return local_result

        # Parallelise over parameters and process id_spd_list for each set of parameters
        results = Parallel(n_jobs=-1)(delayed(process_parameter)(params, id_spd_list) for params in
                                      tqdm(self.parameters, desc=f"Processing {str(band).lower()} parameters",
                                           colour=pbar_colour, disable=self.disable_info))
        # Combine results into aux_dict
        for result in results:
            for _id, values in result.items():
                if _id not in aux_dict:
                    aux_dict[_id] = []
                aux_dict[_id].extend(values)

        return ((_id, result) for _id, result in aux_dict.items())

    def apply_sequential(self, data, band):
        """Evaluate every parameter set in one process and group by source.

        Args:
            data (iterable of InputSpectrum): Rebinned spectra with unique source IDs.
            band (object): Photometer label used in the progress message.

        Returns:
            iterator: Pairs of source ID and coefficient vectors in parameter order.
        """
        aux_dict = {}
        id_spd_list = [(element.source_id, element.photon_flux) for element in data]
        for params in tqdm(self.parameters, desc=f"Evaluating {str(band).lower()} models", colour=pbar_colour,
                           disable=self.disable_info):
            self.engine.set_parameters(params)
            for _id, spd in id_spd_list:
                current_id = aux_dict.get(_id, [])
                result = self.engine.get_value(spd)
                current_id.append(result)
                aux_dict[_id] = current_id
        return ((_id, result) for _id, result in aux_dict.items())

    def apply(self, data, band):
        """Return ensemble statistics in the supplied source order.

        Args:
            data (iterable of InputSpectrum): Rebinned spectra with unique source IDs.
            band (object): Photometer label used in the progress message.

        Returns:
            list[SimulatedSpectrum]: Mean coefficient vectors and sample covariance
            matrices, calculated using a divisor of n_models - 1. At least two
            distinct ensemble members are needed for a finite sample covariance.
            The simulator's output correction is applied later.
        """
        data = list(data)
        results = dict(self.internal_apply(data, band))

        output = []
        for spd in data:
            values = results[spd.source_id]
            mean = np.mean(values, axis=0)
            centered = np.vstack(values) - mean
            cov = centered.T @ centered / (len(values) - 1)
            output.append(SimulatedSpectrum(spd.source_id, mean, cov))

        return output
