"""Store calibration libraries in HDF5 and read selected parameter rows on demand."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Self

import h5py
import numpy as np

from gaiaxpy.core.output_metadata import collect_config_metadata
from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum
from gaiaxpy.xp_epoch_spectra.calibration.calibration import Calibration
from gaiaxpy.xp_epoch_spectra.calibration.calibration_library import CalibrationLibrary
from gaiaxpy.xp_epoch_spectra.calibration.gbin_loader import _load_calibration_libraries
from gaiaxpy.xp_epoch_spectra.calibration.instrument_model import InstrumentModel
from gaiaxpy.xp_epoch_spectra.calibration.lsq_solution import LsqSolution
from gaiaxpy.xp_epoch_spectra.satellite import CcdGate, CcdRow, Fov, XpType, XpWindowClass
from gaiaxpy.xp_epoch_spectra.satellite import fov as decode_fov
from gaiaxpy.xp_epoch_spectra.satellite import obmt as decode_obmt
from gaiaxpy.xp_epoch_spectra.satellite import row as decode_row

# Small, always-eagerly-loaded per-calibration fields (the selector fields plus the LsqSolution
# scalars). Only `parameters`/`formal_errors` (the bulk of the data) are read lazily, one row
# at a time.
_EAGER_INT_FIELDS = ('obmt_min', 'obmt_max', 'fov', 'row', 'window_class', 'gate')
_EAGER_SOLUTION_INT_FIELDS = ('degrees_of_freedom', 'number_of_parameters', 'number_of_measurements',
                              'number_of_rejected_measurements')
_EAGER_SOLUTION_FLOAT_FIELDS = ('standard_deviation', 'chi_squared')


def write_calibration_libraries_hdf5(libraries: dict[XpType, CalibrationLibrary], hdf5_path: str | Path) -> None:
    """Write in-memory libraries in the layout used by LazyCalibrationLibrary.

    Args:
        libraries (dict[XpType, CalibrationLibrary]): Libraries indexed by photometer.
            Each is stored in a top-level group named after its dictionary key.
        hdf5_path (str or pathlib.Path): Destination file. An existing file is
            overwritten; parent directories must already exist.

    Returns:
        None: The HDF5 file is closed when writing finishes, including on error.

    Raises:
        OSError: The destination file cannot be created or written.

    Notes:
        The writer stores model configuration, calibration selectors, solution
        statistics and parameter arrays. It does not calculate new fit results.
    """
    with h5py.File(str(hdf5_path), 'w') as file:
        for xp, library in libraries.items():
            group = file.create_group(xp.name)
            _write_instrument_model(group, library.model)
            _write_calibrations(group, library.calibrations)


def convert_gbin_to_hdf5(gbin_path: str | Path, hdf5_path: str | Path) -> None:
    """Read a GBIN calibration file and write the HDF5 library layout.

    Args:
        gbin_path (str or pathlib.Path): Input calibration file read by the GBIN loader.
        hdf5_path (str or pathlib.Path): Destination HDF5 file. Existing contents
            are overwritten.

    Returns:
        None: Conversion first loads the GBIN libraries into memory, then writes
        them. Subsequent HDF5 loading can read parameter rows on demand.

    Raises:
        ImportError: The GBIN loader's GbinReader dependency is unavailable.
        OSError: An input file cannot be read or the destination cannot be written.
    """
    write_calibration_libraries_hdf5(_load_calibration_libraries(gbin_path), hdf5_path)


def _write_instrument_model(group: h5py.Group, model: InstrumentModel) -> None:
    """Store the model's configuration attributes and knot arrays.

    Args:
        group (h5py.Group): Photometer group in the destination file.
        model (InstrumentModel): Configuration object to copy into the new
            instrument_model subgroup.
    """
    im_group = group.create_group('instrument_model')
    im_group.attrs['n_neighbour_samples_per_side'] = model.n_neighbour_samples_per_side
    im_group.attrs['al_basis_order'] = model.al_basis_order
    im_group.attrs['ref_pwl'] = model.ref_pwl
    im_group.attrs['ac_polynomial_degree'] = model.ac_polynomial_degree
    im_group.attrs['ref_ac_coord'] = model.ref_ac_coord
    im_group.attrs['al_flux_loss_ce_polynomial_degree'] = model.al_flux_loss_ce_polynomial_degree
    im_group.attrs['ac_flux_loss_ce_polynomial_degree'] = model.ac_flux_loss_ce_polynomial_degree
    im_group.attrs['ac_flux_loss_ac_rate_polynomial_degree'] = model.ac_flux_loss_ac_rate_polynomial_degree
    im_group.attrs['ac_ce_clamping_min'] = model.ac_ce_clamping_min
    im_group.attrs['ac_ce_clamping_max'] = model.ac_ce_clamping_max
    im_group.create_dataset('neighbour_sample_location_in_sample_width',
                            data=model.neighbour_sample_location_in_sample_width)
    im_group.create_dataset('neighbour_basis_knots', data=model.neighbour_bases.knots)
    im_group.create_dataset('al_basis_knots', data=model.al_basis_knots)


def _instrument_model_from_group(im_group: h5py.Group) -> InstrumentModel:
    """Construct an InstrumentModel from a stored HDF5 subgroup.

    Args:
        im_group (h5py.Group): instrument_model subgroup written by this module.

    Returns:
        InstrumentModel: Scalar attributes converted to Python numeric types and
        dataset values read into NumPy arrays.
    """
    attrs = im_group.attrs
    return InstrumentModel(n_neighbour_samples_per_side=int(attrs['n_neighbour_samples_per_side']),
                           neighbour_sample_location_in_sample_width=
                           np.asarray(im_group['neighbour_sample_location_in_sample_width']),
                           neighbour_basis_knots=np.asarray(im_group['neighbour_basis_knots']),
                           al_basis_knots=np.asarray(im_group['al_basis_knots']),
                           al_basis_order=int(attrs['al_basis_order']),
                           ref_pwl=float(attrs['ref_pwl']), ac_polynomial_degree=int(attrs['ac_polynomial_degree']),
                           ref_ac_coord=float(attrs['ref_ac_coord']),
                           al_flux_loss_ce_polynomial_degree=int(attrs['al_flux_loss_ce_polynomial_degree']),
                           ac_flux_loss_ce_polynomial_degree=int(attrs['ac_flux_loss_ce_polynomial_degree']),
                           ac_flux_loss_ac_rate_polynomial_degree=int(attrs['ac_flux_loss_ac_rate_polynomial_degree']),
                           ac_ce_clamping_min=float(attrs['ac_ce_clamping_min']),
                           ac_ce_clamping_max=float(attrs['ac_ce_clamping_max']))


def _write_calibrations(group: h5py.Group, calibrations: list[Calibration]) -> None:
    """Write lookup fields, solution statistics and stacked parameter rows.

    Args:
        group (h5py.Group): Destination photometer group. A calibrations subgroup
            is created inside it.
        calibrations (list[Calibration]): Records in their desired storage order.
            Parameter vectors must have compatible lengths for stacking.

    Notes:
        Lookup fields and statistics use separate datasets. The parameter dataset
        is gzip-compressed and, when non-empty, chunked one calibration row at a time.
    """
    cal_group = group.create_group('calibrations')
    n = len(calibrations)
    n_params = calibrations[0].solution.parameters.size if n else 0

    cal_group.create_dataset('obmt_min', data=np.array([c.obmt_min for c in calibrations], dtype=np.int64))
    cal_group.create_dataset('obmt_max', data=np.array([c.obmt_max for c in calibrations], dtype=np.int64))
    cal_group.create_dataset('fov', data=np.array([int(c.fov) for c in calibrations], dtype=np.int8))
    cal_group.create_dataset('row', data=np.array([int(c.row) for c in calibrations], dtype=np.int8))
    cal_group.create_dataset('window_class', data=np.array([int(c.window_class) for c in calibrations], dtype=np.int8))
    cal_group.create_dataset('gate', data=np.array([int(c.gate) for c in calibrations], dtype=np.int8))

    for field_name in _EAGER_SOLUTION_INT_FIELDS:
        cal_group.create_dataset(field_name, data=np.array([getattr(c.solution, field_name) for c in calibrations],
                                                           dtype=np.int32))
    for field_name in _EAGER_SOLUTION_FLOAT_FIELDS:
        cal_group.create_dataset(field_name, data=np.array([getattr(c.solution, field_name) for c in calibrations],
                                                           dtype=np.float64))

    parameters = np.stack([c.solution.parameters for c in calibrations]) if n else np.empty((0, n_params))
    chunks = (1, n_params) if n_params else None
    cal_group.create_dataset('parameters', data=parameters, chunks=chunks, compression='gzip')


class LazyCalibrationLibrary:
    """
    Collection of instrument Calibration units for one photometer, backed by an HDF5 file written
    by `convert_gbin_to_hdf5` rather than held fully in memory (see `CalibrationSource`).

    The selector fields (`obmt_min/max, fov, row, window_class, gate`) and the small LsqSolution
    scalars are loaded eagerly and indexed (grouped by fov/row/window_class/gate, sorted by
    obmt_min within each group) for an O(log group_size) `get_calibration` lookup. Only
    `parameters`/`formal_errors` (by far the bulk of the data) are read lazily, one row at a
    time, for the single calibration unit actually selected.

    Assumes calibration validity ranges within a given (fov, row, window_class, gate) group are
    non-overlapping. If that assumption does not hold, this may return a different match than a
    linear scan would.
    """

    def __init__(self, path: str | Path, xp: XpType):
        """Open one photometer's HDF5 group and prepare its lookup index.

        Args:
            path (str or pathlib.Path): File in this module's HDF5 layout.
            xp (XpType): Photometer whose top-level group is opened.

        Notes:
            Model configuration, selectors and scalar statistics are loaded during
            construction. Parameter vectors remain file-backed until selected.
            The resolved source path and file metadata are recorded at load time.
            Use close or a context manager to release the open file.
        """
        self.xp = xp
        self._source_path = Path(path).resolve()
        self._configuration_file = collect_config_metadata([self._source_path])[0]
        self._file = h5py.File(str(path), 'r')
        group = self._file[xp.name]
        self.model = _instrument_model_from_group(group['instrument_model'])

        cal_group = group['calibrations']
        self._parameters = cal_group['parameters']
        self._eager: dict[str, np.ndarray] = {
            name: np.asarray(cal_group[name]) for name in
            (*_EAGER_INT_FIELDS, *_EAGER_SOLUTION_INT_FIELDS, *_EAGER_SOLUTION_FLOAT_FIELDS)
        }
        self._groups = _group_and_sort_by_obmt(self._eager)

    @property
    def source_path(self) -> Path:
        """Return the resolved HDF5 source path recorded when the library opened."""
        return self._source_path

    @property
    def configuration_file(self) -> dict:
        """Return a deep copy of the file identity and metadata recorded at load time.

        Changes to the returned dictionary do not alter the library's stored snapshot.
        """
        return deepcopy(self._configuration_file)

    def get_calibration(self, obmt: int, fov: Fov, row: CcdRow, window_class: XpWindowClass, gate: CcdGate) \
            -> Calibration | None:
        """Look up one matching row and read its parameter vector on demand.

        Args:
            obmt (int): Time value compared directly with stored validity bounds.
            fov (Fov): Field-of-view selector.
            row (CcdRow): CCD-row selector.
            window_class (XpWindowClass): Window-class selector.
            gate (CcdGate): Gate selector.

        Returns:
            Calibration or None: A new object for the selected row. Within a selector
            group, lookup chooses the latest start at or before obmt and checks that
            obmt is below its end. None indicates no match. This indexed lookup uses
            the non-overlapping-range assumption described in the class docstring.
        """
        key = (int(fov), int(row), int(window_class), int(gate))
        group = self._groups.get(key)
        if group is None:
            return None

        sorted_obmt_min, sorted_obmt_max, row_indices = group
        position = int(np.searchsorted(sorted_obmt_min, obmt, side='right')) - 1
        if position < 0 or not (sorted_obmt_min[position] <= obmt < sorted_obmt_max[position]):
            return None

        row_index = int(row_indices[position])
        return Calibration(obmt_min=int(sorted_obmt_min[position]),
                           obmt_max=int(sorted_obmt_max[position]),
                           fov=Fov(key[0]),
                           row=CcdRow(key[1]),
                           window_class=XpWindowClass(key[2]),
                           gate=CcdGate(key[3]),
                           solution=LsqSolution(
                               degrees_of_freedom=int(self._eager['degrees_of_freedom'][row_index]),
                               number_of_parameters=int(self._eager['number_of_parameters'][row_index]),
                               number_of_measurements=int(self._eager['number_of_measurements'][row_index]),
                               number_of_rejected_measurements=int(
                                   self._eager['number_of_rejected_measurements'][row_index]),
                               standard_deviation=float(self._eager['standard_deviation'][row_index]),
                               chi_squared=float(self._eager['chi_squared'][row_index]),
                               parameters=np.asarray(self._parameters[row_index, :])))

    def get_calibration_for_epoch_spectrum(self, epoch_spectrum: EpochSpectrum) -> Calibration | None:
        """elect the calibration unit applicable to an epoch spectrum, deriving
        obmt/fov/row from its transit id.

        Args:
            epoch_spectrum (EpochSpectrum): Transit ID, window class and gate used
                for lookup. Existing helpers decode the other selectors.

        Returns:
            Calibration or None: The matching record, or None when no row is selected.
        """
        return self.get_calibration(obmt=decode_obmt(epoch_spectrum.transit_id),
                                    fov=decode_fov(epoch_spectrum.transit_id),
                                    row=decode_row(epoch_spectrum.transit_id),
                                    window_class=epoch_spectrum.window_class,
                                    gate=epoch_spectrum.gate)

    def close(self) -> None:
        """Close this library's HDF5 handle.

        Selected Calibration objects already contain their parameter arrays. Further
        file-backed parameter reads require an open library.
        """
        self._file.close()

    def __enter__(self) -> Self:
        """Return this open library for use in a with statement."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the HDF5 handle on leaving the with block, preserving any exception."""
        self.close()


def _group_and_sort_by_obmt(eager: dict[str, np.ndarray]) -> dict[
    tuple[int, int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Group stored row indices by selectors and sort each group by start time.

    Args:
        eager (dict[str, numpy.ndarray]): Matching-length selector and validity
            arrays loaded from the HDF5 calibration group.

    Returns:
        dict: Keys are integer (fov, row, window_class, gate) tuples. Values are
        start-time arrays, end-time arrays and original row indices, all ordered
        by start time. The input arrays are not changed.
    """
    fov, row, window_class, gate = eager['fov'], eager['row'], eager['window_class'], eager['gate']
    obmt_min, obmt_max = eager['obmt_min'], eager['obmt_max']

    keys = np.stack([fov, row, window_class, gate], axis=1)
    unique_keys: set[tuple[int, int, int, int]] = {(int(k[0]), int(k[1]), int(k[2]), int(k[3])) for k in keys}

    groups: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key in unique_keys:
        mask = (fov == key[0]) & (row == key[1]) & (window_class == key[2]) & (gate == key[3])
        row_indices = np.nonzero(mask)[0]
        order = np.argsort(obmt_min[row_indices])
        row_indices = row_indices[order]
        groups[key] = (obmt_min[row_indices], obmt_max[row_indices], row_indices)
    return groups


def _load_lazy_calibration_libraries(path: str | Path) -> dict[XpType, LazyCalibrationLibrary]:
    """Open a separate library for every photometer group in an HDF5 file.

    Args:
        path (str or pathlib.Path): File written in this module's HDF5 layout.
            Each top-level group name must identify an XpType member.

    Returns:
        dict[XpType, LazyCalibrationLibrary]: Each value owns an open file handle.
        Close every library when finished, or manage each with a with statement.
    """
    with h5py.File(str(path), 'r') as file:
        xp_types = [XpType[name] for name in file]
    return {xp: LazyCalibrationLibrary(path, xp) for xp in xp_types}
