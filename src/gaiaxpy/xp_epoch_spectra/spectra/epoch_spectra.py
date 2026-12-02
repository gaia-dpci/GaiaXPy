"""Group loaded epoch spectra by source while retaining original transit order."""
from itertools import islice

from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum


class EpochSpectra(dict[int, list[EpochSpectrum]]):
    """Store source IDs and their epoch-spectrum lists using a dictionary interface.

    Ordinary dictionary access is preserved. Archive loaders can also record
    source/transit pairs separately in transit_keys, including transits with
    neither photometer available. Dictionary changes do not automatically
    update that separate record.
    """

    def __init__(self, *args, **kwargs):
        """Initialise the mapping using the same arguments as dict.

        When the first positional argument is another EpochSpectra, copy its
        transit_keys into an independent list. Other input mappings start with
        no recorded transit keys. Spectrum lists and objects are not deep-copied.
        """
        super().__init__(*args, **kwargs)
        self._transit_keys = list(args[0].transit_keys) if args and isinstance(args[0], EpochSpectra) else []

    def __getitem__(self, source_id):
        return super().__getitem__(int(source_id) if isinstance(source_id, str) else source_id)

    def get(self, source_id, default=None):
        if isinstance(source_id, str):
            try:
                source_id = int(source_id)
            except ValueError:
                return default
        return super().get(source_id, default)

    def __contains__(self, source_id):
        if isinstance(source_id, str):
            try:
                source_id = int(source_id)
            except ValueError:
                return False
        return super().__contains__(source_id)

    @property
    def transit_keys(self) -> tuple[tuple[int, int], ...]:
        """Return recorded (source_id, transit_id) pairs as an immutable tuple.

        Order follows the selected Archive rows, including rows with neither
        photometer available. Only loaders that record transit keys populate this
        sequence; it is not reconstructed from the dictionary contents.
        """
        return tuple(self._transit_keys)

    def _record_transit(self, source_id: int, transit_id: int):
        """Append a source/transit pair without sorting or removing duplicates."""
        self._transit_keys.append((source_id, transit_id))

    def get_transit(self, transit_id: int | str) -> tuple[int, list[EpochSpectrum]] | None:
        """Find a transit by ID without knowing its source ID.

        Returns:
            (source_id, spectra) where spectra contains the available BP/RP
            EpochSpectrum objects, or None if the transit is not present.
        """
        transit_id = int(transit_id)
        for source_id, spectra in self.items():
            matching = [epoch for epoch in spectra if epoch.transit_id == transit_id]
            if matching:
                return source_id, matching
        for source_id, recorded_id in self._transit_keys:
            if recorded_id == transit_id and source_id in self:
                return source_id, []
        return None

    def copy(self):
        """Return a shallow mapping copy with an independent transit-key list.

        The two mappings share their spectrum lists and EpochSpectrum objects.
        """
        return type(self)(self)

    def __repr__(self):
        """Show the source count and up to three source IDs without expanding spectra."""
        source_ids = list(islice(self, 3))
        preview = repr(source_ids)
        if len(self) > len(source_ids):
            preview = preview[:-1] + ', ...]'
        return f'EpochSpectra(n_sources={len(self)}, source_ids={preview})'

    def _repr_pretty_(self, printer, cycle):
        # Keep IPython from recursively formatting spectrum objects and arrays.
        """Write a compact IPython representation without expanding array fields.

        Args:
            printer (object): IPython pretty printer, providing a text method.
            cycle (bool): Whether this object is already being formatted recursively.
        """
        printer.text('EpochSpectra(...)' if cycle else repr(self))
