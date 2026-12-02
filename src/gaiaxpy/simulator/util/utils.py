"""Read simulator configuration files and validate internal band values."""
from fastavro import reader
from yaml import load, CSafeLoader

from gaiaxpy.simulator.util.xp_ccd_type import XpCcdType


def _avro_to_list(file_path):
    """Read all records from an Avro file.

    Args:
        file_path (str or pathlib.Path): File to open in binary mode.

    Returns:
        list[dict]: Decoded records in file order. File and decoding errors are
        raised by the file reader.
    """
    with open(file_path, 'rb') as infile:
        return list(reader(infile))


def read_yaml(file_path, key=None):
    """Read a YAML document, optionally selecting one top-level entry.

    Args:
        file_path (str or pathlib.Path): YAML file to read.
        key (str or None): Top-level key to return, or None for the whole document.

    Returns:
        object: The decoded document or selected value, without extra conversion.

    Raises:
        KeyError: A supplied key is absent from the document.
        FileNotFoundError: The file does not exist. Invalid YAML is reported by
            the YAML reader.
    """
    with open(file_path, 'r') as file:
        data = load(file, Loader=CSafeLoader)
    return data[key] if key is not None else data


def validate_band(band) -> XpCcdType:
    """Require an internal BP/RP enum member and return it unchanged.

    Args:
        band (XpCcdType): Internal BP or RP identifier.

    Returns:
        XpCcdType: The supplied member.

    Raises:
        ValueError: band is not an XpCcdType member, including a string label.
    """
    if not isinstance(band, XpCcdType):
        raise ValueError(f'Variable xp should be an instance of XpCcdType, but is {type(band).__name__}')
    return band
