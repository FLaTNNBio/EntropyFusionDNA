"""Entropy Fusion DNA: EDS31 descriptors, Detection network, closed-set Decoder and reference-guided decoding."""
from .eds import FEATURE_NAMES, eds_matrix, eds_windows, extract_eds

__all__ = ["FEATURE_NAMES", "eds_matrix", "eds_windows", "extract_eds"]
__version__ = "2.0.0"
