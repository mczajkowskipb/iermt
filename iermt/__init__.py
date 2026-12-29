"""iERMT: incremental evolutionary relational multi-test decision tree."""
from .api import IERMTClassifier, IERMTStream
from . import continuity, transfer

__version__ = "1.0.0"
__all__ = ["IERMTClassifier", "IERMTStream", "transfer", "continuity"]
