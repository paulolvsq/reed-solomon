"""
@package reed_solomon
@brief Reed-Solomon error correction, demonstrated on damaged images.

Read the modules in this order to follow the theory:

1. reed_solomon.galois: arithmetic on bytes, the field GF(2^8)
2. reed_solomon.polynomial: polynomials over that field
3. reed_solomon.codec: encoder and decoder
4. reed_solomon.interleaver: spreads local damage over all codewords
5. reed_solomon.protection: applies the code to the pixels of an image
6. reed_solomon.damage, reed_solomon.images, reed_solomon.cli: demonstration tools
"""

from .codec import DecodeError, ReedSolomon
from .galois import GF256
from .protection import Metadata, RepairResult, protect, repair

## @brief Public interface of the package.
__all__ = [
    "GF256",
    "DecodeError",
    "Metadata",
    "ReedSolomon",
    "RepairResult",
    "protect",
    "repair",
]
