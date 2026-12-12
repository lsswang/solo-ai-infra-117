"""Backends for the stratified agreement kernel.

* :class:`~dairy_agreement.backends.hash_backend.HashBackend` — 哈希表实时增量.
* :class:`~dairy_agreement.backends.column_backend.ColumnBackend` — 位压缩列存.

Both satisfy the :class:`~dairy_agreement.backends.base.Backend` protocol and
settle on the *same* per-stratum cell counts for the same stream.
"""

from .base import Backend, Bucket
from .hash_backend import HashBackend
from .column_backend import ColumnBackend

__all__ = ["Backend", "Bucket", "HashBackend", "ColumnBackend"]
