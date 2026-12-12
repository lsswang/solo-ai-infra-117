"""Data model for dairy sensory blind-test streams.

A :class:`Sample` is one *pushed* record from the blind-test stream.  The same
留样编码 (sample code) may be pushed many times — as a redundant duplicate or as
a newer *arbitration* revision (仲裁更正版号).  The kernel keeps, per code, only
the record with the greatest :func:`ordering_key`.

Tie-break is **content based**, never arrival based: the primary key is the
revision ``version``; ties fall to the higher cell, then to a deterministic
ordering of the (region, line) labels.  Consequently the settled state does not
depend on delivery order or on how the stream is partitioned into batches
(“错序投递 / 分卷入库皆不偏移”).

``NORMAL`` encodes 正常 and ``ABNORMAL`` 疑似异味.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

NORMAL = 0
ABNORMAL = 1

# Stable label rank occupies the low 20 bits of the packed ordering key.
STABLE_RANK_BITS = 20
STABLE_RANK_MASK = (1 << STABLE_RANK_BITS) - 1
_CELL_BITS = 2
_CELL_SHIFT = STABLE_RANK_BITS
_VERSION_SHIFT = STABLE_RANK_BITS + _CELL_BITS  # 22


def stable_label_rank(region, line) -> int:
    """A fixed 20-bit rank of the ``(region, line)`` labels.

    Uses a cryptographic digest (never Python's salted ``hash``) so the value is
    identical across processes and runs, and small enough to pack beside the
    version and cell into one monotone integer.  It is the final tie-break
    between two pushes that share a code, version **and** cell; being
    content-derived it keeps the settled state independent of delivery order.
    """

    return _stable_label_rank_cached(order_component(region), order_component(line))


@lru_cache(maxsize=8192)
def _stable_label_rank_cached(rc, lc) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(repr(rc).encode("utf-8"))
    h.update(b"\x00")
    h.update(repr(lc).encode("utf-8"))
    return int.from_bytes(h.digest(), "little") & STABLE_RANK_MASK



@dataclass(frozen=True, slots=True)
class Sample:
    """One blind-test push for a single 留样.

    Parameters
    ----------
    code:
        Stable 留样编码.  Any hashable object; strings are the common case.
    version:
        Arbitration revision number (仲裁更正版号).  Higher is newer.
    region:
        品控大区 (quality-control region).
    line:
        产品线分层 (product-line stratum).
    judge_a, judge_b:
        Verdicts of 甲 / 乙 respectively, ``NORMAL`` (0) or ``ABNORMAL`` (1).
    """

    code: object
    version: int
    region: object
    line: object
    judge_a: int
    judge_b: int

    def __post_init__(self) -> None:
        if self.judge_a not in (NORMAL, ABNORMAL) or self.judge_b not in (NORMAL, ABNORMAL):
            raise ValueError("judge verdicts must be NORMAL (0) or ABNORMAL (1)")

    @property
    def cell(self) -> int:
        """0..3 cell index ``a + 2*b`` (``a``, ``b`` = 1 when the rater flags 异味)."""

        return self.judge_a + 2 * self.judge_b


class Judgment:
    """Named constructor mirroring the domain vocabulary."""

    NORMAL = NORMAL
    ABNORMAL = ABNORMAL

    @staticmethod
    def make(code, version, region, line, judge_a, judge_b) -> Sample:
        return Sample(code, version, region, line, judge_a, judge_b)


def cell_to_flags(cell: int) -> "tuple[int, int]":
    """Inverse of :attr:`Sample.cell` — return ``(judge_a, judge_b)`` flags."""

    return cell & 1, (cell >> 1) & 1


def order_component(x) -> "tuple[int, object]":
    """A deterministic, totally ordered proxy for an arbitrary region/line label.

    Only used to break ties between two records that share a code *and* version.
    Primitive labels compare by value; anything else falls back to ``repr`` so the
    ordering is stable within and across processes and independent of arrival.
    """

    if isinstance(x, bool):
        return (0, int(x))
    if isinstance(x, int):
        return (0, x)
    if isinstance(x, str):
        return (1, x)
    if isinstance(x, bytes):
        return (2, x)
    return (3, repr(x))


def ordering_key(version: int, cell: int, region, line) -> "tuple":
    """Total order over pushed records of one code: the greatest key wins.

    ``(version, cell, stable_label_rank)``.
    """

    return (int(version), int(cell), stable_label_rank(region, line))


def packed_order_key(version: int, cell: int, srank: int) -> int:
    """Monotone integer encoding of :func:`ordering_key` (for column sort keys).

    ``version`` must fit in 42 bits (raises otherwise); the result fits in a
    signed 64-bit integer so it can live in an ``array('q')`` column.
    """

    if version < 0:
        raise ValueError("version must be non-negative")
    if version >= (1 << (63 - _VERSION_SHIFT)):
        raise OverflowError("version too large for packed order key")
    if not (0 <= cell <= 3):
        raise ValueError("cell must be in 0..3")
    return (version << _VERSION_SHIFT) | (cell << _CELL_SHIFT) | srank


_CODE_KEYS = ("code", "sample_code", "sample_id", "id", "留样编码", "编码")
_VERSION_KEYS = ("version", "revision", "rev", "版号", "版本", "仲裁版号", "仲裁更正版号")
_REGION_KEYS = ("region", "area", "qc_region", "大区", "品控大区")
_LINE_KEYS = ("line", "product_line", "stratum", "产品线", "产品线分层", "分层")
_A_KEYS = ("judge_a", "a", "rater_a", "甲", "甲判定", "风味判定甲")
_B_KEYS = ("judge_b", "b", "rater_b", "乙", "乙判定", "风味判定乙")


def _first(mapping, keys):
    for k in keys:
        if k in mapping:
            return mapping[k]
    raise KeyError(f"none of {keys} present in record")


def _first_attr(obj, keys):
    for k in keys:
        if hasattr(obj, k):
            return getattr(obj, k)
    raise AttributeError(f"none of {keys} present on {type(obj).__name__}")


def _as_verdict(value) -> int:
    """Coerce a verdict to 0/1.

    Accepts 0/1 ints, bools, and common label words (正常/异味/疑似异味/normal/abnormal).
    """

    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("0", "normal", "ok", "正常", "无异味"):
            return 0
        if v in ("1", "abnormal", "bad", "异味", "疑似异味", "suspect"):
            return 1
    raise ValueError(f"cannot interpret verdict {value!r} as 0/1")


def coerce_sample(record) -> Sample:
    """Accept a :class:`Sample`, a mapping, a 6-sequence, or a duck-typed object.

    Mapping / attribute names are matched against common English, snake_case and
    Chinese variants so streams from heterogeneous upstreams ingest cleanly.
    """

    if isinstance(record, Sample):
        return record
    if isinstance(record, dict):
        return Sample(
            _first(record, _CODE_KEYS),
            int(_first(record, _VERSION_KEYS)),
            _first(record, _REGION_KEYS),
            _first(record, _LINE_KEYS),
            _as_verdict(_first(record, _A_KEYS)),
            _as_verdict(_first(record, _B_KEYS)),
        )
    if isinstance(record, (tuple, list)):
        if len(record) != 6:
            raise ValueError("a record sequence must have six fields")
        code, version, region, line, judge_a, judge_b = record
        return Sample(code, int(version), region, line, _as_verdict(judge_a), _as_verdict(judge_b))
    return Sample(
        _first_attr(record, _CODE_KEYS),
        int(_first_attr(record, _VERSION_KEYS)),
        _first_attr(record, _REGION_KEYS),
        _first_attr(record, _LINE_KEYS),
        _as_verdict(_first_attr(record, _A_KEYS)),
        _as_verdict(_first_attr(record, _B_KEYS)),
    )
