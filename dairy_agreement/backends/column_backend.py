"""Path 2 — 位压缩列存按大区紧致排布.

Layout
------
Codes are interned to dense ids.  Three global, tightly packed parallel columns
hold the current *winner* of each code (bit-packed, one entry per code — not per
record):

``best_key[cid]``  int64 — packed ``(version << 22) | (cell << 20) | srank``.
``win_flat[cid]``  int32 — ``line_id * 4 + cell`` of the winning revision.

Each region owns one compact ``array('q')`` of the **distinct** code ids it
contains.  Because a 留样编码 identifies one physical sample from exactly one
(大区, 产品线), a code belongs to a single region for its whole life — the domain
invariant that makes per-region resolution exact and cheap.

Trade-off vs :class:`HashBackend`
---------------------------------
* **Batch import**: per accepted record it is a packed-key compare plus (at most)
  a few array writes — no per-bucket four-counter maintenance and no per-code
  tuple objects — so import is lighter and the heap lower.
* **Single arbitration**: the four-cell tally for the owning region is recomputed
  by gathering its distinct codes' ``win_flat`` and binning — vectorised and fast,
  but its cost grows with the region's sample count (the arbitration-time
  weakness).  The hash path amends four counters in O(1).

Correctness / determinism
-------------------------
The winner is the record with the greatest ``(version, cell, stable_label_rank)``
— exactly the hash path's ``ordering_key``.  ``stable_label_rank`` is a fixed
blake2b digest of the labels (never Python's salted ``hash``), so the settled
state is invariant to delivery order, batch partitioning and process.  Redundant
re-pushes and stale revisions are rejected in O(1) by the ``best_key`` compare
and never touch the region columns.
"""

from __future__ import annotations

import array
from typing import Dict, Iterable, List, Optional, Tuple

from ..metrics import CellCounts
from ..model import Sample, stable_label_rank

_VERSION_SHIFT = 22
_CELL_SHIFT = 20
_CELL_MASK = 3
_SRANK_MASK = (1 << 20) - 1
_VERSION_LIMIT = 1 << 41


def _pack(version: int, cell: int, srank: int) -> int:
    if version < 0 or version >= _VERSION_LIMIT:
        raise OverflowError("version out of range for packed key")
    return (version << _VERSION_SHIFT) | (cell << _CELL_SHIFT) | (srank & _SRANK_MASK)


class ColumnBackend:
    name = "column"

    __slots__ = (
        "_code_ids",
        "_next_code",
        "_line_meta",
        "_line_labels",
        "_next_line",
        "_region_codes",
        "_best_key",
        "_win_flat",
        "_cache",
        "_dirty",
        "_np",
    )

    def __init__(self) -> None:
        self._code_ids: Dict[object, int] = {}
        self._next_code = 0
        self._line_meta: Dict[Tuple[object, object], Tuple[int, int]] = {}
        self._line_labels: List[Tuple[object, object]] = []
        self._next_line = 0
        # region -> array('q') of distinct code ids (held once per region)
        self._region_codes: Dict[object, array.array] = {}
        # dense per-code winner columns
        self._best_key = array.array("q")
        self._win_flat = array.array("i")
        self._cache: Dict[object, Optional[Dict[int, List[int]]]] = {}
        self._dirty: set = set()
        try:
            import numpy as _np
            self._np = _np
        except Exception:  # pragma: no cover
            self._np = None

    # ------------------------------------------------------------------ #
    def _line_for(self, region, line) -> Tuple[int, int]:
        lk = (region, line)
        meta = self._line_meta.get(lk)
        if meta is None:
            lid = self._next_line
            meta = (lid, stable_label_rank(region, line))
            self._line_meta[lk] = meta
            self._line_labels.append(lk)
            self._next_line = lid + 1
        return meta

    def _region_codes_for(self, region) -> array.array:
        codes = self._region_codes.get(region)
        if codes is None:
            codes = array.array("q")
            self._region_codes[region] = codes
        return codes

    def _touch(self, region) -> None:
        self._cache[region] = None
        self._dirty.add(region)

    # ------------------------------------------------------------------ #
    def ingest(self, sample: Sample) -> bool:
        code = sample.code
        cid = self._code_ids.get(code)
        is_new_code = cid is None
        if is_new_code:
            cid = self._next_code
            self._code_ids[code] = cid
            self._next_code = cid + 1
            self._best_key.append(-1)
            self._win_flat.append(-1)
        lid, srank = self._line_for(sample.region, sample.line)
        cell = sample.judge_a + 2 * sample.judge_b
        key = _pack(int(sample.version), cell, srank)
        if is_new_code:
            self._region_codes_for(sample.region).append(cid)
        if key <= self._best_key[cid]:
            return False
        self._best_key[cid] = key
        self._win_flat[cid] = lid * 4 + cell
        self._touch(sample.region)
        return True

    def ingest_many(self, samples: Iterable[Sample]) -> int:
        code_ids = self._code_ids
        line_meta = self._line_meta
        line_labels = self._line_labels
        region_codes = self._region_codes
        best_key = self._best_key
        win_flat = self._win_flat
        next_code = self._next_code
        next_line = self._next_line
        touched: set = set()
        n = 0
        for sample in samples:
            code = sample.code
            cid = code_ids.get(code)
            if cid is None:
                cid = next_code
                code_ids[code] = cid
                next_code = cid + 1
                best_key.append(-1)
                win_flat.append(-1)
                region = sample.region
                codes = region_codes.get(region)
                if codes is None:
                    codes = array.array("q")
                    region_codes[region] = codes
                codes.append(cid)
            region = sample.region
            lk = (region, sample.line)
            meta = line_meta.get(lk)
            if meta is None:
                lid = next_line
                meta = (lid, stable_label_rank(region, sample.line))
                line_meta[lk] = meta
                line_labels.append(lk)
                next_line = lid + 1
            lid, rank = meta
            cell = sample.judge_a + 2 * sample.judge_b
            key = (sample.version << _VERSION_SHIFT) | (cell << _CELL_SHIFT) | (rank & _SRANK_MASK)
            if key <= best_key[cid]:
                continue  # redundant duplicate / stale revision
            best_key[cid] = key
            win_flat[cid] = lid * 4 + cell
            touched.add(region)
            n += 1
        self._next_code = next_code
        self._next_line = next_line
        for region in touched:
            self._cache[region] = None
            self._dirty.add(region)
        return n

    # ------------------------------------------------------------------ #
    def _region_counts(self, region) -> Dict[int, List[int]]:
        cached = self._cache.get(region)
        if cached is not None:
            return cached
        codes = self._region_codes.get(region)
        if not codes:
            out: Dict[int, List[int]] = {}
        elif self._np is not None:
            out = self._resolve_numpy(codes)
        else:
            out = self._resolve_python(codes)
        self._cache[region] = out
        return out

    def _resolve_python(self, codes) -> Dict[int, List[int]]:
        win_flat = self._win_flat
        out: Dict[int, List[int]] = {}
        for cid in codes:
            f = win_flat[cid]
            lid = f >> 2
            arr = out.get(lid)
            if arr is None:
                arr = [0, 0, 0, 0]
                out[lid] = arr
            arr[f & 3] += 1
        return out

    def _resolve_numpy(self, codes) -> Dict[int, List[int]]:
        np = self._np
        cid = np.frombuffer(codes, dtype=np.int64)
        # Build a transient view (released before any future append).  Caching a
        # view of a growing array would pin its buffer and break resizing.
        flat_all = np.frombuffer(self._win_flat, dtype=np.int32)
        flat = flat_all[cid]
        bc = np.bincount(flat)
        out: Dict[int, List[int]] = {}
        prev = -1
        arr = None
        for v in np.nonzero(bc)[0].tolist():
            lid, ce = divmod(v, 4)
            if lid != prev:
                arr = [0, 0, 0, 0]
                out[lid] = arr
                prev = lid
            arr[ce] = int(bc[v])
        return out

    # ------------------------------------------------------------------ #
    def region_strata(self, region: object) -> Dict[object, CellCounts]:
        per_line = self._region_counts(region)
        out: Dict[object, CellCounts] = {}
        for lid, arr in per_line.items():
            _reg, line = self._line_labels[lid]
            out[line] = (arr[0], arr[1], arr[2], arr[3])
        return out

    def all_regions(self) -> List[object]:
        return [r for r in self._region_codes if self._region_counts(r)]

    def stratum_counts(self) -> Dict[Tuple[object, object], CellCounts]:
        out: Dict[Tuple[object, object], CellCounts] = {}
        for region in self.all_regions():
            for lid, arr in self._region_counts(region).items():
                out[self._line_labels[lid]] = (arr[0], arr[1], arr[2], arr[3])
        return out

    def live_count(self) -> int:
        n = 0
        for k in self._best_key:
            if k >= 0:
                n += 1
        return n

    # -- dirty-region tracking -------------------------------------------- #
    def dirty_regions(self) -> set:
        return self._dirty

    def mark_clean(self, region: object) -> None:
        self._dirty.discard(region)

    def clear_dirty(self) -> None:
        self._dirty.clear()
