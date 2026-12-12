"""Path 1 — 哈希表联动各产品线实时四格增量计数.

``code -> latest record`` 哈希表 + 每 ``(region, line)`` 桶的四格实时计数。
单笔推送/仲裁是常数步改账：命中即扣旧格、加新格，因此单条仲裁极快（微秒级）。
代价是哈希表与每条记录的元组/对象头抬高堆内存，批算导入也偏慢——与列存路径
恰好相反。
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Tuple

from ..metrics import CellCounts
from ..model import Sample, ordering_key
from .base import Bucket, as_counts

# record tuple layout: (order_key, cell, bucket)
_Record = Tuple[tuple, int, Bucket]


class HashBackend:
    name = "hash"

    __slots__ = ("_records", "_counts", "_dirty", "_rank_cache")

    def __init__(self) -> None:
        self._records: Dict[object, _Record] = {}
        self._counts: Dict[Bucket, List[int]] = {}
        self._dirty: set = set()
        self._rank_cache: Dict[Bucket, int] = {}

    # ------------------------------------------------------------------ #
    def ingest(self, sample: Sample) -> bool:
        """Apply one push.  Returns ``True`` iff the settled state changed."""

        code = sample.code
        cell = sample.cell
        bucket = (sample.region, sample.line)
        key = ordering_key(sample.version, cell, sample.region, sample.line)

        old = self._records.get(code)
        if old is not None and old[0] >= key:
            return False

        counts = self._counts
        if old is not None:
            arr = counts.get(old[2])
            if arr is not None:
                arr[old[1]] -= 1
                if not (arr[0] or arr[1] or arr[2] or arr[3]):
                    del counts[old[2]]
            self._dirty.add(old[2][0])

        arr = counts.get(bucket)
        if arr is None:
            arr = [0, 0, 0, 0]
            counts[bucket] = arr
        arr[cell] += 1
        self._records[code] = (key, cell, bucket)
        self._dirty.add(bucket[0])
        return True

    def ingest_many(self, samples: Iterable[Sample]) -> int:
        records = self._records
        counts = self._counts
        dirty = self._dirty
        rank_cache = self._rank_cache
        changed = 0
        for sample in samples:
            code = sample.code
            cell = sample.judge_a + 2 * sample.judge_b
            region = sample.region
            line = sample.line
            bucket = (region, line)
            rank = rank_cache.get(bucket)
            if rank is None:
                from ..model import stable_label_rank
                rank = stable_label_rank(region, line)
                rank_cache[bucket] = rank
            key = (sample.version, cell, rank)
            old = records.get(code)
            if old is not None:
                if old[0] >= key:
                    continue
                arr = counts.get(old[2])
                if arr is not None:
                    arr[old[1]] -= 1
                    if not (arr[0] or arr[1] or arr[2] or arr[3]):
                        del counts[old[2]]
                dirty.add(old[2][0])
            arr = counts.get(bucket)
            if arr is None:
                arr = [0, 0, 0, 0]
                counts[bucket] = arr
            arr[cell] += 1
            records[code] = (key, cell, bucket)
            dirty.add(region)
            changed += 1
        return changed

    # ------------------------------------------------------------------ #
    def region_strata(self, region: object) -> Dict[object, CellCounts]:
        out: Dict[object, CellCounts] = {}
        for (reg, line), arr in self._counts.items():
            if reg == region:
                out[line] = as_counts(arr)
        return out

    def all_regions(self) -> List[object]:
        seen: Dict[object, None] = {}
        for (reg, _line) in self._counts:
            seen.setdefault(reg, None)
        return list(seen)

    def stratum_counts(self) -> Dict[Bucket, CellCounts]:
        return {b: as_counts(arr) for b, arr in self._counts.items()}

    def live_count(self) -> int:
        return len(self._records)

    # -- dirty-region tracking (for lazy per-region rescoring) ------------- #
    def dirty_regions(self) -> set:
        return self._dirty

    def mark_clean(self, region: object) -> None:
        self._dirty.discard(region)

    def clear_dirty(self) -> None:
        self._dirty.clear()
