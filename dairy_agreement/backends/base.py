"""Backend protocol for the stratified agreement kernel.

Two orthogonal implementations live here:

``HashBackend``   留样编码 -> 最新记录 的哈希表 + 每 (大区, 产品线) 实时四格增量计数.
                 单笔仲裁 O(1)，批算为纯 Python 稠密循环；哈希表与对象头抬高内存。

``ColumnBackend`` 按大区紧致排布的位压缩列存.  批算为向量化导入，堆内存低；
                 仲裁命中仅重算该大区位段，单笔耗时随该区留样条数增长。

Both are exact: they keep, per 留样编码, the record with the greatest
:func:`dairy_agreement.model.ordering_key` and expose identical cell counts.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Protocol, Tuple

from ..metrics import CellCounts
from ..model import Sample

Bucket = Tuple[object, object]  # (region, line)


class Backend(Protocol):
    name: str

    def ingest(self, sample: Sample) -> bool: ...

    def ingest_many(self, samples: Iterable[Sample]) -> int: ...

    def region_strata(self, region: object) -> Dict[object, CellCounts]: ...

    def all_regions(self) -> List[object]: ...

    def stratum_counts(self) -> Dict[Bucket, CellCounts]: ...

    def live_count(self) -> int: ...


def empty_cells() -> List[int]:
    return [0, 0, 0, 0]


def as_counts(arr) -> CellCounts:
    return (int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3]))
