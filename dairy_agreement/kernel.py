"""Stratified bias-resistant agreement kernel for dairy sensory品控.

Responsibilities
----------------
* Ingest the blind-test stream, ignoring redundant re-pushes and stale
  arbitration revisions (only the newest valid version per 留样编码 survives).
* Per product line (产品线分层), compute the bias-resistant agreement coefficient
  (Gwet AC1) from the four-cell confusion counts.
* Per region (品控大区), average the product-line coefficients with **equal
  weight** ("各产品线均权汇总"), so a high-agreement 常温奶 pool can never swamp a
  small, high-risk 低温发酵乳 stratum.
* Provide exact :class:`fractions.Fraction` scores plus a single monotonically
  increasing data version for downstream consumers (the 复检台).

The kernel is intentionally backend-agnostic: pass ``backend="hash"``,
``"column"`` or an instance.  Both backends produce identical numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Iterable, List, Mapping, Optional, Tuple, Union

from .backends import ColumnBackend, HashBackend
from .backends.base import Backend
from .metrics import ac1_from_counts, ac1_ratio_from_counts
from .model import Sample, coerce_sample

_BACKENDS = {"hash": HashBackend, "column": ColumnBackend}


@dataclass(frozen=True)
class LineScore:
    line: object
    counts: tuple
    value: Fraction
    n: int


@dataclass(frozen=True)
class RegionScore:
    """Equal-weight stratified score for one 品控大区."""

    region: object
    value: Fraction
    lines: tuple            # tuple[LineScore, ...]
    n: int
    version: int

    @property
    def as_float(self) -> float:
        return float(self.value)


@dataclass(frozen=True)
class KernelSnapshot:
    """Immutable view of the whole kernel at one data ``version``."""

    version: int
    regions: Mapping[object, RegionScore]

    def total(self, region: object) -> Fraction:
        return self.regions[region].value

    def region_score(self, region: object) -> RegionScore:
        return self.regions[region]


class AgreementKernel:
    """Stratified, bias-resistant agreement engine.

    Parameters
    ----------
    backend:
        ``"hash"`` (default) or ``"column"``, or a backend instance.
    """

    def __init__(self, backend: Union[str, Backend] = "hash") -> None:
        if isinstance(backend, str):
            try:
                backend = _BACKENDS[backend]()
            except KeyError:
                raise ValueError(f"unknown backend {backend!r}; use 'hash' or 'column'")
        self._backend: Backend = backend
        self._version = 0
        # region -> RegionScore cache; a region is (re)scored iff it is absent
        # or the backend reports it dirty.  Lazy and per-region: a single-region
        # read only ever touches that region.
        self._region_cache: Dict[object, RegionScore] = {}

    # ------------------------------------------------------------------ #
    # ingestion
    # ------------------------------------------------------------------ #
    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def data_version(self) -> int:
        """Monotonic data version; advances on every accepted push."""

        return self._version

    def submit(self, sample: Union[Sample, Mapping, tuple, list]) -> bool:
        """Push one record.  Returns whether the settled state changed."""

        if not isinstance(sample, Sample):
            sample = coerce_sample(sample)
        changed = self._backend.ingest(sample)
        if changed:
            self._version += 1
        return changed

    def submit_many(self, samples: Iterable) -> int:
        """Push many records in one batch; returns the accepted-push count."""

        prepared = [s if isinstance(s, Sample) else coerce_sample(s) for s in samples]
        accepted = self._backend.ingest_many(prepared)
        if accepted:
            self._version += accepted
        return accepted

    def arbitrate(self, sample: Union[Sample, Mapping, tuple, list]) -> bool:
        """Apply a single arbitration revision (alias of :meth:`submit`)."""

        return self.submit(sample)

    # ------------------------------------------------------------------ #
    # scoring (lazy, per-region)
    # ------------------------------------------------------------------ #
    def _ensure_region(self, region) -> Optional[RegionScore]:
        """Return the cached score, recomputing iff the region is dirty."""

        dirty = self._backend.dirty_regions()
        cached = self._region_cache.get(region)
        if cached is not None and region not in dirty:
            return cached
        if cached is None and region not in dirty:
            # never scored and not dirty: it may still be unknown
            if region not in set(self._backend.all_regions()):
                return None
        score = self._score_region(region)
        if score is None:
            self._region_cache.pop(region, None)
        else:
            self._region_cache[region] = score
        self._backend.mark_clean(region)
        return score

    def _score_region(self, region) -> Optional[RegionScore]:
        strata = self._backend.region_strata(region)
        if not strata:
            return None
        # Fast path: compute each line's exact ratio without constructing a
        # Fraction; sum ratios over a common denominator once at the end.
        ratios: List[Tuple[int, int]] = []
        line_meta: List[Tuple[object, tuple, int]] = []
        total_n = 0
        for line, counts in strata.items():
            if counts[0] + counts[1] + counts[2] + counts[3] == 0:
                continue
            p, q, n = ac1_ratio_from_counts(counts)
            ratios.append((p, q))
            line_meta.append((line, counts, n))
            total_n += n
        if not ratios:
            return None
        k = len(ratios)
        line_scores = [
            LineScore(line=line, counts=counts, value=Fraction(p, q), n=n)
            for (line, counts, n), (p, q) in zip(line_meta, ratios)
        ]
        # exact equal-weight mean of the per-line AC1 values
        region_value = sum((ls.value for ls in line_scores), Fraction(0)) / k
        line_scores.sort(key=lambda ls: repr(ls.line))
        return RegionScore(
            region=region,
            value=region_value,
            lines=tuple(line_scores),
            n=total_n,
            version=self._version,
        )

    def region_scores(self) -> Dict[object, RegionScore]:
        for region in self._backend.all_regions():
            self._ensure_region(region)
        return self._region_cache

    def region_score(self, region: object) -> RegionScore:
        score = self._ensure_region(region)
        if score is None:
            raise KeyError(region)
        return score

    def total(self, region: object) -> Fraction:
        """Exact大区总分 (equal-weight mean of product-line AC1)."""

        return self.region_score(region).value

    # Chinese-annotated aliases matching the task vocabulary.
    def region_total(self, region: object) -> Fraction:
        """大区总分 (alias of :meth:`total`)."""

        return self.total(region)

    def all_totals(self) -> Dict[object, Fraction]:
        """Every region's 大区总分 at the current data version."""

        return {reg: rs.value for reg, rs in self.region_scores().items()}

    def total_float(self, region: object) -> float:
        return float(self.total(region))

    def line_scores(self, region: object) -> List[LineScore]:
        return list(self.region_score(region).lines)

    def pooled_region_ac1(self, region: object) -> Fraction:
        """Pooled (整区混算) AC1 — the masking-prone legacy view, for checks."""

        strata = self._backend.region_strata(region)
        pool = [0, 0, 0, 0]
        for counts in strata.values():
            for i in range(4):
                pool[i] += counts[i]
        return ac1_from_counts(tuple(pool)).value

    def snapshot(self) -> KernelSnapshot:
        self.region_scores()
        return KernelSnapshot(version=self._version, regions=dict(self._region_cache))

    # ------------------------------------------------------------------ #
    def counts_by_region(self, region: object) -> Dict[object, tuple]:
        return dict(self._backend.region_strata(region))

    def live_count(self) -> int:
        return self._backend.live_count()

    def regions(self) -> List[object]:
        return list(self._backend.all_regions())
