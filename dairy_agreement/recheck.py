"""品控复检台 (quality-control recheck bench).

The bench consumes the kernel's per-region total score and data version, and
combines them with two pieces of state it alone owns:

* 微生物留样封存锁 — a per-region microbial sample seal lock, and
* 资深感官评审组当班空余工位 — a shared pool of free senior-reviewer workstations.

Dispatch policy for one region
------------------------------
Let ``score`` be the region's equal-weight stratified AC1 at the *current* kernel
data version and ``red_line = 4/5`` (0.8).

* ``score >= red_line``  → 常规放行 (release, no recheck needed).
* ``score <  red_line``  → low-score alert; then
    - region sealed                          → 留样封存搁置 (HOLD),
    - else no free senior-review workstation → 无空余工位候补 (WAIT),
    - else                                   → 派发资深评审复查 (DISPATCH),
      consuming one free workstation.

A neighbor region that is not sealed and still has a free workstation is
dispatched normally, independent of other regions.

Stale-version interlock
-----------------------
The bench only acts on the kernel's *current* data version.  If it is asked to
evaluate against a different (stale / mis-bound) ``data_version`` it stays at
routine release (常规放行) rather than dispatching on outdated data — “错绑旧数据
版本停在常规放行”.

Immutable dispatch orders
-------------------------
Every DISPATCH persists an :class:`RecheckOrder` that is frozen at open time and
carries the exact score snapshot (numerator/denominator), data version, verdict
and a SHA-256 digest over those fields.  Orders are retrievable by id
(“按编号调查”) and :meth:`RecheckStation.verify_order` re-derives the digest to
detect tampering (“历史派单防改查验”).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Dict, List, Optional

from .kernel import AgreementKernel


class Outcome(str, Enum):
    RELEASE = "release"      # 常规放行
    DISPATCH = "dispatch"    # 派发资深评审复查
    HOLD = "hold"            # 留样封存搁置
    WAIT = "wait"            # 无空余工位候补


class Reason(str, Enum):
    ABOVE_RED_LINE = "above_red_line"
    STALE_VERSION = "stale_version"
    BELOW_RED_LINE = "below_red_line"
    SEALED = "sealed"
    NO_WORKSTATION = "no_workstation"


@dataclass(frozen=True)
class Decision:
    """One evaluation of a region, returned to the caller (not an order)."""

    region: object
    outcome: Outcome
    reason: Reason
    score: Fraction
    data_version: int
    order_id: Optional[str] = None

    @property
    def score_float(self) -> float:
        return float(self.score)


@dataclass(frozen=True)
class RecheckOrder:
    """Immutable 复检派单 — the complete snapshot captured at open time."""

    order_id: str
    seq: int
    region: object
    score_num: int
    score_den: int
    data_version: int
    verdict: str
    digest: str

    @property
    def score(self) -> Fraction:
        return Fraction(self.score_num, self.score_den)

    @property
    def score_float(self) -> float:
        return float(self.score)

    def canonical(self) -> str:
        return "|".join(
            [
                self.order_id,
                str(self.seq),
                repr(self.region),
                str(self.score_num),
                str(self.score_den),
                str(self.data_version),
                self.verdict,
            ]
        )


def _digest(order_without_digest_fields: "RecheckOrder") -> str:
    return hashlib.sha256(order_without_digest_fields.canonical().encode("utf-8")).hexdigest()


RED_LINE = Fraction(4, 5)


class RecheckStation:
    """复检台 — dispatches senior-review rechecks based on kernel scores."""

    def __init__(
        self,
        kernel: AgreementKernel,
        workstations: int = 1,
        red_line: Fraction = RED_LINE,
    ) -> None:
        if workstations < 0:
            raise ValueError("workstations must be non-negative")
        self._kernel = kernel
        self._free_workstations = int(workstations)
        self._red_line = Fraction(red_line)
        self._sealed: set = set()
        self._orders: Dict[str, RecheckOrder] = {}
        self._order_seq = 0

    # ------------------------------------------------------------------ #
    # seal lock (微生物留样封存锁)
    # ------------------------------------------------------------------ #
    def seal(self, region: object) -> None:
        self._sealed.add(region)

    def unseal(self, region: object) -> None:
        self._sealed.discard(region)

    def is_sealed(self, region: object) -> bool:
        return region in self._sealed

    # ------------------------------------------------------------------ #
    # senior-review workstations (资深感官评审组空余工位)
    # ------------------------------------------------------------------ #
    @property
    def free_workstations(self) -> int:
        return self._free_workstations

    def set_workstations(self, n: int) -> None:
        if n < 0:
            raise ValueError("workstations must be non-negative")
        self._free_workstations = int(n)

    def drain_workstations(self) -> None:
        """把资深评审组空余工位扣清至零."""

        self._free_workstations = 0

    @property
    def red_line(self) -> Fraction:
        return self._red_line

    # ------------------------------------------------------------------ #
    # evaluation / dispatch
    # ------------------------------------------------------------------ #
    def evaluate(
        self,
        region: object,
        data_version: Optional[int] = None,
        score: Optional[Fraction] = None,
    ) -> Decision:
        """Evaluate one region and, if warranted, open a dispatch order.

        ``data_version`` / ``score`` default to the kernel's current snapshot.
        Passing a ``data_version`` other than the kernel's current one triggers
        the stale-version interlock (routine release).
        """

        current_version = self._kernel.data_version
        if data_version is None:
            data_version = current_version
        if score is None:
            score = self._kernel.total(region)
        else:
            score = Fraction(score)

        if data_version != current_version:
            return Decision(
                region=region,
                outcome=Outcome.RELEASE,
                reason=Reason.STALE_VERSION,
                score=score,
                data_version=data_version,
            )

        if score >= self._red_line:
            return Decision(
                region=region,
                outcome=Outcome.RELEASE,
                reason=Reason.ABOVE_RED_LINE,
                score=score,
                data_version=data_version,
            )

        # below the red line: low-score alert
        if region in self._sealed:
            return Decision(
                region=region,
                outcome=Outcome.HOLD,
                reason=Reason.SEALED,
                score=score,
                data_version=data_version,
            )
        if self._free_workstations <= 0:
            return Decision(
                region=region,
                outcome=Outcome.WAIT,
                reason=Reason.NO_WORKSTATION,
                score=score,
                data_version=data_version,
            )

        # dispatch, consuming one free workstation
        self._free_workstations -= 1
        order = self._open_order(region, score, data_version)
        return Decision(
            region=region,
            outcome=Outcome.DISPATCH,
            reason=Reason.BELOW_RED_LINE,
            score=score,
            data_version=data_version,
            order_id=order.order_id,
        )

    def evaluate_all(self, regions=None) -> List[Decision]:
        """Evaluate every region (in a deterministic order)."""

        if regions is None:
            regions = sorted(self._kernel.regions(), key=repr)
        return [self.evaluate(r) for r in regions]

    def _open_order(self, region, score: Fraction, data_version: int) -> RecheckOrder:
        self._order_seq += 1
        seq = self._order_seq
        order_id = f"RC-{seq:06d}"
        draft = RecheckOrder(
            order_id=order_id,
            seq=seq,
            region=region,
            score_num=score.numerator,
            score_den=score.denominator,
            data_version=data_version,
            verdict="senior_review_dispatched",
            digest="",
        )
        order = RecheckOrder(
            order_id=order_id,
            seq=seq,
            region=region,
            score_num=score.numerator,
            score_den=score.denominator,
            data_version=data_version,
            verdict="senior_review_dispatched",
            digest=_digest(draft),
        )
        self._orders[order_id] = order
        return order

    # ------------------------------------------------------------------ #
    # order retrieval / anti-tamper
    # ------------------------------------------------------------------ #
    def order(self, order_id: str) -> RecheckOrder:
        """按编号调查 — return the immutable order captured at open time."""

        return self._orders[order_id]

    def orders(self) -> List[RecheckOrder]:
        return [self._orders[k] for k in sorted(self._orders)]

    def verify_order(self, order_id: str) -> bool:
        """历史派单防改查验 — recompute the digest and compare."""

        order = self._orders[order_id]
        draft = RecheckOrder(
            order_id=order.order_id,
            seq=order.seq,
            region=order.region,
            score_num=order.score_num,
            score_den=order.score_den,
            data_version=order.data_version,
            verdict=order.verdict,
            digest="",
        )
        return _digest(draft) == order.digest

    def verify_all(self) -> bool:
        return all(self.verify_order(oid) for oid in self._orders)
