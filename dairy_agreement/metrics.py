"""Exact-rational agreement statistics for the dairy sensory kernel.

Coefficient
-----------
The core metric is **Gwet's AC1** — the "抗偏斜一致率" (bias-resistant agreement
coefficient).  For a binary judgement (0 = 正常, 1 = 疑似异味) and two raters
(甲 / 乙) the four-cell confusion counts are::

    index = a + 2*b        (a = 甲's flag, b = 乙's flag, 1 = 异味)
    0 -> n00  both 正常
    1 -> n10  甲 异味 / 乙 正常
    2 -> n01  甲 正常 / 乙 异味
    3 -> n11  both 异味

    Po = (n00 + n11) / n
    pi = (abnormal_甲 + abnormal_乙) / (2 n)
    pe = 2 * pi * (1 - pi)
    AC1 = (Po - pe) / (1 - pe)

Why AC1
-------
* For binary data ``pe <= 1/2`` so ``1 - pe`` never vanishes — AC1 is always
  defined, unlike Cohen's kappa whose chance term is dominated by the marginals.
* Under heavy prevalence skew (≈97 % 正常) with observed agreement 96 %, the
  *legacy* Cohen's kappa collapses to ≈0.31 while AC1 stays ≈0.96.
* Perfect agreement on every sample ⇒ ``Po = 1`` ⇒ AC1 = 1 (even if the whole
  batch is a single category).
* Swapping the two labels, or swapping the two raters, leaves AC1 unchanged
  (both ``Po`` and ``pe`` are symmetric).
* Two raters independently guessing 50/50 give ``Po = pi = pe = 1/2`` ⇒ AC1 = 0.

All arithmetic is over :class:`fractions.Fraction`; the float form is offered
only as convenience, never for the acceptance comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Iterable, Mapping, Sequence, Tuple, Union

CellCounts = Tuple[int, int, int, int]  # (n00, n10, n01, n11)

CountsLike = Union[Sequence[int], Mapping[int, int]]


def _normalise_counts(counts: CountsLike) -> CellCounts:
    if isinstance(counts, Mapping):
        c = tuple(int(counts.get(i, 0)) for i in range(4))
    else:
        if len(counts) != 4:
            raise ValueError("expected four cells (n00, n10, n01, n11)")
        c = tuple(int(x) for x in counts)
    if any(x < 0 for x in c):
        raise ValueError("cell counts must be non-negative")
    return c  # type: ignore[return-value]


@dataclass(frozen=True)
class AC1Result:
    """Exact agreement result for one stratum (or a pooled / stratified total)."""

    counts: CellCounts
    n: int
    observed: Fraction        # Po
    expected: Fraction        # pe  (AC1 chance-agreement)
    value: Fraction           # AC1
    normal_agreement: int     # n00
    abnormal_agreement: int   # n11

    @property
    def as_float(self) -> float:
        return float(self.value)

    def __float__(self) -> float:  # pragma: no cover - convenience
        return float(self.value)

    def as_dict(self) -> Dict[str, object]:
        return {
            "counts": self.counts,
            "n": self.n,
            "observed": self.observed,
            "expected": self.expected,
            "value": self.value,
            "value_float": float(self.value),
        }


def _ac1_ratio(n00: int, n10: int, n01: int, n11: int) -> Tuple[int, int]:
    """Exact AC1 as an integer ratio ``(P, Q)`` with ``AC1 = P/Q`` and ``Q > 0``.

    Derivation (all integers)::

        agree = n00 + n11
        abn   = (n10 + n11) + (n01 + n11)        # sum of both abnormal marginals
        P = 2*n*agree - abn*(2*n - abn)
        Q = 2*n*n     - abn*(2*n - abn)

    This is algebraically identical to ``(Po - pe) / (1 - pe)`` after clearing the
    common ``2 n²`` denominator, so no :class:`Fraction` is built per stratum.
    """

    n = n00 + n10 + n01 + n11
    agree = n00 + n11
    abn = n10 + n01 + 2 * n11
    corr = abn * (2 * n - abn)
    return 2 * n * agree - corr, 2 * n * n - corr


def _ac1_parts(n00: int, n10: int, n01: int, n11: int) -> Tuple[int, Fraction, Fraction, Fraction]:
    n = n00 + n10 + n01 + n11
    if n == 0:
        raise ValueError("cannot compute agreement over an empty stratum")
    p, q = _ac1_ratio(n00, n10, n01, n11)
    observed = Fraction(n00 + n11, n)
    pi = Fraction(n10 + n01 + 2 * n11, 2 * n)
    expected = 2 * pi * (1 - pi)
    return n, observed, expected, Fraction(p, q)


def ac1_from_counts(counts: CountsLike) -> AC1Result:
    """Exact Gwet AC1 for a single stratum's four cell counts."""

    n00, n10, n01, n11 = _normalise_counts(counts)
    n, observed, expected, value = _ac1_parts(n00, n10, n01, n11)
    return AC1Result(
        counts=(n00, n10, n01, n11),
        n=n,
        observed=observed,
        expected=expected,
        value=value,
        normal_agreement=n00,
        abnormal_agreement=n11,
    )


def ac1_ratio_from_counts(counts: CountsLike) -> Tuple[int, int, int]:
    """Fast exact AC1 as ``(P, Q, n)`` with ``AC1 = P/Q`` — no Fraction built.

    Used on the hot per-arbitration path; the caller turns the ratio into an
    exact :class:`Fraction` only when assembling the reported score.
    """

    n00, n10, n01, n11 = _normalise_counts(counts)
    n = n00 + n10 + n01 + n11
    if n == 0:
        raise ValueError("cannot compute agreement over an empty stratum")
    p, q = _ac1_ratio(n00, n10, n01, n11)
    return p, q, n


def cohen_kappa_from_counts(counts: CountsLike) -> Fraction:
    """Exact Cohen's kappa — the *legacy* coefficient that the task indicts.

    Its chance term ``pe = (a·b + c·d) / n²`` is dominated by the (skewed)
    marginals, so under ≈97 % prevalence it collapses toward zero even when the
    raters agree on 96 % of samples.
    """

    n00, n10, n01, n11 = _normalise_counts(counts)
    n = n00 + n10 + n01 + n11
    if n == 0:
        raise ValueError("cannot compute agreement over an empty stratum")

    po = Fraction(n00 + n11, n)
    a_normal = n00 + n01
    b_normal = n00 + n10
    a_abnormal = n10 + n11
    b_abnormal = n01 + n11
    pe = Fraction(a_normal * b_normal + a_abnormal * b_abnormal, n * n)
    denom = 1 - pe
    if denom == 0:  # degenerate marginals
        return Fraction(1) if po == 1 else Fraction(0)
    return (po - pe) / denom


def pooled_counts(strata: Iterable[CountsLike]) -> CellCounts:
    """Sum several strata's cell counts into one pooled bucket."""

    total = [0, 0, 0, 0]
    for s in strata:
        c = _normalise_counts(s)
        for i in range(4):
            total[i] += c[i]
    return tuple(total)  # type: ignore[return-value]


def pooled_ac1(strata: Iterable[CountsLike]) -> Fraction:
    """AC1 computed on the pooled counts — the "整区混算" (pooled) view.

    Demonstrates the masking hazard: a large, high-agreement 常温奶 pool swamps
    a small, collapsing 低温发酵乳 pool.
    """

    return ac1_from_counts(pooled_counts(strata)).value


def pooled_cohen_kappa(strata: Iterable[CountsLike]) -> Fraction:
    return cohen_kappa_from_counts(pooled_counts(strata))


def stratified_ac1(strata: Iterable[CountsLike]) -> AC1Result:
    """Equal-weight mean of per-stratum AC1  (“各产品线均权汇总”).

    Empty strata (no current samples) are ignored.  The returned ``value`` is
    the mean; ``counts``/``n`` carry the pooled totals for diagnostics only.
    """

    present = [_normalise_counts(s) for s in strata]
    present = [c for c in present if sum(c) > 0]
    if not present:
        raise ValueError("cannot compute a stratified score with no non-empty strata")

    values = [ac1_from_counts(c).value for c in present]
    mean = sum(values, Fraction(0)) / len(values)

    pooled = pooled_counts(present)
    n = sum(pooled)
    observed = Fraction(pooled[0] + pooled[3], n)
    pi = Fraction((pooled[1] + pooled[3]) + (pooled[2] + pooled[3]), 2 * n)
    expected = 2 * pi * (1 - pi)
    return AC1Result(
        counts=pooled,
        n=n,
        observed=observed,
        expected=expected,
        value=mean,
        normal_agreement=pooled[0],
        abnormal_agreement=pooled[3],
    )


def stratified_mean(strata_values: Sequence[Fraction]) -> Fraction:
    if not strata_values:
        raise ValueError("mean of empty sequence")
    return sum(strata_values, Fraction(0)) / len(strata_values)


def cell_index(judge_a: int, judge_b: int) -> int:
    """Map two 0/1 verdicts to the cell index ``a + 2 b`` used everywhere."""

    return (1 if judge_a else 0) + 2 * (1 if judge_b else 0)


# Backwards-friendly aliases -------------------------------------------------
gwet_ac1 = ac1_from_counts
ac1 = ac1_from_counts
kappa = cohen_kappa_from_counts
