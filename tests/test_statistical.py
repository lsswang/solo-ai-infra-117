"""第一杠 — statistical properties of the bias-resistant agreement kernel.

Reproduces the legacy paradox and verifies the new kernel's invariants:

* High-prevalence skew: legacy Cohen's kappa collapses to ≈0.3 while AC1 stays
  high (≥0.9) at 96 % observed agreement and 97 % 正常 prevalence.
* Pooled "整区混算" masks a small collapsing product line; the equal-weight
  stratified score exposes it.
* Perfect agreement on every sample ⇒ AC1 = 1 (even if all one category).
* Swapping labels, or swapping 甲/乙 seats, leaves the score unchanged.
* Independent 50/50 guessing ⇒ AC1 = 0.
* Out-of-order delivery and volume-split ingestion do not move the score.
* Exact rational arithmetic (Fraction), not float drift.
"""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from dairy_agreement import (
    AgreementKernel,
    Sample,
    ac1_from_counts,
    cohen_kappa_from_counts,
    pooled_ac1,
    stratified_ac1,
)
from dairy_agreement.testing.streams import skewed_scenario


# --------------------------------------------------------------------------- #
# 1. The paradox: legacy kappa collapses, AC1 does not
# --------------------------------------------------------------------------- #
def test_legacy_kappa_collapses_at_high_prevalence():
    # 1000 留样: 97 % 正常, 96 % pairwise agreement
    counts = (950, 20, 20, 10)  # n00, n10, n01, n11
    kappa = cohen_kappa_from_counts(counts)
    assert abs(float(kappa) - 0.3127) < 1e-3
    assert float(kappa) < 0.35  # the reported "三成上下" collapse


def test_ac1_stays_high_under_same_skew():
    counts = (950, 20, 20, 10)
    ac1 = ac1_from_counts(counts).value
    assert ac1 > Fraction(9, 10)  # ≥ 0.9, actually ≈0.9575
    assert abs(float(ac1) - 0.9575) < 1e-3


def test_96_percent_agreement_skewed_stream_scores_high(kernel):
    # A single-line region reproducing the paradox end to end
    stream = skewed_scenario(n=1000, normal_fraction=0.97, agreement=0.96, seed=7)
    kernel.submit_many(stream)
    score = kernel.total("R")
    assert float(score) > 0.9
    # and the legacy pooled kappa on the same counts is near 0.3
    counts = kernel.counts_by_region("R")["line"]
    assert float(cohen_kappa_from_counts(counts)) < 0.4


# --------------------------------------------------------------------------- #
# 2. Pooled masking vs equal-weight stratification
# --------------------------------------------------------------------------- #
def test_equal_weight_exposes_small_line_that_pooling_hides(kernel):
    # big, pristine 常温奶 pool
    for i in range(20000):
        kernel.submit(Sample(f"N{i}", 0, "R", "常温奶", 0, 0))
    # small, high-risk 低温发酵乳 line where raters disagree heavily
    rng = random.Random(11)
    for i in range(200):
        a = rng.randint(0, 1)
        b = rng.randint(0, 1)
        kernel.submit(Sample(f"B{i}", 0, "R", "低温发酵乳", a, b))

    equal = kernel.total("R")
    pooled = kernel.pooled_region_ac1("R")

    # pooled ("整区混算") is fooled into ≈1 by the huge clean pool
    assert float(pooled) > 0.95
    # equal-weight per-line averaging cannot be masked: it reflects the bad line
    assert equal < pooled
    assert equal < Fraction(9, 10)

    # exactly the mean of the two line coefficients
    line_vals = [ls.value for ls in kernel.line_scores("R")]
    assert equal == sum(line_vals, Fraction(0)) / len(line_vals)


# --------------------------------------------------------------------------- #
# 3. Perfect agreement ⇒ 1, even when all samples are 正常
# --------------------------------------------------------------------------- #
def test_perfect_agreement_all_normal_is_one(kernel):
    for i in range(500):
        kernel.submit(Sample(f"P{i}", 0, "R", "常温奶", 0, 0))
    assert kernel.total("R") == 1
    assert ac1_from_counts((500, 0, 0, 0)).value == 1


def test_perfect_agreement_all_abnormal_is_one(kernel):
    for i in range(500):
        kernel.submit(Sample(f"P{i}", 0, "R", "常温奶", 1, 1))
    assert kernel.total("R") == 1
    assert ac1_from_counts((0, 0, 0, 500)).value == 1


# --------------------------------------------------------------------------- #
# 4. Label swap and rater (seat) swap invariance
# --------------------------------------------------------------------------- #
def test_label_swap_invariance():
    base = (40, 7, 5, 30)
    swapped = (base[3], base[2], base[1], base[0])  # flip both verdicts
    assert ac1_from_counts(base).value == ac1_from_counts(swapped).value


def test_rater_seat_swap_invariance():
    base = (40, 7, 5, 30)
    seat_swap = (base[0], base[2], base[1], base[3])  # 甲<->乙
    assert ac1_from_counts(base).value == ac1_from_counts(seat_swap).value


@pytest.mark.parametrize("backend", ["hash", "column"])
def test_seat_swap_on_stream(backend):
    rng = random.Random(3)
    stream = [
        Sample(f"S{i}", 0, "R", "L", rng.randint(0, 1), rng.randint(0, 1))
        for i in range(400)
    ]
    swapped = [Sample(s.code, s.version, s.region, s.line, s.judge_b, s.judge_a) for s in stream]
    k1 = AgreementKernel(backend)
    k2 = AgreementKernel(backend)
    k1.submit_many(stream)
    k2.submit_many(swapped)
    assert k1.total("R") == k2.total("R")


@pytest.mark.parametrize("backend", ["hash", "column"])
def test_label_swap_on_stream(backend):
    rng = random.Random(4)
    stream = [
        Sample(f"S{i}", 0, "R", "L", rng.randint(0, 1), rng.randint(0, 1))
        for i in range(400)
    ]
    flipped = [Sample(s.code, s.version, s.region, s.line, 1 - s.judge_a, 1 - s.judge_b) for s in stream]
    k1 = AgreementKernel(backend)
    k2 = AgreementKernel(backend)
    k1.submit_many(stream)
    k2.submit_many(flipped)
    assert k1.total("R") == k2.total("R")


# --------------------------------------------------------------------------- #
# 5. Independent 50/50 random guessing ⇒ 0
# --------------------------------------------------------------------------- #
def test_random_guess_scores_zero():
    assert ac1_from_counts((25, 25, 25, 25)).value == 0
    assert ac1_from_counts((100, 100, 100, 100)).value == 0


@pytest.mark.parametrize("backend", ["hash", "column"])
def test_random_guess_stream_scores_zero(backend):
    rng = random.Random(5)
    n = 4000
    stream = [
        Sample(f"S{i}", 0, "R", "L", rng.randint(0, 1), rng.randint(0, 1))
        for i in range(n)
    ]
    k = AgreementKernel(backend)
    k.submit_many(stream)
    # not exactly 0 for a finite sample, but statistically near 0
    assert abs(float(k.total("R"))) < 0.05


# --------------------------------------------------------------------------- #
# 6. Order / partition invariance
# --------------------------------------------------------------------------- #
def _stream(seed, n=3000, codes_mod=900):
    """A dedup-heavy stream respecting the domain invariant.

    Each 留样编码 is pinned to one (region, line); only versions, verdicts and
    delivery order vary.  This is the real contract: a physical sample belongs to
    one product line in one 大区.
    """

    rng = random.Random(seed)
    homes = {}
    out = []
    for i in range(n):
        code = f"L{i % codes_mod}"
        if code not in homes:
            homes[code] = (
                rng.choice(["华东", "华南", "西南"]),
                rng.choice(["常温奶", "低温发酵乳", "高端酸奶"]),
            )
        region, line = homes[code]
        out.append(
            Sample(code, rng.randint(0, 6), region, line, rng.randint(0, 1), rng.randint(0, 1))
        )
    return out


@pytest.mark.parametrize("backend", ["hash", "column"])
def test_out_of_order_delivery_invariant(backend):
    stream = _stream(7)
    k1 = AgreementKernel(backend)
    k1.submit_many(stream)

    shuffled = stream[:]
    random.Random(99).shuffle(shuffled)
    k2 = AgreementKernel(backend)
    k2.submit_many(shuffled)

    for reg in k1.regions():
        assert k1.total(reg) == k2.total(reg)


@pytest.mark.parametrize("backend", ["hash", "column"])
def test_volume_split_invariant(backend):
    stream = _stream(8)
    k1 = AgreementKernel(backend)
    k1.submit_many(stream)

    k2 = AgreementKernel(backend)
    for i in range(0, len(stream), 37):  # 分卷入库
        k2.submit_many(stream[i : i + 37])

    for reg in k1.regions():
        assert k1.total(reg) == k2.total(reg)


# --------------------------------------------------------------------------- #
# 7. Exact rational arithmetic
# --------------------------------------------------------------------------- #
def test_scores_are_exact_fractions(kernel):
    stream = _stream(9)
    kernel.submit_many(stream)
    for reg in kernel.regions():
        score = kernel.total(reg)
        assert isinstance(score, Fraction)
    # kernel equals the independent exact stratified reference
    for reg in kernel.regions():
        strata = list(kernel.counts_by_region(reg).values())
        assert kernel.total(reg) == stratified_ac1(strata).value


def test_stratified_mean_is_exact_mean_of_lines():
    strata = [(90, 5, 5, 0), (10, 20, 20, 50)]
    res = stratified_ac1(strata)
    expected = (
        ac1_from_counts(strata[0]).value + ac1_from_counts(strata[1]).value
    ) / 2
    assert res.value == expected


# --------------------------------------------------------------------------- #
# 8. Duplicate / stale-version handling feeds the score correctly
# --------------------------------------------------------------------------- #
def test_redundant_and_stale_pushes_do_not_change_score(backend):
    k = AgreementKernel(backend)
    k.submit(Sample("X", 5, "R", "L", 1, 1))
    k.submit(Sample("Y", 5, "R", "L", 0, 0))
    baseline = k.total("R")
    # redundant duplicate of X, stale revisions of Y — must be ignored
    assert k.submit(Sample("X", 5, "R", "L", 1, 1)) is False
    assert k.submit(Sample("Y", 3, "R", "L", 1, 0)) is False
    assert k.total("R") == baseline


def test_newer_arbitration_supersedes(backend):
    k = AgreementKernel(backend)
    k.submit(Sample("X", 1, "R", "L", 1, 1))  # agreement
    k.submit(Sample("Y", 1, "R", "L", 0, 0))  # agreement
    assert k.total("R") == 1
    # arbitration flips X to a disagreement at a newer version
    assert k.submit(Sample("X", 2, "R", "L", 1, 0)) is True
    assert k.total("R") < 1
