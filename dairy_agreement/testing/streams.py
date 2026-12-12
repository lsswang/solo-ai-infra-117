"""Synthetic stream generation for the dairy sensory kernel.

Produces realistic 留样 streams: many product lines per region, a few hundred
thousand records, redundant re-pushes, and arbitration revisions.  Also emits the
high-prevalence skewed scenario used by the statistical acceptance checks.
"""

from __future__ import annotations

import random
from typing import List

from ..model import Sample

REGIONS = ["华东", "华南", "华北", "西南", "华中", "东北", "西北", "东南"]
LINES = ["常温奶", "低温发酵乳", "高端酸奶", "巴氏鲜奶", "奶粉"]
# heavy skew: bulk ambient milk dominates by count
LINE_WEIGHTS = [0.70, 0.08, 0.07, 0.10, 0.05]


def build_stream(
    n_codes: int,
    *,
    seed: int = 0,
    regions: int = 6,
    lines: int = 5,
    dup_rate: float = 0.25,
    arbitrate_rate: float = 0.10,
    abnormal_rate: float = 0.03,
    high_agreement: float = 0.96,
) -> List[Sample]:
    """Build a list of :class:`Sample` pushes.

    ``n_codes`` distinct codes; each may be pushed more than once (redundant or
    arbitration).  ``high_agreement`` is the probability that the two raters
    match on a code; the rest are randomly mismatched.
    """

    rng = random.Random(seed)
    region_names = REGIONS[:regions]
    line_names = LINES[:lines]
    weights = LINE_WEIGHTS[:lines]
    total_weight = sum(weights)
    weights = [w / total_weight for w in weights]

    samples: List[Sample] = []
    for i in range(n_codes):
        code = f"D{i:08d}"
        region = region_names[rng.randrange(len(region_names))]
        line = rng.choices(line_names, weights=weights, k=1)[0]
        # verdicts: abnormal prevalence, high agreement
        is_abn = rng.random() < abnormal_rate
        if rng.random() < high_agreement:
            a = b = 1 if is_abn else 0
        else:
            a = 1 if rng.random() < 0.5 else 0
            b = 1 - a
        version = 0
        samples.append(Sample(code, version, region, line, a, b))

        # redundant duplicate re-push (same everything)
        if rng.random() < dup_rate:
            samples.append(Sample(code, version, region, line, a, b))

        # arbitration revision (newer version, possibly changed verdict)
        if rng.random() < arbitrate_rate:
            nv = version + 1 + rng.randrange(3)
            if rng.random() < 0.5:
                a, b = b, a
            samples.append(Sample(code, nv, region, line, a, b))
    return samples


def skewed_scenario(
    *,
    n: int = 1000,
    normal_fraction: float = 0.97,
    agreement: float = 0.96,
    seed: int = 0,
) -> List[Sample]:
    """A single-stratum, high-prevalence, high-agreement batch.

    Builds a stream whose confusion matrix reproduces the legacy-kappa paradox.
    The canonical case (``normal_fraction=0.97``, ``agreement=0.96``) yields the
    symmetric matrix ``(950, 20, 20, 10)`` — both raters' abnormal marginals sit
    at 3 %, observed agreement is 96 %, yet Cohen's kappa collapses to ≈0.31
    while AC1 stays ≈0.96.

    Construction: let ``P = normal_fraction`` and ``Po = agreement``.  The
    matched mass is ``Po·n``.  With symmetric marginals at ``P``, the both-normal
    count is ``n·P - (1-Po)/2·n`` and the both-abnormal count is
    ``n·(1-P) - (1-Po)/2·n``; the two off-diagonal cells split ``(1-Po)/2·n``
    evenly.
    """

    rng = random.Random(seed)
    nn = int(round(n * normal_fraction))
    na = n - nn
    mism = int(round(n * (1 - agreement)))
    m_each = mism // 2
    n00 = nn - m_each
    n01 = m_each
    n10 = m_each
    n11 = na - m_each
    if n11 < 0:  # degenerate parameters; clamp
        n11 = 0
        n00 = n - (n01 + n10 + n11)
    cells = [(0, 0)] * n00 + [(0, 1)] * n01 + [(1, 0)] * n10 + [(1, 1)] * n11
    rng.shuffle(cells)
    samples = [
        Sample(f"S{i:06d}", 0, "R", "line", a, b) for i, (a, b) in enumerate(cells)
    ]
    return samples
