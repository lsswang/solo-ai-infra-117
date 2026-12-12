"""乳品感官分层抗偏斜一致率内核 (dairy sensory stratified bias-resistant agreement kernel).

Core idea
---------
The acceptance metric is **Gwet's AC1** — a bias-resistant agreement
coefficient.  Under the skewed prevalence typical of dairy sensory品控 (≈96–97 %
正常), the legacy Cohen's kappa collapses to ≈0.3 even when two raters agree on
96 % of留样; AC1 stays high.  Scores are computed per product line and averaged
with equal weight per 品控大区, so bulk 常温奶 can never drown a small 低温发酵乳
stratum.

Public surface
--------------
* :func:`ac1_from_counts` / :func:`stratified_ac1` — exact rational metrics.
* :func:`cohen_kappa_from_counts` — legacy coefficient (for the paradox check).
* :class:`AgreementKernel` — version-aware, deduplicating, stratified engine.
* :class:`Sample`, :data:`NORMAL`, :data:`ABNORMAL` — the input model.

Example
-------
>>> from dairy_agreement import AgreementKernel, Sample
>>> k = AgreementKernel("column")
>>> k.submit(Sample("L1", 0, "华东", "常温奶", 0, 0))
True
>>> k.total("华东") == 1
True
"""

from .metrics import (
    AC1Result,
    ac1_from_counts,
    ac1_ratio_from_counts,
    cohen_kappa_from_counts,
    pooled_ac1,
    pooled_counts,
    pooled_cohen_kappa,
    stratified_ac1,
    stratified_mean,
)
from .model import ABNORMAL, NORMAL, Judgment, Sample, coerce_sample
from .kernel import (
    AgreementKernel,
    KernelSnapshot,
    LineScore,
    RegionScore,
)
from .recheck import (
    Decision,
    Outcome,
    Reason,
    RecheckOrder,
    RecheckStation,
    RED_LINE,
)


def region_score(records, region=None, *, backend: str = "hash"):
    """Convenience: score a region (or every region) straight from a record stream.

    ``records`` may hold :class:`Sample` objects, mappings, tuples or duck-typed
    objects.  Returns a single exact :class:`~fractions.Fraction` when ``region``
    is given, else a ``{region: Fraction}`` mapping — duplicating the kernel's
    version-aware, deduplicating, equal-weight stratified behaviour.
    """

    from fractions import Fraction  # local import keeps the facade light

    kernel = AgreementKernel(backend)
    kernel.submit_many(records)
    if region is not None:
        return kernel.total(region)
    return {reg: rs.value for reg, rs in kernel.region_scores().items()}


__all__ = [
    "ac1_from_counts",
    "ac1_ratio_from_counts",
    "cohen_kappa_from_counts",
    "pooled_ac1",
    "pooled_counts",
    "pooled_cohen_kappa",
    "stratified_ac1",
    "stratified_mean",
    "AC1Result",
    "Sample",
    "Judgment",
    "coerce_sample",
    "NORMAL",
    "ABNORMAL",
    "AgreementKernel",
    "KernelSnapshot",
    "LineScore",
    "RegionScore",
    "region_score",
    # recheck bench
    "RecheckStation",
    "RecheckOrder",
    "Decision",
    "Outcome",
    "Reason",
    "RED_LINE",
]

__version__ = "1.0.0"
