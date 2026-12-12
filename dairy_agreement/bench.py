"""Performance harness: batch load, single arbitration, peak memory.

Run as a script to compare the two backends against the acceptance bars::

    python -m dairy_agreement.bench

Bars (from the task):
* 150,000 pushes (with duplicates + arbitration) batch-computed in < 2 s.
* A single arbitration response in < 1000 µs.
* Independent instance peak heap < 128 MB.
"""

from __future__ import annotations

import gc
import resource
import time
from dataclasses import dataclass
from typing import List

from .kernel import AgreementKernel
from .model import Sample
from .testing.streams import build_stream


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@dataclass
class BenchResult:
    backend: str
    records: int
    batch_ms: float
    arb_us: float
    arb_p90_us: float
    peak_mb: float
    regions: int


def _measure(backend: str, samples: List[Sample], arb_count: int = 200) -> BenchResult:
    gc.collect()
    base = _peak_rss_mb()
    kernel = AgreementKernel(backend)

    t0 = time.perf_counter()
    kernel.submit_many(samples)
    # force full scoring so counts are resolved (column backend recomputes here)
    for region in kernel.regions():
        kernel.total(region)
    batch_ms = (time.perf_counter() - t0) * 1000.0

    # single arbitration: pre-build the new revisions, then time only the
    # kernel's response (allocation is not charged to the critical section)
    import random
    rng = random.Random(0)
    arbs = []
    for i in range(arb_count):
        existing = samples[i]
        arbs.append((existing.region,
                     Sample(existing.code, 1000 + i, existing.region, existing.line,
                            rng.randint(0, 1), rng.randint(0, 1))))
    arb_latencies = []
    gc.collect()
    for region, arb in arbs:
        ta = time.perf_counter()
        kernel.arbitrate(arb)
        kernel.total(region)  # scoring path the recheck bench consumes
        arb_latencies.append((time.perf_counter() - ta) * 1e6)

    arb_latencies.sort()
    n = len(arb_latencies)
    arb_us = arb_latencies[n // 2]  # median
    arb_p90 = arb_latencies[int(n * 0.9)]
    peak = _peak_rss_mb() - base
    return BenchResult(
        backend=backend,
        records=len(samples),
        batch_ms=batch_ms,
        arb_us=arb_us,
        arb_p90_us=arb_p90,
        peak_mb=peak,
        regions=len(kernel.regions()),
    )


def run(records: int = 150_000) -> List[BenchResult]:
    # ~150k distinct codes plus duplicates/arbitrations yields >150k pushes;
    # pick n_codes so len(build_stream(...)) ~ records.
    n_codes = int(records / 1.35)
    samples = build_stream(n_codes, seed=42)
    out = []
    for backend in ("hash", "column"):
        out.append(_measure(backend, samples))
    return out


def main() -> None:
    results = run()
    print(f"{'backend':>8} {'records':>9} {'batch_ms':>10} {'arb_p50_us':>11} {'arb_p90_us':>11} {'regions':>8}")
    for r in results:
        print(f"{r.backend:>8} {r.records:>9} {r.batch_ms:>10.1f} {r.arb_us:>11.1f} {r.arb_p90_us:>11.1f} {r.regions:>8}")


if __name__ == "__main__":
    main()
