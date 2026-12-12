"""Command-line demo / acceptance runner for the dairy sensory kernel.

Examples
--------
::

    python -m dairy_agreement.cli paradox        # legacy κ vs AC1
    python -m dairy_agreement.cli demo           # small end-to-end stream
    python -m dairy_agreement.cli bench          # performance bars
    python -m dairy_agreement.cli verify         # run all acceptance tiers
"""

from __future__ import annotations

import argparse
import sys
from fractions import Fraction

from . import (
    AgreementKernel,
    Sample,
    ac1_from_counts,
    cohen_kappa_from_counts,
)
from .recheck import RecheckStation, Outcome, RED_LINE
from .testing.streams import build_stream, skewed_scenario


def _paradox() -> int:
    counts = (950, 20, 20, 10)
    kappa = cohen_kappa_from_counts(counts)
    ac1 = ac1_from_counts(counts).value
    print("偏斜悖论 (97% 正常, 96% 吻合):")
    print(f"  旧指标 Cohen's κ = {float(kappa):.4f}   (跌至三成)")
    print(f"  新内核  AC1      = {float(ac1):.4f}   (稳居高位)")
    return 0


def _demo() -> int:
    k = AgreementKernel("column")
    stream = skewed_scenario(n=2000, normal_fraction=0.97, agreement=0.96, seed=1)
    k.submit_many(stream)
    print(f"demo 大区 R 总分 = {k.total('R')} = {float(k.total('R')):.4f}")

    st = RecheckStation(k, workstations=1)
    d = st.evaluate("R")
    print(f"复检决策: {d.outcome.value} ({d.reason.value})")

    # a deliberately failing region
    k2 = AgreementKernel("column")
    for i in range(1000):
        k2.submit(Sample(f"H{i}", 0, "Rbad", "常温奶", 0, 0))
    k2.submit(Sample("X", 0, "Rbad", "低温发酵乳", 1, 0))
    k2.submit(Sample("Y", 0, "Rbad", "低温发酵乳", 0, 1))
    st2 = RecheckStation(k2, workstations=1)
    d2 = st2.evaluate("Rbad")
    print(f"低分大区 Rbad 总分 = {float(k2.total('Rbad')):.4f} -> {d2.outcome.value}")
    return 0


def _bench() -> int:
    from .bench import main as bench_main
    bench_main()
    return 0


def _verify() -> int:
    import subprocess
    return subprocess.call([sys.executable, "-m", "pytest", "tests", "-q"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dairy_agreement", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("paradox", help="reproduce the legacy-kappa paradox")
    sub.add_parser("demo", help="small end-to-end stream + recheck")
    sub.add_parser("bench", help="run the performance benchmark")
    sub.add_parser("verify", help="run the acceptance test suite")
    args = parser.parse_args(argv)
    return {"paradox": _paradox, "demo": _demo, "bench": _bench, "verify": _verify}[args.cmd]()


if __name__ == "__main__":
    raise SystemExit(main())
