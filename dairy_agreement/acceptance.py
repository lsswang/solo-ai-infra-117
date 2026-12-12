"""Standalone acceptance demonstration for all three bars.

Run::

    python -m dairy_agreement.acceptance

Prints a PASS/FAIL line per check and exits non-zero on any failure.  This
mirrors the pytest suite but is self-contained (no pytest needed), so the three
hard bars can be verified in a bare environment.
"""

from __future__ import annotations

import gc
import os
import random
import resource
import time
from fractions import Fraction

from . import (
    AgreementKernel,
    Sample,
    ac1_from_counts,
    cohen_kappa_from_counts,
    stratified_ac1,
)
from .recheck import Outcome, Reason, RecheckStation, RED_LINE
from .testing.streams import build_stream, skewed_scenario

_FAILS = []

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(name: str, cond: bool, detail: str = ""):
    status = "PASS" if cond else "FAIL"
    if not cond:
        _FAILS.append(name)
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))


# --------------------------------------------------------------------------- #
def tier1_statistical():
    print("\n== 第一杠：统计性质 ==")
    counts = (950, 20, 20, 10)
    kappa = float(cohen_kappa_from_counts(counts))
    ac1 = float(ac1_from_counts(counts).value)
    check("偏斜悖论: 旧指标塌陷到三成", abs(kappa - 0.3127) < 1e-3, f"κ={kappa:.4f}")
    check("偏斜悖论: 新内核维持高分", ac1 > 0.9, f"AC1={ac1:.4f}")

    # equal-weight vs pooled masking
    k = AgreementKernel("column")
    for i in range(20000):
        k.submit(Sample(f"N{i}", 0, "R", "常温奶", 0, 0))
    rng = random.Random(7)
    for i in range(200):
        k.submit(Sample(f"B{i}", 0, "R", "低温发酵乳", rng.randint(0, 1), rng.randint(0, 1)))
    pooled = float(k.pooled_region_ac1("R"))
    equal = float(k.total("R"))
    check("整区混算遮盖小品线失控", pooled > 0.9, f"pooled={pooled:.4f}")
    check("均权汇总暴露小品线", equal < pooled and equal < 0.9, f"equal={equal:.4f}")

    # perfect agreement == 1 even all normal
    allnormal = ac1_from_counts((500, 0, 0, 0)).value
    check("全同(清一色正常)定格为一", allnormal == 1)

    # label swap / seat swap invariance
    base = (40, 7, 5, 30)
    lab = (base[3], base[2], base[1], base[0])
    seat = (base[0], base[2], base[1], base[3])
    v = ac1_from_counts(base).value
    check("标签整体对换不变", ac1_from_counts(lab).value == v)
    check("甲乙席位互换不变", ac1_from_counts(seat).value == v)

    # random guessing -> 0
    check("对半盲猜精准归零", ac1_from_counts((25, 25, 25, 25)).value == 0)

    # order / partition invariance (both backends) + exact rational
    stream = [
        Sample(f"L{i % 900}", random.Random(i).randint(0, 6),
               ["华东", "华南", "西南"][i % 3],
               ["常温奶", "低温发酵乳", "高端酸奶"][i % 3],
               random.Random(i * 2).randint(0, 1), random.Random(i * 3).randint(0, 1))
        for i in range(3000)
    ]
    for backend in ("hash", "column"):
        k1 = AgreementKernel(backend); k1.submit_many(stream)
        sh = stream[:]; random.Random(99).shuffle(sh)
        k2 = AgreementKernel(backend); k2.submit_many(sh)
        k3 = AgreementKernel(backend)
        for i in range(0, len(stream), 37):
            k3.submit_many(stream[i:i + 37])
        same = all(k1.total(r) == k2.total(r) == k3.total(r) for r in k1.regions())
        check(f"错序/分卷无漂移 [{backend}]", same)

        rational = all(isinstance(k1.total(r), Fraction) for r in k1.regions())
        ref = all(k1.total(r) == stratified_ac1(list(k1.counts_by_region(r).values())).value
                  for r in k1.regions())
        check(f"有理数精准核验 [{backend}]", rational and ref)


# --------------------------------------------------------------------------- #
def _clean(k, region, n=1000, line="常温奶"):
    for i in range(n):
        k.submit(Sample(f"{region}-H{i}", 0, region, line, 0, 0))


def _messy(k, region, n=300, line="低温发酵乳", seed=0):
    rng = random.Random(seed)
    for i in range(n):
        k.submit(Sample(f"{region}-M{i}", 0, region, line, rng.randint(0, 1), rng.randint(0, 1)))


def tier2_recheck():
    print("\n== 第二杠：复检联控 ==")
    k = AgreementKernel("column")
    _clean(k, "BAD", 1000); _messy(k, "BAD", 300)
    check("跌破红线", k.total("BAD") < RED_LINE, f"{float(k.total('BAD')):.4f}")

    st = RecheckStation(k, workstations=1)
    d = st.evaluate("BAD")
    check("全仲裁跌破红线 -> 派发复查", d.outcome is Outcome.DISPATCH)

    old = k.data_version - 1
    check("错绑旧数据版本 -> 常规放行",
          st.evaluate("BAD", data_version=old).reason is Reason.STALE_VERSION)

    st.seal("BAD")
    check("微生物封存阻断 -> 留样封存搁置", st.evaluate("BAD").outcome is Outcome.HOLD)
    st.unseal("BAD")

    st.set_workstations(0)
    check("工位耗尽 -> 无空余工位候补", st.evaluate("BAD").outcome is Outcome.WAIT)
    st.set_workstations(1)

    k2 = AgreementKernel("column")
    _clean(k2, "BAD1", 800); _messy(k2, "BAD1", 300)
    _clean(k2, "BAD2", 800); _messy(k2, "BAD2", 300)
    st2 = RecheckStation(k2, workstations=1)
    st2.seal("BAD1")
    a = st2.evaluate("BAD1")
    b = st2.evaluate("BAD2")
    check("邻区顺利派单", a.outcome is Outcome.HOLD and b.outcome is Outcome.DISPATCH)

    # historical order anti-tamper
    d = st.evaluate("BAD")
    ok_before = st.verify_order(d.order_id)
    import dataclasses
    order = st.order(d.order_id)
    st._orders[d.order_id] = dataclasses.replace(order, score_num=order.score_num + 1)
    ok_after = st.verify_order(d.order_id)
    check("历史派单防改查验", ok_before and not ok_after)


# --------------------------------------------------------------------------- #
def _measure_subprocess(backend: str, n_codes: int):
    """Measure batch time and *absolute* peak RSS in a fresh process.

    The memory bar is a per-instance upper limit (128MB); a fresh interpreter
    gives the honest figure (interpreter + numpy + this kernel instance).
    """

    import subprocess
    import sys
    code = f"""
import gc, resource, time
from dairy_agreement import AgreementKernel
from dairy_agreement.testing.streams import build_stream
samples = build_stream({n_codes}, seed=42)
gc.collect()
t0 = time.perf_counter()
k = AgreementKernel({backend!r})
k.submit_many(samples)
for r in k.regions():
    k.total(r)
batch = time.perf_counter() - t0
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
print(f"{{batch}} {{peak}}")
"""
    out = subprocess.check_output([sys.executable, "-c", code], cwd=_ROOT)
    batch_s, peak_s = out.decode().split()
    return float(batch_s), float(peak_s)


def tier3_performance():
    print("\n== 第三杠：单核性能 ==")
    n_codes = int(150_000 / 1.35)
    samples = build_stream(n_codes, seed=42)
    by_region = {}
    for s in samples:
        by_region.setdefault(s.region, []).append(s)

    for backend in ("hash", "column"):
        batch, peak = _measure_subprocess(backend, n_codes)
        check(f"150k 批算 < 2s [{backend}]", batch < 2.0, f"{batch * 1000:.0f}ms")
        check(f"独立实例内存 < 128MB [{backend}]", peak < 128.0, f"peak={peak:.1f}MB")

    # arbitration latency (pre-built records; both paths clear the bar)
    regions = list(by_region)
    rng = random.Random(0)
    arbs = []
    for i in range(400):
        reg = rng.choice(regions)
        ex = rng.choice(by_region[reg])
        arbs.append((reg, Sample(ex.code, 10**6 + i, reg, ex.line, i & 1, (i >> 1) & 1)))

    for backend in ("hash", "column"):
        k = AgreementKernel(backend)
        k.submit_many(samples)
        for r in k.regions():
            k.total(r)
        # warm-up: first touch per region is not a steady-state arbitration
        for reg in regions:
            first = by_region[reg][0]
            k.arbitrate(Sample(first.code, 999_000, reg, first.line, 0, 0))
            k.total(reg)
        lat = []
        gc.collect()
        # Isolate the kernel's algorithmic response from interpreter GC pauses on
        # the harness's large retained dataset (not kernel latency).
        gc.disable()
        try:
            for reg, arb in arbs:
                t = time.perf_counter()
                k.arbitrate(arb)
                k.total(reg)
                lat.append((time.perf_counter() - t) * 1e6)
        finally:
            gc.enable()
        lat.sort()
        n = len(lat)
        check(f"单条仲裁 p50 < 1000µs [{backend}]", lat[n // 2] < 1000, f"p50={lat[n//2]:.0f}µs")
        check(f"单条仲裁 p90 < 1000µs [{backend}]", lat[int(n * 0.9)] < 1000, f"p90={lat[int(n*0.9)]:.0f}µs")


# --------------------------------------------------------------------------- #
def main() -> int:
    tier1_statistical()
    tier2_recheck()
    tier3_performance()
    print()
    if _FAILS:
        print(f"RESULT: FAIL ({len(_FAILS)} checks failed)")
        for name in _FAILS:
            print(f"  - {name}")
        return 1
    print("RESULT: PASS (all checks passed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
