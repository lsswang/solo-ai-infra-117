"""第二杠 — 复检联控 (recheck station control flow).

Covers:
* full-arbitration drop below the 0.8 red line → dispatch senior review;
* a mis-bound / stale data version stays at routine release;
* microbial sample seal blocks dispatch → 留样封存搁置;
* exhausting senior-review workstations → 无空余工位候补;
* a neighbour region with a free workstation is still dispatched;
* historical dispatch orders are retrievable by id and tamper-evident.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from dairy_agreement import AgreementKernel, Sample
from dairy_agreement.recheck import (
    Outcome,
    Reason,
    RecheckStation,
    RED_LINE,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _clean_region(kernel, region, n=800, line="常温奶"):
    for i in range(n):
        kernel.submit(Sample(f"{region}-H{i}", 0, region, line, 0, 0))


def _messy_region(kernel, region, n=200, line="低温发酵乳", seed=0):
    import random
    rng = random.Random(seed)
    for i in range(n):
        kernel.submit(
            Sample(f"{region}-M{i}", 0, region, line, rng.randint(0, 1), rng.randint(0, 1))
        )


# --------------------------------------------------------------------------- #
# 1. below red line → dispatch
# --------------------------------------------------------------------------- #
def test_below_red_line_dispatches():
    k = AgreementKernel("column")
    _clean_region(k, "R1", n=1000)
    _messy_region(k, "R1", n=300)  # drops equal-weight total well below 0.8
    assert k.total("R1") < RED_LINE

    st = RecheckStation(k, workstations=1)
    decision = st.evaluate("R1")
    assert decision.outcome is Outcome.DISPATCH
    assert decision.reason is Reason.BELOW_RED_LINE
    assert decision.order_id is not None
    assert st.free_workstations == 0  # consumed


def test_above_red_line_releases():
    k = AgreementKernel("hash")
    _clean_region(k, "R1", n=500)
    st = RecheckStation(k, workstations=1)
    d = st.evaluate("R1")
    assert d.outcome is Outcome.RELEASE
    assert d.reason is Reason.ABOVE_RED_LINE
    assert st.free_workstations == 1  # untouched


# --------------------------------------------------------------------------- #
# 2. stale / mis-bound data version → routine release
# --------------------------------------------------------------------------- #
def test_stale_data_version_stays_release():
    k = AgreementKernel("column")
    _clean_region(k, "R1", n=1000)
    _messy_region(k, "R1", n=300)
    st = RecheckStation(k, workstations=2)
    stale_version = k.data_version - 1
    d = st.evaluate("R1", data_version=stale_version)
    assert d.outcome is Outcome.RELEASE
    assert d.reason is Reason.STALE_VERSION
    assert st.free_workstations == 2  # nothing dispatched


def test_current_version_dispatches_after_stale_block():
    k = AgreementKernel("column")
    _clean_region(k, "R1", n=1000)
    _messy_region(k, "R1", n=300)
    st = RecheckStation(k, workstations=1)
    assert st.evaluate("R1", data_version=k.data_version - 1).outcome is Outcome.RELEASE
    d = st.evaluate("R1")  # current version
    assert d.outcome is Outcome.DISPATCH


# --------------------------------------------------------------------------- #
# 3. microbial seal blocks dispatch
# --------------------------------------------------------------------------- #
def test_seal_blocks_dispatch():
    k = AgreementKernel("column")
    _clean_region(k, "R1", n=1000)
    _messy_region(k, "R1", n=300)
    st = RecheckStation(k, workstations=1)
    st.seal("R1")
    d = st.evaluate("R1")
    assert d.outcome is Outcome.HOLD
    assert d.reason is Reason.SEALED
    assert st.free_workstations == 1  # not consumed
    # unseal resumes normal dispatch
    st.unseal("R1")
    assert st.evaluate("R1").outcome is Outcome.DISPATCH


# --------------------------------------------------------------------------- #
# 4. workstation exhaustion → wait
# --------------------------------------------------------------------------- #
def test_no_free_workstation_waits():
    k = AgreementKernel("column")
    _clean_region(k, "R1", n=1000)
    _messy_region(k, "R1", n=300)
    st = RecheckStation(k, workstations=1)
    st.drain_workstations()
    d = st.evaluate("R1")
    assert d.outcome is Outcome.WAIT
    assert d.reason is Reason.NO_WORKSTATION


def test_one_workstation_serves_one_region_then_waits():
    k = AgreementKernel("column")
    for reg in ("R1", "R2"):
        _clean_region(k, reg, n=1000)
        _messy_region(k, reg, n=300)
    st = RecheckStation(k, workstations=1)
    assert st.evaluate("R1").outcome is Outcome.DISPATCH
    assert st.evaluate("R2").outcome is Outcome.WAIT  # pool now empty


# --------------------------------------------------------------------------- #
# 5. neighbour region with free workstation is still dispatched
# --------------------------------------------------------------------------- #
def test_neighbour_dispatched_while_other_waits():
    k = AgreementKernel("column")
    for reg in ("BAD1", "BAD2", "OK"):
        _clean_region(k, reg, n=800)
    _messy_region(k, "BAD1", n=300)
    _messy_region(k, "BAD2", n=300)
    st = RecheckStation(k, workstations=2)
    # BAD1 dispatches, then BAD2 dispatches too (2 free), OK releases
    assert st.evaluate("BAD1").outcome is Outcome.DISPATCH
    assert st.evaluate("BAD2").outcome is Outcome.DISPATCH
    assert st.evaluate("OK").outcome is Outcome.RELEASE
    assert st.free_workstations == 0


def test_sealed_neighbour_does_not_starve_free_workstation_for_others():
    k = AgreementKernel("column")
    for reg in ("BAD1", "BAD2"):
        _clean_region(k, reg, n=800)
        _messy_region(k, reg, n=300)
    st = RecheckStation(k, workstations=1)
    st.seal("BAD1")
    assert st.evaluate("BAD1").outcome is Outcome.HOLD
    # the free workstation is still available to BAD2
    assert st.evaluate("BAD2").outcome is Outcome.DISPATCH


# --------------------------------------------------------------------------- #
# 6. historical dispatch orders: retrieve by id + tamper detection
# --------------------------------------------------------------------------- #
def test_order_snapshot_retrievable_and_intact():
    k = AgreementKernel("column")
    _clean_region(k, "R1", n=1000)
    _messy_region(k, "R1", n=300)
    st = RecheckStation(k, workstations=1)
    d = st.evaluate("R1")
    order = st.order(d.order_id)
    # snapshot captured at open time
    assert order.region == "R1"
    assert order.score == k.total("R1")
    assert order.data_version == k.data_version
    assert st.verify_order(d.order_id) is True


def test_order_snapshot_frozen_even_as_kernel_changes():
    k = AgreementKernel("column")
    _clean_region(k, "R1", n=1000)
    _messy_region(k, "R1", n=300)
    st = RecheckStation(k, workstations=1)
    d = st.evaluate("R1")
    captured = st.order(d.order_id)
    captured_score = captured.score
    captured_version = captured.data_version

    # new arbitrations change the region score and bump the version
    _clean_region(k, "R1", n=800)
    k.submit(Sample("R1-extra", 0, "R1", "常温奶", 0, 0))
    assert k.data_version != captured_version

    # the order still reports the open-time snapshot
    again = st.order(d.order_id)
    assert again.score == captured_score
    assert again.data_version == captured_version
    assert st.verify_order(d.order_id) is True


def test_order_tamper_detected():
    import dataclasses
    k = AgreementKernel("column")
    _clean_region(k, "R1", n=1000)
    _messy_region(k, "R1", n=300)
    st = RecheckStation(k, workstations=1)
    d = st.evaluate("R1")
    order = st.order(d.order_id)
    # simulate out-of-band tampering of the stored snapshot
    forged = dataclasses.replace(order, score_num=order.score_num + 1)
    st._orders[d.order_id] = forged
    assert st.verify_order(d.order_id) is False


def test_all_orders_verify_and_are_unique():
    k = AgreementKernel("column")
    for reg in ("A", "B", "C"):
        _clean_region(k, reg, n=800)
        _messy_region(k, reg, n=300)
    st = RecheckStation(k, workstations=3)
    ids = [st.evaluate(r).order_id for r in ("A", "B", "C")]
    assert len(set(ids)) == 3
    assert st.verify_all() is True
    assert {o.order_id for o in st.orders()} == set(ids)


# --------------------------------------------------------------------------- #
# 7. lagging arbitration that drops a region below the red line
# --------------------------------------------------------------------------- #
def test_lagging_arbitration_drops_below_red_line_then_dispatches():
    k = AgreementKernel("column")
    for i in range(1000):
        k.submit(Sample(f"A{i}", 0, "R", "常温奶", 0, 0))
    for i in range(80):
        k.submit(Sample(f"B{i}", 0, "R", "低温发酵乳", 0, 0))
    for i in range(10):
        k.submit(Sample(f"Bm{i}", 0, "R", "低温发酵乳", 1, 0))
    for i in range(10):
        k.submit(Sample(f"Bn{i}", 0, "R", "低温发酵乳", 0, 1))

    st = RecheckStation(k, workstations=1)
    assert st.evaluate("R").outcome is Outcome.RELEASE  # before: above red line

    # lagging arbitration回写: force the small line into total disagreement
    for i in range(80):
        k.arbitrate(Sample(f"B{i}", 5, "R", "低温发酵乳", i % 2, 1 - (i % 2)))
    assert k.total("R") < RED_LINE

    d = st.evaluate("R")
    assert d.outcome is Outcome.DISPATCH
    assert d.reason is Reason.BELOW_RED_LINE
    # the order carries the post-arbitration score snapshot and version
    order = st.order(d.order_id)
    assert order.score == k.total("R")
    assert order.data_version == k.data_version


def test_decision_reports_supplied_score_on_stale_version():
    k = AgreementKernel("column")
    _clean_region(k, "R", n=500)
    st = RecheckStation(k, workstations=1)
    # mis-bound to an old version but given a low score -> still routine release
    d = st.evaluate("R", data_version=k.data_version - 5, score=Fraction(1, 10))
    assert d.outcome is Outcome.RELEASE
    assert d.reason is Reason.STALE_VERSION
    assert d.score == Fraction(1, 10)
