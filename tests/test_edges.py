"""Edge-case and cross-backend equivalence tests."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from dairy_agreement import AgreementKernel, Sample, NORMAL, ABNORMAL
from dairy_agreement.backends import HashBackend, ColumnBackend
from dairy_agreement.metrics import ac1_from_counts


# --------------------------------------------------------------------------- #
# deduplication semantics shared by both backends
# --------------------------------------------------------------------------- #
def test_highest_version_wins(backend):
    k = AgreementKernel(backend)
    k.submit(Sample("X", 1, "R", "L", 0, 0))
    k.submit(Sample("X", 5, "R", "L", 0, 0))  # newest, both normal (agrees)
    k.submit(Sample("X", 3, "R", "L", 1, 0))  # stale, ignore
    assert k.counts_by_region("R")["L"] == (1, 0, 0, 0)


def test_duplicate_does_not_advance_version(backend):
    k = AgreementKernel(backend)
    k.submit(Sample("X", 5, "R", "L", 1, 1))
    v = k.data_version
    assert k.submit(Sample("X", 5, "R", "L", 1, 1)) is False
    assert k.data_version == v


def test_version_advances_on_real_change(backend):
    k = AgreementKernel(backend)
    k.submit(Sample("X", 5, "R", "L", 1, 1))
    v = k.data_version
    assert k.submit(Sample("X", 6, "R", "L", 0, 0)) is True
    assert k.data_version == v + 1


def test_arbitration_can_move_a_sample_between_cells(backend):
    k = AgreementKernel(backend)
    k.submit(Sample("X", 1, "R", "L", 0, 0))  # n00
    k.submit(Sample("Y", 1, "R", "L", 1, 1))  # n11
    k.submit(Sample("X", 2, "R", "L", 0, 1))  # X now n01
    counts = k.counts_by_region("R")["L"]
    assert counts == (0, 0, 1, 1)


# --------------------------------------------------------------------------- #
# cross-backend parity on adversarial streams
# --------------------------------------------------------------------------- #
def _adversarial(seed):
    """A dedup-heavy stream respecting the domain invariant.

    Each 留样编码 belongs to exactly one (region, line) — a physical sample from
    one product line in one 大区.  The stream still stresses the engine: many
    duplicate versions, stale revisions arriving late, and arbitrary ordering.
    """
    rng = random.Random(seed)
    # pin each code to a fixed region/line (the invariant)
    code_home = {}
    out = []
    for i in range(3000):
        code = f"C{i % 400}"
        if code not in code_home:
            code_home[code] = (rng.choice(["A", "B", "C"]), rng.choice(["x", "y"]))
        reg, line = code_home[code]
        ver = rng.randint(0, 8)
        out.append(Sample(code, ver, reg, line, rng.randint(0, 1), rng.randint(0, 1)))
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_backend_parity_adversarial(seed):
    stream = _adversarial(seed)
    kh = AgreementKernel("hash")
    kc = AgreementKernel("column")
    kh.submit_many(stream)
    kc.submit_many(stream)
    assert set(kh.regions()) == set(kc.regions())
    for reg in kh.regions():
        assert kh.total(reg) == kc.total(reg)


def test_backend_parity_incremental_interleaved():
    stream = _adversarial(7)
    kh = AgreementKernel("hash")
    kc = AgreementKernel("column")
    for s in stream:
        kh.submit(s)
        kc.submit(s)
        if s.version % 3 == 0:
            # force a scored read mid-stream
            for reg in kh.regions():
                assert kh.total(reg) == kc.total(reg)


# --------------------------------------------------------------------------- #
# arbitrary label types
# --------------------------------------------------------------------------- #
def test_integer_labels(backend):
    k = AgreementKernel(backend)
    for i in range(100):
        k.submit(Sample(i, 0, 7, 3, 0, 0))
    assert k.total(7) == 1


def test_bytes_labels(backend):
    k = AgreementKernel(backend)
    k.submit(Sample(b"code1", 0, b"region", b"line", 0, 0))
    k.submit(Sample(b"code2", 0, b"region", b"line", 1, 1))
    assert k.total(b"region") == 1


def test_tuple_labels(backend):
    k = AgreementKernel(backend)
    k.submit(Sample(("a", 1), 0, ("reg", 1), ("line", 2), 0, 0))
    assert k.total(("reg", 1)) == 1


# --------------------------------------------------------------------------- #
# multiple product lines, equal weighting
# --------------------------------------------------------------------------- #
def test_equal_weight_is_not_size_weighted(backend):
    k = AgreementKernel(backend)
    # line A: 10000 perfect normal; line B: 10 perfectly agreeing abnormal
    for i in range(10000):
        k.submit(Sample(f"A{i}", 0, "R", "A", 0, 0))
    for i in range(10):
        k.submit(Sample(f"B{i}", 0, "R", "B", 1, 1))
    # both lines are perfect → total 1 regardless of size
    assert k.total("R") == 1


def test_equal_weight_small_bad_line_drags_score(backend):
    k = AgreementKernel(backend)
    for i in range(10000):
        k.submit(Sample(f"A{i}", 0, "R", "A", 0, 0))  # AC1 = 1
    rng = random.Random(1)
    for i in range(100):
        k.submit(Sample(f"B{i}", 0, "R", "B", rng.randint(0, 1), rng.randint(0, 1)))  # AC1≈0
    total = k.total("R")
    # mean of 1 and ~0 → ~0.5, independent of the 10000:100 size ratio
    assert abs(float(total) - 0.5) < 0.1


# --------------------------------------------------------------------------- #
# input coercion
# --------------------------------------------------------------------------- #
def test_accepts_tuples_and_dicts():
    k = AgreementKernel("hash")
    k.submit(("X", 0, "R", "L", 0, 0))
    k.submit({"code": "Y", "version": 0, "region": "R", "line": "L", "judge_a": 1, "judge_b": 1})
    assert k.total("R") == 1


def test_invalid_verdict_rejected():
    with pytest.raises(ValueError):
        Sample("X", 0, "R", "L", 2, 0)


# --------------------------------------------------------------------------- #
# empty / unknown region behaviour
# --------------------------------------------------------------------------- #
def test_unknown_region_raises():
    k = AgreementKernel("hash")
    with pytest.raises(KeyError):
        k.total("nope")


def test_metric_rejects_empty_cell():
    with pytest.raises(ValueError):
        ac1_from_counts((0, 0, 0, 0))


# --------------------------------------------------------------------------- #
# out-of-order arbitration delivery (newer arrives before older)
# --------------------------------------------------------------------------- #
def test_arbitration_arriving_before_original(backend):
    k = AgreementKernel(backend)
    k.submit(Sample("X", 2, "R", "L", 1, 1))  # newer first
    k.submit(Sample("X", 1, "R", "L", 0, 0))  # stale, ignored
    assert k.counts_by_region("R")["L"] == (0, 0, 0, 1)


def test_volume_split_with_reverse_versions(backend):
    k = AgreementKernel(backend)
    for s in [Sample("X", 3, "R", "L", 0, 1), Sample("X", 2, "R", "L", 1, 1), Sample("X", 1, "R", "L", 0, 0)]:
        k.submit(s)
    assert k.counts_by_region("R")["L"] == (0, 0, 1, 0)  # v3 = n01
