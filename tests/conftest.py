"""Shared pytest fixtures and helpers for the dairy sensory kernel tests."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from dairy_agreement import AgreementKernel, Sample


@pytest.fixture(params=["hash", "column"])
def backend(request):
    return request.param


@pytest.fixture
def kernel(backend):
    return AgreementKernel(backend)


def make_stream(seed=0, n=2000, regions=3, lines=3, codes_mod=None):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        code = f"L{(i % codes_mod) if codes_mod else i}"
        ver = rng.randint(0, 5)
        reg = ["华东", "华南", "西南"][rng.randrange(regions)]
        line = ["常温奶", "低温发酵乳", "高端酸奶", "巴氏鲜奶"][rng.randrange(lines)]
        a = rng.randint(0, 1)
        b = rng.randint(0, 1)
        out.append(Sample(code, ver, reg, line, a, b))
    return out
