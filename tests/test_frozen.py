"""Fixed-seed regression tests. Every live family and the core estimators must reproduce
tests/golden.json. Regenerate the reference with tests/make_golden.py when a change to
the output is intended."""
import json
import os

import numpy as np
import pytest

import fractalism as mf
from make_golden import fingerprint, estimator_values, live_families

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "golden.json")) as fh:
    GOLDEN = json.load(fh)

SLOW = {"eddies", "vorticity"}          # Navier-Stokes simulations, about 20 s each
ATOL = 1e-6
# A chaotic map amplifies last-bit differences between platforms, so it gets a wider band.
FAMILY_ATOL = {"de_jong_attractor": 1e-2}


def _params():
    for fam in sorted(GOLDEN["families"]):
        marks = [pytest.mark.slow] if fam in SLOW else []
        yield pytest.param(fam, marks=marks, id=fam)


def test_golden_covers_every_live_family():
    assert sorted(live_families()) == sorted(GOLDEN["families"])


@pytest.mark.parametrize("family", list(_params()))
def test_family_reproduces_reference(family):
    img = mf.generate(family, GOLDEN["n"], GOLDEN["complexity"], GOLDEN["seed"])
    got, ref = fingerprint(img), GOLDEN["families"][family]
    atol = FAMILY_ATOL.get(family, ATOL)
    assert got["shape"] == ref["shape"]
    assert np.isfinite(np.asarray(img)).all()
    np.testing.assert_allclose(got["mean"], ref["mean"], atol=atol)
    np.testing.assert_allclose(got["std"], ref["std"], atol=atol)
    np.testing.assert_allclose(got["blocks"], ref["blocks"], atol=atol)


def test_estimators_reproduce_reference():
    got = estimator_values()
    for image, ref in GOLDEN["estimators"].items():
        for key, value in ref.items():
            np.testing.assert_allclose(got[image][key], value, atol=ATOL,
                                       err_msg=f"{image}.{key}")
