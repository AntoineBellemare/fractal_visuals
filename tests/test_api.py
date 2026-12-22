"""Public-API checks that hold regardless of the reference values."""
import numpy as np
import pytest

import fractalism as mf


def test_every_exported_name_exists():
    missing = [name for name in mf.__all__ if not hasattr(mf, name)]
    assert missing == []


def test_grayscale_field_is_unit_range():
    img = mf.marble(64, seed=0, complexity=0.5)
    assert img.shape == (64, 64)
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_same_seed_gives_same_image():
    a = mf.prescribed_cascade(64, seed=3)
    b = mf.prescribed_cascade(64, seed=3)
    np.testing.assert_array_equal(a, b)


def test_monofractal_anchor_has_small_c2():
    fbm = mf.generators.fbm_spectral(256, beta=3.0, seed=0)
    assert abs(mf.wavelet_leaders_2d(fbm)["c2"]) < 0.05


def test_retired_family_raises_with_replacement():
    with pytest.raises(mf.RetiredFamilyError, match="cascade_lognormal"):
        mf.generate("choppy", 64, 0.5, 0)
    assert mf.resolve_family("choppy", allow_retired=True) == "cascade_lognormal"


def test_withdrawn_family_never_redirects():
    with pytest.raises(mf.RetiredFamilyError):
        mf.resolve_family("plume", allow_retired=True)
