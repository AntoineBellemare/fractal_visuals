"""Regenerate tests/golden.json, the fixed-seed reference for every live family and estimator.

Run only when a change to the output is intended:
    python tests/make_golden.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fractalism as mf  # noqa: E402

N, SEED, CX = 128, 7, 0.5
HERE = os.path.dirname(os.path.abspath(__file__))


def live_families():
    groups = (mf.ROCK_FAMILIES, mf.CLOUD_FAMILIES, mf.FLUID_FAMILIES, mf.BARK_FAMILIES,
              mf.FIRE_FAMILIES, mf.METAL_FAMILIES, mf.LEVY_FAMILIES, mf.WAVELET_FAMILIES,
              mf.ATTRACTOR_FAMILIES, mf.INTERFERENCE_FAMILIES)
    names = []
    for g in groups:
        for f in g:
            if f not in names and not mf.is_retired(f):
                names.append(f)
    return names


def fingerprint(img):
    """Shape, global moments and 4x4 block means of a 2D field."""
    a = np.asarray(img, dtype=float)
    b = a.shape[0] // 4
    blocks = a[:4 * b, :4 * b].reshape(4, b, 4, b).mean(axis=(1, 3))
    return {"shape": list(a.shape), "mean": float(a.mean()), "std": float(a.std()),
            "blocks": [float(v) for v in blocks.ravel()]}


def estimator_values():
    out = {}
    for name, img in (("fbm", mf.generators.fbm_spectral(N, beta=3.0, seed=1)),
                      ("marble", mf.marble(N, seed=1, complexity=0.7))):
        wl = mf.wavelet_leaders_2d(img)
        res = mf.mfdfa_2d(img)
        summ = mf.spectrum_summary(res["q"], res["tau"])
        fd = mf.local_fd_map(img)
        out[name] = {
            "c1": float(wl["c1"]), "c2": float(wl["c2"]),
            "delta_alpha": float(summ["delta_alpha"]), "alpha0": float(summ["alpha0"]),
            "local_fd_mean": float(np.nanmean(fd)),
            "anisotropy_index": float(mf.anisotropy_index(img)),
        }
    return out


def build():
    return {"n": N, "seed": SEED, "complexity": CX,
            "families": {f: fingerprint(mf.generate(f, N, CX, SEED)) for f in live_families()},
            "estimators": estimator_values()}


if __name__ == "__main__":
    path = os.path.join(HERE, "golden.json")
    with open(path, "w") as fh:
        json.dump(build(), fh, indent=1, sort_keys=True)
    print("wrote", path)
