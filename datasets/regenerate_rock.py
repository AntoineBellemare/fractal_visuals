"""Regenerate the crossed rock images from the tracked manifest, and verify them.

Each row of ``pareidolia_rock/manifest.csv`` fixes family, complexity, seed and size,
so the PNGs are rebuilt without re-running the selection. The measured c1, c2, mean
and RMS of every rebuilt image are compared with the manifest.

  python datasets/regenerate_rock.py                 # then: python datasets/make_twins.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "datasets"))
import fractalism as mf  # noqa: E402
from build_pareidolia_rock import measure_all, normalise, reference_marginal  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", dest="root", default=str(ROOT / "datasets" / "pareidolia_rock"))
    ap.add_argument("--normalise", default="affine", choices=["none", "affine", "rank"])
    ap.add_argument("--tol", type=float, default=2e-3)
    args = ap.parse_args()
    root = Path(args.root)
    man = pd.read_csv(root / "manifest.csv")
    (root / "images").mkdir(parents=True, exist_ok=True)
    worst = dict(c1=0.0, c2=0.0, mean=0.0, rms=0.0)
    for i, r in man.iterrows():
        raw = np.asarray(mf.generate(r.family, n=int(r.n), complexity=float(r.complexity),
                                     seed=int(r.seed)), float)
        img = normalise(raw, reference_marginal(int(r.n) ** 2), args.normalise)
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(root / r.image_path, optimize=True)
        m = measure_all(img)
        for k in worst:
            worst[k] = max(worst[k], abs(m[k] - float(r[k])))
        if (i + 1) % 24 == 0:
            print(f"  [{i + 1}/{len(man)}]", flush=True)
    print("largest deviation from the manifest:", {k: round(v, 5) for k, v in worst.items()})
    if max(worst.values()) > args.tol:
        raise SystemExit("regenerated images deviate from the manifest")
    print(f"{len(man)} images match the manifest within {args.tol}")


if __name__ == "__main__":
    main()
