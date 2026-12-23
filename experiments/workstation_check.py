"""End-to-end check of the diffusion pipelines on a machine that holds the run artefacts.

Runs the test suite, looks for the corpus and the trained checkpoints, then makes a
few short SDXL runs (guided c2, joint c1 sweep, tile ControlNet). Each step is a
separate process. Logs and a summary go to ``<RUNS>/workstation_check/``.

  python experiments/workstation_check.py            # all steps, about 10 minutes on a 3090. "weak" marks control in the right direction with a small gap
  python experiments/workstation_check.py --quick    # tests and artefact checks only
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fractalism.control.paths import RUNS  # noqa: E402

OUT = RUNS / "workstation_check"
results = []


def record(name, status, detail=""):
    results.append(dict(step=name, status=status, detail=detail))
    print(f"[{status:4s}] {name}  {detail}", flush=True)


def run(name, cmd, timeout=1800):
    """Run one step, keep its log, return (ok, output)."""
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        text, err, ok = p.stdout, p.stderr, p.returncode == 0
    except subprocess.TimeoutExpired as e:
        text, err, ok = f"timeout after {timeout}s\n{e.stdout or ''}", "", False
    (OUT / f"{name}.log").write_text(text + "\n--- stderr ---\n" + err, encoding="utf-8")
    if not ok:  # the error message is the useful line when a step fails
        text = text + "\n" + err
    return ok, text, time.time() - t0


def last_line(text):
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return lines[-1][:120] if lines else ""


def step_environment():
    import torch
    if torch.cuda.is_available():
        gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        record("environment", "ok", f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}, {gb:.0f} GB")
        return True
    record("environment", "FAIL", f"torch {torch.__version__}, CUDA unavailable")
    return False


def step_tests():
    ok, text, dt = run("tests", [sys.executable, "-m", "pytest", "-q"])
    record("tests", "ok" if ok else "FAIL", f"{last_line(text)} ({dt:.0f}s)")


def step_artefacts():
    """Report which run artefacts exist. Returns the set of names found."""
    found = set()
    manifest = RUNS / "corpus" / "manifest.csv"
    if manifest.exists():
        n = sum(1 for _ in manifest.open(encoding="utf-8", errors="replace")) - 1
        record("corpus manifest", "ok", f"{n} rows in {manifest}")
        found.add("corpus")
    else:
        record("corpus manifest", "miss", str(manifest))
    for name in ("latent_model.pt", "joint_model.pt", "pixel_model.pt", "joint_model_before.pt"):
        p = RUNS / name
        if p.exists():
            record(name, "ok", f"{p.stat().st_size / 2**20:.1f} MB")
            found.add(name)
        else:
            record(name, "miss", str(p))
    if (RUNS / "corpus" / "latents.npy").exists():
        found.add("latents")
    return found


def step_guided_c2():
    """Default marble prompt, seed and step count at two c2 targets.

    These are the documented settings (50 steps, guidance scale 200). The lower target
    should measure lower.
    """
    measured = {}
    for target in (-0.10, -0.70):
        ok, text, dt = run(f"guided_c2_{abs(target):.2f}",
                           [sys.executable, "-m", "fractalism.control.guidance",
                            "--c2-target", str(target), "--seed", "0",
                            "--out", str(OUT / "guided")])
        m = re.search(r"measured ([+-]?\d+\.\d+)", text)
        if not ok or not m:
            record(f"guided c2 target {target:+.2f}", "FAIL", last_line(text))
            return
        measured[target] = float(m.group(1))
        record(f"guided c2 target {target:+.2f}", "ok", f"measured {measured[target]:+.3f} ({dt:.0f}s)")
    gap = measured[-0.10] - measured[-0.70]
    status = "ok" if gap > 0.20 else ("weak" if gap > 0 else "FAIL")
    record("guided c2 follows the target", status,
           f"measured gap {gap:+.3f} for a requested gap of +0.60")


def step_joint_c1():
    ok, text, dt = run("joint_c1_sweep",
                       [sys.executable, "-m", "fractalism.control.joint_guidance", "--mode", "c1sweep",
                        "--families", "marble", "--c1-vals", "1.1,1.7",
                        "--out", str(OUT / "joint")])
    got = [(float(a), float(b)) for a, b in re.findall(r"c1t=([+-]?\d+\.\d+) -> c1=(\d+\.\d+)", text)]
    if not ok or len(got) < 2:
        record("joint guidance c1 sweep", "FAIL", f"{last_line(text)} ({dt:.0f}s)")
        return
    gap = got[-1][1] - got[0][1]
    status = "ok" if gap > 0.20 else ("weak" if gap > 0 else "FAIL")
    record("joint guidance c1 sweep", status,
           ", ".join(f"target {t:.2f} -> {m:.3f}" for t, m in got) + f" ({dt:.0f}s)")


def step_eval_joint():
    ok, text, dt = run("eval_joint", [sys.executable, "experiments/regressor_training/eval_joint_compare.py"])
    stats = [ln.strip() for ln in text.splitlines() if "RMSE" in ln or "rmse" in ln][:4]
    record("joint regressor on held-out latents", "ok" if ok else "FAIL",
           (" | ".join(stats) or last_line(text))[:200] + f" ({dt:.0f}s)")


def step_controlnet():
    ok, text, dt = run("controlnet_single",
                       [sys.executable, "-m", "fractalism.control.controlnet", "--mode", "single",
                        "--substrate", "weathered granite rock surface", "--c1-target", "1.3",
                        "--c2-target", "-0.5", "--cn-sweep", "0.9",
                        "--out", str(OUT / "controlnet")])
    m = re.search(r"cn_scale [\d.]+ -> TRUE \(c1=([\d.]+), c2=([+-]?[\d.]+)\)", text)
    detail = f"target (1.30, -0.50) -> measured ({m.group(1)}, {m.group(2)})" if m else last_line(text)
    record("tile ControlNet single render", "ok" if ok and m else "FAIL", f"{detail} ({dt:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tests and artefact checks only")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"run folder: {RUNS}\n")
    gpu = step_environment()
    step_tests()
    found = step_artefacts()
    if args.quick:
        pass
    elif not gpu:
        record("GPU steps", "skip", "no CUDA device")
    else:
        if "latent_model.pt" in found:
            step_guided_c2()
        else:
            record("guided c2", "skip", "latent_model.pt missing")
        if "joint_model.pt" in found:
            step_joint_c1()
            step_controlnet()
        else:
            record("joint guidance and ControlNet", "skip", "joint_model.pt missing")
        if {"joint_model.pt", "joint_model_before.pt", "latents", "corpus"} <= found:
            step_eval_joint()
        else:
            record("joint regressor evaluation", "skip", "needs latents.npy and both joint checkpoints")
    (OUT / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    failed = [r["step"] for r in results if r["status"] == "FAIL"]
    print(f"\n{len(results)} steps, {len(failed)} failed. Summary: {OUT / 'summary.json'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
