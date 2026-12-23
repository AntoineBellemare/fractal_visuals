"""Locations shared by the control modules and the experiment scripts.

ROOT          repository root (the package is used from a source checkout or
              an editable install).
RUNS          run artefacts: corpus, checkpoints and per-experiment outputs.
              Defaults to ``benchmarks/regressor`` and follows the
              ``FRACTALISM_RUNS`` environment variable when it is set.
PROMPT_BANKS  folder of prompt modules (``prompts``, ``prompts_intricate``,
              ...) that the samplers load by name.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("FRACTALISM_RUNS", ROOT / "benchmarks" / "regressor"))
PROMPT_BANKS = Path(__file__).resolve().parent / "prompt_banks"


def manifest_path(path):
    """Path as stored in a manifest: relative to ROOT when inside the repo, absolute otherwise.

    Readers resolve a relative entry against ROOT and take an absolute one as it is, so a
    run folder set with FRACTALISM_RUNS outside the repo works.
    """
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()
