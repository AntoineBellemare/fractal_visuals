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
