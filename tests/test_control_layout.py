"""The control subpackage and the experiment scripts stay importable and parseable.

The control modules need torch and diffusers, which the test environment may lack,
so they are checked by parsing. Only ``paths`` and the calibrated cascade are run.
"""
import ast
from pathlib import Path

import fractalism as mf
from fractalism.control import paths
from fractalism.generators.cascade_calibration import Calibration

ROOT = Path(__file__).resolve().parents[1]


def test_paths_point_inside_repo():
    assert paths.ROOT == ROOT
    assert paths.PROMPT_BANKS.is_dir()
    assert (paths.PROMPT_BANKS / "prompts.py").exists()


def test_control_is_lazy():
    assert not hasattr(mf, "guidance")


def test_sources_parse():
    files = list((ROOT / "fractalism" / "control").rglob("*.py"))
    files += list((ROOT / "experiments").rglob("*.py"))
    assert len(files) > 60
    for f in files:
        ast.parse(f.read_text(encoding="utf-8"), filename=str(f))


def test_no_script_imports_old_module_names():
    old = {"build_corpus", "train_stage1", "guided_sample", "joint_montage",
           "mf_scaffold", "mf_controlnet"}
    for f in (ROOT / "experiments").rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not old & set(names), (f, names)


def test_calibrated_cascade_runs():
    cal = Calibration.load()
    f = cal.cascade(c1_want=1.3, c2_want=-0.5, n=128, seed=0)
    assert f.shape == (128, 128)


def test_manifest_path_inside_and_outside_repo(tmp_path):
    inside = paths.ROOT / "benchmarks" / "regressor" / "corpus" / "x.npy"
    assert paths.manifest_path(inside) == "benchmarks/regressor/corpus/x.npy"
    outside = tmp_path / "runs" / "x.npy"
    assert Path(paths.manifest_path(outside)).is_absolute()
