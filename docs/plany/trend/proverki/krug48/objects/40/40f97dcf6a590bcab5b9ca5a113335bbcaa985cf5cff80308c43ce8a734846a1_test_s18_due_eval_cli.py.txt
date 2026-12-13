"""UE, Т-В, CLI `due_eval` (№ 187): точка входа под `if __name__ == "__main__"` (без неё `-m ... --check` молча rc 0 или исполняется при импорте), справка rc 2, отказ `--write` / `--check`
на корне без регистрации и без создания файлов. Боевой корень не затрагивается: `W1_ROOT` — временный."""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_due_eval_helpers import ROOT, make_root, snap  # noqa: E402
from s18_due_helpers import guard_snapshot  # noqa: E402
from models_v2.s18 import due_eval as EV  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def guard_real():
    before = guard_snapshot()
    yield
    assert guard_snapshot() == before


def has_guard(src: str) -> bool:
    return any(isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and getattr(n.test.left, "id", "") == "__name__" for n in ast.parse(src).body)


def test_entry_points_under_main_guard():
    for m in ("due_eval", "due_doc"):
        src = (ROOT / "models_v2/s18" / (m + ".py")).read_text(encoding="utf-8")
        assert has_guard(src) and not has_guard(src.replace("if __name__ == \"__main__\":", "if True:"))             # мутант «без охраны» не проходит


def test_usage_rc2_in_process_and_as_module(tmp_path):
    assert EV.main([]) == 2 and EV.main(["--bogus"]) == 2 and EV.main(["--write", "--check"]) == 2
    env = {"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", "W1_ROOT": str(tmp_path)}
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.due_eval", "--bogus"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and "использование" in r.stdout


@pytest.mark.parametrize("flag", ["--write", "--check"])
def test_cli_on_unregistered_root_refuses_and_creates_nothing(tmp_path, monkeypatch, flag):
    ps = make_root(tmp_path / "r")                                                                    # ключ S.UE.registered без reg_sha256 / REG.json → require отказывает до чтения рядов
    monkeypatch.setenv("W1_ROOT", str(ps.root))
    before = snap(ps.root)
    with pytest.raises(SystemExit):
        EV.main([flag])
    assert snap(ps.root) == before


def test_module_run_on_unregistered_root_nonzero_and_nothing_written(tmp_path):
    ps = make_root(tmp_path / "r")
    before = snap(ps.root)
    env = {"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", "W1_ROOT": str(ps.root), "OMP_NUM_THREADS": "1"}
    for flag in ("--write", "--check"):
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.due_eval", flag], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode != 0 and snap(ps.root) == before                                          # отказ, а не молчаливый rc 0 (охрана __main__ работает)
