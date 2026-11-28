"""Сторож изоляции: `test_gl3v_t4c3_scale.py` не оставляет подмену `role_files` в реальном `t4c3.frame` (класс № 43/52/110).

Раньше `_read` присваивал `mod.role_files = lambda ...` без восстановления, и тесты чтения кадров t4c4 (`test_gl3v_t4c4_frame.py`) в том же процессе
читали «файл» синтетики вместо рядов FIX (6 красных в общем прогоне, зелёные поодиночке).
Здесь: виновник и t4c4-проверка идут одним процессом pytest; мутант «подмена без восстановления» (копия виновника со старым `_read`) обязан дать красное.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CULPRIT = ROOT / "tests/test_gl3v_t4c3_scale.py"
VICTIM = ROOT / "tests/test_gl3v_t4c4_frame.py"
NEW = 'monkeypatch.setattr(mod, "role_files", lambda h, role: [p])'
OLD = "mod.role_files = lambda h, role: [p]"


def _run(*files: Path) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", *map(str, files)]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)


def test_culprit_then_t4c4_frame_in_one_process_is_green():
    r = _run(CULPRIT, VICTIM)
    assert r.returncode == 0, r.stdout[-2000:]


def test_mutant_substitution_without_restore_is_caught(tmp_path):
    src = CULPRIT.read_text(encoding="utf-8")
    assert src.count(NEW) == 1, "сторож устарел: исправление в виновнике не найдено"
    mut = tmp_path / "test_gl3v_t4c3_scale_mut.py"
    mut.write_text(src.replace(NEW, OLD), encoding="utf-8")
    r = _run(mut, VICTIM)
    assert r.returncode != 0 and "test_real_" in r.stdout, "мутант без восстановления не пойман: утечка role_files не видна в t4c4"
