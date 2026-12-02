"""№ 152 (Л3, Ж-334): обход сегфолта «lightgbm/xgboost, затем torch» в тестах gl3v. Обход — импорт `models_v2.s14` (torch на 1 поток и 1 interop) в тестовых файлах,
которые доводят до вычислений torch; код `models_v2/gl3v/m7*` (sha заморозок) не правится.
(а) дочерний процесс: boosters → тестовый модуль с обходом → одно обучение `m7.nn.train_one` на малой синтетике: rc 0; мутант без обхода — rc 139/-11 либо skip «наблюдение»
(как `tests/test_v2_v7_fin2_omp.py`);
(б) сканер: каждый `tests/test_gl3v_*.py`, импортирующий torch-модуль, содержит строку обхода выше этого импорта; мутант «строка удалена» ловится (копия в tmp)."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
PIN = re.compile(r"^[ \t]*import models_v2\.s14\b[^\n]*№ 152[^\n]*\n?", re.M)
# импорт, после которого в процессе возможны вычисления torch: сам torch, m7.nn, m7z.nn3_* / nn_close* / gjr_nn_years (последний тянет nn_close_tab → m7.nn)
TORCH_IMPORT = re.compile(
    r"^\s*(?:import torch\b|from torch\b|torch\s*=\s*pytest\.importorskip\(\s*[\"']torch|from models_v2\.gl3v\.m7 import[^\n]*\bnn\b"
    r"|from models_v2\.gl3v\.m7z import[^\n]*\b(?:nn3_\w+|nn_close\w*|gjr_nn_years)\b|from models_v2\.gl3v\.m7\.nn import|from models_v2\.gl3v\.m7z\.(?:nn3_|nn_close)\w* import)",
    re.M)
CHILD = """import importlib.util, sys
%s
spec = importlib.util.spec_from_file_location("omp152_mod", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
import torch
from models_v2.gl3v.m7 import nn, spec as S
S.EPOCHS = 2
g = torch.Generator().manual_seed(0)
X, Y = torch.randn(64, 5, 3, generator=g), torch.randn(64, generator=g)
yh, ep, best = nn.train_one(X, Y, X[:16], Y[:16], X[:8], "gru", 1)
print("OK", len(yh), ep)
"""


def violations(text: str) -> list[str]:
    """Замечания к одному тестовому файлу: торч-импорт без обхода выше него."""
    m = TORCH_IMPORT.search(text)
    if not m:
        return []
    p = PIN.search(text)
    if p is None:
        return ["нет строки обхода № 152"]
    if p.start() > m.start():
        return ["строка обхода № 152 стоит ниже импорта torch-модуля"]
    return []


def _files():
    return sorted(f for f in TESTS.glob("test_gl3v_*.py") if f.name != Path(__file__).name)  # свой файл: строки torch — в тексте дочернего скрипта


def _run(tmp_path, boosters: str, module: Path):
    script = tmp_path / "child.py"
    script.write_text(CHILD % boosters, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{TESTS}"}
    return subprocess.run([sys.executable, "-W", "ignore", str(script), str(module)], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)


def _stripped(tmp_path: Path) -> Path:
    src = (TESTS / "test_gl3v_m7_nn.py").read_text(encoding="utf-8")
    assert PIN.search(src)
    bad = tmp_path / "test_gl3v_m7_nn_nopin.py"
    bad.write_text(PIN.sub("", src), encoding="utf-8")
    return bad


@pytest.mark.parametrize("boosters", ["import lightgbm", "import xgboost", "import lightgbm, xgboost"])
def test_booster_then_pinned_test_module_then_nn_training_ok(tmp_path, boosters):
    r = _run(tmp_path, boosters, TESTS / "test_gl3v_m7_nn.py")
    assert r.returncode == 0 and "OK" in r.stdout, (r.returncode, r.stderr[-500:])


def test_mutation_without_pin_crashes_or_is_recorded(tmp_path):
    """Без строки обхода ожидается rc 139/-11; если на этой машине не падает — наблюдение, не утверждение (как test_v2_v7_fin2_omp)."""
    r = _run(tmp_path, "import lightgbm, xgboost", _stripped(tmp_path))
    if r.returncode == 0:
        pytest.skip("наблюдение: без обхода процесс на этой машине не упал (rc 0) — мутация не воспроизводится в одиночном процессе")
    assert r.returncode in (139, -11), (r.returncode, r.stderr[-300:])


def test_every_torch_importing_gl3v_test_file_has_pin_above_import():
    bad = {f.name: v for f in _files() if (v := violations(f.read_text(encoding="utf-8")))}
    assert not bad, bad


def test_scanner_sees_the_known_torch_files():
    """Сканер не слепой: известные файлы, доводящие до torch, им найдены (иначе «0 нарушений» ничего не значит)."""
    hit = {f.name for f in _files() if TORCH_IMPORT.search(f.read_text(encoding="utf-8"))}
    assert {"test_gl3v_m7_nn.py", "test_gl3v_nn3_fit.py", "test_gl3v_nn3_report.py", "test_gl3v_m7t_nn.py", "test_gl3v_proc_r_sber.py"} <= hit


def test_mutation_pin_line_removed_is_caught(tmp_path):
    src = (TESTS / "test_gl3v_m7_nn.py").read_text(encoding="utf-8")
    assert violations(src) == []
    assert violations(PIN.sub("", src)) == ["нет строки обхода № 152"]
    # мутант «обход ниже импорта»: строка перенесена под импорт torch-модуля
    line = PIN.search(src).group(0).strip()
    low = PIN.sub("", src).replace("from models_v2.gl3v.m7 import nn, run, spec\n", "from models_v2.gl3v.m7 import nn, run, spec\n" + line + "\n")
    assert violations(low) == ["строка обхода № 152 стоит ниже импорта torch-модуля"]
    # копия файла в tmp: сканер видит удаление и в файле на диске
    (tmp_path / "t.py").write_text(PIN.sub("", src), encoding="utf-8")
    assert violations((tmp_path / "t.py").read_text(encoding="utf-8"))
