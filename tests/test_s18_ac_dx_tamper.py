"""AC-DX-T (Ж-271 п. 1): «отчёт из таблиц» — подмена числа в `AC_DX.md` / CSV / REPS / входе и число, вписанное в генератор, ловятся `--check` (класс № 151).
Порча — только в копии дерева (models_v2 + docs/otchety/harj_struct + CHECKPOINT) в tmp_path; боевые файлы не пишутся. `--check` в копии не пишет ничего (sha до/после)."""
import ast
import hashlib
import re
import shutil
import subprocess
import sys

import pytest

import s18_ac_dx_helpers as H


@pytest.fixture
def tree(tmp_path):
    for rel in ("models_v2", "docs/otchety/harj_struct", "docs/otchety/harj_x1/CHECKPOINT.json"):
        src, dst = H.ROOT / rel, tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if src.is_dir() else shutil.copy)(src, dst, **({"ignore": shutil.ignore_patterns("__pycache__")} if src.is_dir() else {}))
    return tmp_path


def check(t):
    return subprocess.run([sys.executable, "-W", "ignore", "models_v2/s18/ac_dx.py", "--check"], cwd=t, capture_output=True, text=True, timeout=600)


def sha(t):
    return {str(p.relative_to(t)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(t.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


def edit(p, old, new, cnt=1):
    s = p.read_text(encoding="utf-8")
    assert s.count(old) >= 1, old
    p.write_text(s.replace(old, new, cnt), encoding="utf-8")


def test_honest_copy_check_rc0_and_writes_nothing(tree):
    before = sha(tree)
    r = check(tree)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sha(tree) == before


def test_substituted_number_in_md_is_caught(tree):
    md = tree / "docs/otchety/harj_struct/AC_DX.md"
    s = md.read_text(encoding="utf-8")
    m = re.search(r"\| mem \| F \| AM \| old \| (\d\.\d{3})", s) or re.search(r"\| (\d\.\d{3,}e?-?\d*) \|", s)
    assert m
    md.write_text(s.replace(m.group(0), m.group(0)[:-1] + ("1" if m.group(0)[-1] != "1" else "2"), 1), encoding="utf-8")
    assert check(tree).returncode != 0


def test_substituted_word_in_md_answer_is_caught(tree):
    edit(tree / "docs/otchety/harj_struct/AC_DX.md", "ухудшает", "улучшает оба, уменьшая преимущество")
    assert check(tree).returncode != 0


def test_substituted_number_in_csv_is_caught(tree):
    p = tree / "docs/otchety/harj_struct/AC_DX.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    i = next(i for i, x in enumerate(lines) if x.startswith("AC.mem.F.d_AM.mean,"))
    k, v, st = lines[i].split(",", 2)
    lines[i] = ",".join((k, repr(float(v) * 1.000001), st))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert check(tree).returncode != 0


def test_substituted_number_in_reps_is_caught(tree):
    p = tree / "docs/otchety/harj_struct/AC_DX_REPS.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    i = next(i for i, x in enumerate(lines) if x.startswith("mem,0,"))
    f = lines[i].split(",")
    f[2] = repr(float(f[2]) + 1e-9)
    lines[i] = ",".join(f)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert check(tree).returncode != 0


def test_substituted_input_repeat_is_caught(tree):
    p = tree / "docs/otchety/harj_struct/S_AL_SYN.csv"
    s = p.read_text(encoding="utf-8").splitlines()
    i = next(i for i, x in enumerate(s) if x.startswith("S.mem.r0.e.AM.old,"))
    k, v, st = s[i].split(",", 2)
    s[i] = ",".join((k, repr(float(v) * 1.01), st))
    p.write_text("\n".join(s) + "\n", encoding="utf-8")
    assert check(tree).returncode != 0      # сверка Y.* (стоп) или расхождение с файлами


def test_number_typed_into_generator_is_caught_by_check(tree):
    edit(tree / "models_v2/s18/ac_dx.py", '% (g("G1", "n_keys"), g("G1", "max_abs_diff"))', '% (999, g("G1", "max_abs_diff"))')
    r = check(tree)
    assert r.returncode == 1 and "расхождение с файлами: ['AC_DX.md']" in r.stdout, r.stdout + r.stderr


def numeric_literals(src: str, fn="render_md") -> list:
    tree = ast.parse(src)
    f = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn)
    return sorted({n.value for n in ast.walk(f) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)})


def test_generator_has_no_typed_result_numbers():
    lits = numeric_literals((H.ROOT / "models_v2/s18/ac_dx.py").read_text(encoding="utf-8"))
    assert set(lits) <= {0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 100}, lits   # индексы, блоки, ×100 в проценты, h[:16] — показ sha


def test_scanner_catches_typed_number_mutant():
    src = (H.ROOT / "models_v2/s18/ac_dx.py").read_text(encoding="utf-8")
    assert 'f4 = lambda v: "%.4g" % v' in src
    mut = src.replace('ci = lambda *k:', 'zz = 0.4567\n    ci = lambda *k:', 1)
    assert 0.4567 in numeric_literals(mut) and 0.4567 not in numeric_literals(src)
