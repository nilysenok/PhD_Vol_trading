"""М17 (Р1-A): `--check` ничего не пишет и ловит подмену числа; неизвестный флаг — отказ без записи; мутанты `cmd_check` / `main`."""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys

import pytest

import gl3v_m17_helpers as H

FILES = ("M17_ALL.csv", "M17_TICK.csv", "M17_YEAR.csv", "M17.md")


@pytest.fixture(autouse=True)
def clean_mutants():
    yield
    H.drop_mutants()


@pytest.fixture(scope="module")
def res():
    return H.real("m17_table").build()  # чтение сохранённых рядов, ~9 с; один раз на модуль


def _bump(s: str, step: float, nd: int) -> str:
    return f"{float(s) + step:.{nd}f}"


def subst_csv(text: str, col: int) -> str:
    lines = text.split("\n")
    f = lines[1].split(",")
    f[col] = _bump(f[col], 1e-6, 6)
    lines[1] = ",".join(f)
    return "\n".join(lines)


def subst_md(text: str, after: str) -> str:
    i = text.index(after)
    m = re.compile(r"\d\.\d{4}").search(text, i)
    return text[:m.start()] + _bump(m.group(0), 1e-4, 4) + text[m.end():]


def make_out(tmp_path: pathlib.Path) -> pathlib.Path:
    d = tmp_path / "M17"
    d.mkdir()
    for n in FILES:
        shutil.copy(H.OUT / n, d / n)
    return d


def run_check(tm, res, out, monkeypatch, capsys) -> tuple[int, str]:
    """`cmd_check` на копии каталога; любая запись на диск (write_text/write_bytes/mkdir/open на запись) — отказ теста."""
    def boom(*a, **k):
        raise AssertionError("--check пытается писать на диск")
    with monkeypatch.context() as mp:  # подмены снимаются сразу после вызова (класс № 43/52)
        mp.setattr(tm, "build", lambda: res)
        mp.setattr(tm, "OUT", out)
        mp.setattr(pathlib.Path, "write_text", boom)
        mp.setattr(pathlib.Path, "write_bytes", boom)
        mp.setattr(pathlib.Path, "mkdir", boom)
        rc = tm.cmd_check()
    return rc, capsys.readouterr().out


def check_props(tm, res, tmp_path, monkeypatch, capsys):
    out = make_out(tmp_path)
    before = H.snapshot(out)
    rc, txt = run_check(tm, res, out, monkeypatch, capsys)
    assert rc == 0 and "сверка ок" in txt, f"чистые файлы не прошли --check: {txt}"
    assert H.snapshot(out) == before, "--check изменил файлы"
    orig = {n: (out / n).read_text(encoding="utf-8") for n in FILES}
    cases = {"M17_ALL.csv": subst_csv(orig["M17_ALL.csv"], 7), "M17_TICK.csv": subst_csv(orig["M17_TICK.csv"], 5),
             "M17_YEAR.csv": subst_csv(orig["M17_YEAR.csv"], 4), "M17.md": subst_md(orig["M17.md"], "## 2.1."),
             "M17.md#d1": subst_md(orig["M17.md"], "Подтверждение D1: HAR-J печатный (диссертация), full 2017–2025, D1 ="),
             "M17.md#robust": subst_md(orig["M17.md"], "## 4.1.")}
    for key, bad in cases.items():
        name = key.split("#")[0]
        assert bad != orig[name], f"подмена {key} не изменила текст"
        (out / name).write_text(bad, encoding="utf-8")
        snap = H.snapshot(out)
        rc, txt = run_check(tm, res, out, monkeypatch, capsys)
        assert rc == 1 and name in txt, f"--check не поймал подмену числа в {key}: rc {rc}, {txt[:200]}"
        assert H.snapshot(out) == snap, f"--check после отказа изменил файлы ({key})"
        (out / name).write_text(orig[name], encoding="utf-8")
    (out / "M17.md").unlink()
    rc, txt = run_check(tm, res, out, monkeypatch, capsys)
    assert rc == 1 and "нет файла M17.md" in txt


def test_check_clean_ok_and_catches_substituted_numbers_and_writes_nothing(res, tmp_path, monkeypatch, capsys):
    check_props(H.real("m17_table"), res, tmp_path, monkeypatch, capsys)


MUT_CHECK = {
    "check_skips_md": ('    for name, text in outputs(res).items():\n        p = OUT / name\n        if not p.exists():',
                       '    for name, text in [(k, v) for k, v in outputs(res).items() if k != "M17.md"]:\n        p = OUT / name\n        if not p.exists():'),
    "check_skips_all_csv": ('    for name, text in outputs(res).items():\n        p = OUT / name\n        if not p.exists():',
                            '    for name, text in [(k, v) for k, v in outputs(res).items() if k != "M17_ALL.csv"]:\n        p = OUT / name\n        if not p.exists():'),
    "check_rewrites_file": ('        elif p.read_text(encoding="utf-8") != text:\n            bad.append(f"{name}: расходится с пересборкой из рядов")',
                            '        elif p.read_text(encoding="utf-8") != text:\n            p.write_text(text, encoding="utf-8")'),
}


@pytest.mark.parametrize("tag", sorted(MUT_CHECK))
def test_mutant_of_check_is_caught(tag, res, tmp_path, monkeypatch, capsys):
    m = H.mutant("m17_table", MUT_CHECK[tag], tag=tag)
    with pytest.raises(AssertionError):
        check_props(m, res, tmp_path, monkeypatch, capsys)


# ---- неизвестный флаг: отказ без записи ----
BAD_ARGV = (["--help"], ["--chek"], [], ["-h"], ["--write", "--check"], ["--check", "--write"], ["--check", "--check"], ["--check-known", "--write"])


def cli_props(tm, monkeypatch, capsys):
    calls = []
    for n in ("cmd_write", "cmd_check", "check_known"):
        monkeypatch.setattr(tm, n, lambda n=n: calls.append(n) or 0)
    for argv in BAD_ARGV:
        assert tm.main(argv) == 2, f"{argv}: rc не 2"
        assert not calls, f"{argv}: выполнена команда {calls}"
        assert "использование" in capsys.readouterr().err
    assert tm.main(["--check"]) == 0 and calls == ["cmd_check"]
    assert tm.main(["--write"]) == 0 and calls == ["cmd_check", "cmd_write"]


def test_unknown_flags_refuse_without_any_command(monkeypatch, capsys):
    cli_props(H.real("m17_table"), monkeypatch, capsys)


MUT_CLI = {
    "unknown_flag_writes": (("if len(argv) != 1 or argv[0] not in cmds:", "if len(argv) != 1:"), ("return cmds[argv[0]]()", "return cmds.get(argv[0], cmd_write)()")),
    "two_args_run_first": (("if len(argv) != 1 or", "if len(argv) < 1 or"),),
}


@pytest.mark.parametrize("tag", sorted(MUT_CLI))
def test_mutant_of_cli_is_caught(tag, monkeypatch, capsys):
    m = H.mutant("m17_table", *MUT_CLI[tag], tag=tag)
    with pytest.raises(Exception) as e:  # noqa: PT011 — AssertionError теста или IndexError мутанта: оба = поймано
        cli_props(m, monkeypatch, capsys)
    assert not isinstance(e.value, ModuleNotFoundError)


def test_selfchecks_catch_substituted_d1_or_d2_of_printed_series(res):
    tm = H.real("m17_table")
    assert tm.selfchecks(res) == []
    for col, step in (("D1", 0.01), ("D2", 1e-9)):
        A = res["all"].copy()
        i = A[(A.model == "har_pr") & (A.h == 1) & (A.window == "full")].index[0]
        A.loc[i, col] += step
        msgs = tm.selfchecks({**res, "all": A})
        assert msgs and any(col in x for x in msgs), (col, msgs)


def _cli(*args):
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.common.m17_table", *args], cwd=H.ROOT, capture_output=True, text=True, timeout=300)


@pytest.mark.parametrize("argv", [["--help"], ["--chek"], ["--write", "--check"], []])
def test_real_cli_unknown_flag_rc2_and_real_dir_untouched(argv):
    before = H.snapshot(H.OUT)
    p = _cli(*argv)
    assert p.returncode == 2 and "использование" in p.stderr, (p.returncode, p.stderr[:200])
    assert H.snapshot(H.OUT) == before


def test_real_cli_check_known_rc0_and_check_rc0_writes_nothing():
    p = _cli("--check-known")
    assert p.returncode == 0 and "ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" in p.stdout
    before, n_before = H.snapshot(H.OUT), len(list(H.OUT.rglob("*")))
    p = _cli("--check")
    assert p.returncode == 0 and "сверка ок" in p.stdout, p.stdout[-300:]
    assert H.snapshot(H.OUT) == before and len(list(H.OUT.rglob("*"))) == n_before
