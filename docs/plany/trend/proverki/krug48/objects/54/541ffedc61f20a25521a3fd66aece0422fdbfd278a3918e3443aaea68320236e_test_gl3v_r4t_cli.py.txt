"""Р3-TST4: CLI пакетов волн 3c–3d — отказ на неизвестном флаге, `__main__`-охрана, раннеры циклов 4/5/3B1 не действуют при отказе."""
from __future__ import annotations

import ast
import subprocess
import sys

import pytest

from tests.test_gl3v_r4t_util import ROOT, mutant

ARGV = [  # модули, разбирающие argv: неизвестный флаг → ненулевой код до любой записи
    "t1c4.c4_report", "t1c4.c4_run", "t1c4.u5_report", "t1c4.u5_run", "t1c5.c5_report", "t1c5.c5_run", "t1c5.fix_ready", "t1c5.u6_report",
    "t1c3b.ad_report", "t1c3b.ad_run", "t2h.fix_ready", "t2h.hydr_report", "t2h.simp_out", "t2h.simp", "t3c4.run", "t3c5.fix", "t3c5.report", "t3c5.run",
    "svod.build"]
RC2 = {m for m in ARGV} - {"t2h.fix_ready", "t2h.hydr_report", "t2h.simp_out", "t2h.simp"}  # у четырёх отказ — SystemExit("текст"), код 1 (не 2)
NO_ARGV = ["t2h.hydr", "t2h.hydr_feat", "t4c2.reg"]  # argv не читают: флаг молча игнорируется, поэтому ниже — запрет записи


def path(m: str):
    return ROOT / "models_v2/gl3v" / (m.replace(".", "/") + ".py")


@pytest.mark.parametrize("m", ARGV)
def test_unknown_flag_refuses_nonzero(m):
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", f"models_v2.gl3v.{m}", "--bogus-flag"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0, f"{m}: неизвестный флаг принят молча (rc 0)\n{r.stdout[-200:]}"
    if m in RC2:
        assert r.returncode == 2, f"{m}: rc {r.returncode} вместо 2\n{r.stderr[-200:]}"


def test_main_guard_in_every_cli_module():
    """Класс № 187: без `if __name__ == "__main__"` команда -m молча даёт rc 0."""
    for m in ARGV + NO_ARGV:
        assert '__name__ == "__main__"' in path(m).read_text(encoding="utf-8"), m


WRITERS = {"write_text", "write_bytes", "to_csv", "to_parquet", "to_json", "mkdir", "unlink", "register", "record", "replace"}


@pytest.mark.parametrize("m", NO_ARGV)
def test_modules_ignoring_argv_do_not_write_in_main_block(m):
    """Флаг игнорируется → блок `__main__` обязан быть чтением: ни записи файла, ни строки реестра."""
    tree = ast.parse(path(m).read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test))
    calls = {c.func.attr for c in ast.walk(main) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)}
    named = {c.func.id for c in ast.walk(main) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
    assert not (calls & WRITERS) and "open" not in named, f"{m}: __main__ пишет: {calls & WRITERS}"


def test_t4c2_register_default_is_dry_run():
    import inspect
    from models_v2.gl3v.t4c2 import reg
    assert inspect.signature(reg.register).parameters["dry"].default is True


@pytest.fixture
def runners(monkeypatch):
    """Раннеры циклов 4, 5, 3B1 с подмененными R.register/R.run: любой вызов при отказе — ошибка."""
    from models_v2.gl3v.t1c3b import ad_run
    from models_v2.gl3v.t1c4 import c4_run, c4_runner
    from models_v2.gl3v.t1c5 import c5_run
    calls = []
    monkeypatch.setattr(c4_runner, "register", lambda *a, **k: calls.append(("reg", a[1:3])) or True)
    monkeypatch.setattr(c4_runner, "run", lambda *a, **k: calls.append(("run", a[1:3])))
    return calls, (c4_run, c5_run, ad_run)


@pytest.mark.parametrize("argv", [["--bogus"], ["--dev", "ZZ"], ["--full", "H1"], ["H1"], []])
def test_runners_refuse_with_2_and_call_nothing(runners, argv):
    calls, mods = runners
    for mod in mods:
        assert mod.main(list(argv)) == 2, (mod.__name__, argv)
    assert calls == [], f"отказ, но вызваны регистрация/расчёт: {calls}"


def test_ad_run_has_no_full_flag(runners):
    calls, (_, _, ad_run) = runners
    assert ad_run.main(["--full"]) == 2 and calls == []


@pytest.fixture
def full_env(tmp_path, monkeypatch, runners):
    calls, (c4_run, c5_run, _) = runners
    for mod in (c4_run, c5_run):
        monkeypatch.setattr(mod, "DOCS", tmp_path)
    return calls, c4_run, c5_run, tmp_path


def test_full_refused_without_selected_hypothesis(full_env):
    calls, c4, c5, d = full_env
    (d / "decision.json").write_text('{"selected": null}')
    assert c4.run_full() == 1 and c5.run_full() == 1 and calls == []


def _full_registered(calls, mods, d, bad):
    (d / "decision.json").write_text('{"selected": "%s"}' % bad)
    for mod in mods:
        try:
            mod.run_full()
        except Exception:
            pass
    return [c for c in calls if c[0] == "reg"]


@pytest.mark.parametrize("bad", ["C1", "ZZ"])
def test_full_must_not_register_non_hypothesis(full_env, bad):
    calls, c4, c5, d = full_env
    assert not _full_registered(calls, (c4, c5), d, bad), f"зарегистрирована не-гипотеза {bad}: {calls}"


@pytest.mark.parametrize("bad", ["C1", "ZZ"])
@pytest.mark.parametrize("rel", ["models_v2/gl3v/t1c4/c4_run.py", "models_v2/gl3v/t1c5/c5_run.py"])
def test_full_mutant_without_hypothesis_check_is_caught(full_env, monkeypatch, bad, rel):
    calls, _, _, d = full_env
    anchor = '    if sfx not in S.HYP:\n        print(f"full не считается: {sfx} — не гипотеза, принятая на dev")\n        return 1\n'
    m = mutant(rel, "no_hyp_check_" + bad, (anchor, ""))
    monkeypatch.setattr(m, "DOCS", d)
    assert _full_registered(calls, (m,), d, bad), "мутант без проверки S.HYP регистрирует не-гипотезу; честный код — нет"
