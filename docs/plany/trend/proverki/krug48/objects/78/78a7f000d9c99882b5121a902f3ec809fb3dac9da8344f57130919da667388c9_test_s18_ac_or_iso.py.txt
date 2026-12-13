"""AC-OR-T, тестировщик: изоляция `ac_or` (AC-M25, A.G1; S_AC_SPEC_ADD разд. 1): нет упоминаний функций обучения (`walk2`, `month2`, `walk_variant`, `fit_month`, `choose`, `fit_r`, `fit`:
вызов, атрибут, псевдоним, `getattr`), `importlib`/`__import__`, импорта модулей обучения и обращений к набору "valid"; `--check-iso` печатает `A.G1: OK` и падает на мутанте.
Контракт после исправления автора: статика `scan` + динамика `dynamic` (функции обучения подменены падающими, путь оракула на S-mem′ r = 0; тяжёлая — под `AC_SLOW=1`).
Мутант — копия `ac_or.py` в tmp (`H.iso_mutant`), проверка читает файлы своего каталога; в быстрых тестах `dynamic` копии заменён пустым (статика проверяется отдельно, динамика — в медленных)."""
import os
import subprocess
import sys

import pytest

import s18_ac_or_helpers as H

SLOW = os.environ.get("AC_SLOW") == "1"
TAIL = '\n\nif __name__ == "__main__":'
FORBID = ("walk2", "month2", "walk_variant", "fit_month", "choose", "fit_r", "fit")


@pytest.fixture(autouse=True)
def _guard():
    yield
    H.restore()


def inject(line):
    return [(TAIL, "\n\n" + line + TAIL, 1)]


def run_iso(tmp_path, line, capsys, edits=None):
    m = H.iso_mutant(edits if edits is not None else (inject(line) if line else []), tmp_path)
    m.dynamic = lambda: []
    capsys.readouterr()
    rc = m.check_iso()
    return rc, capsys.readouterr().out


def test_real_check_iso_static_ok_and_prints_a_g1(monkeypatch, capsys):
    X = H.real()[2]
    monkeypatch.setattr(X, "dynamic", lambda: [])
    assert X.check_iso() == 0 and capsys.readouterr().out.startswith("A.G1: OK")


def test_clean_copy_is_ok_mutant_harness_is_sound(tmp_path, capsys):
    rc, out = run_iso(tmp_path, "", capsys)
    assert rc == 0 and out.startswith("A.G1: OK")


@pytest.mark.parametrize("name", FORBID)
@pytest.mark.parametrize("form", ["x = AR.%s(ctx)", "x = %s(ctx)", "f = AR.%s\nx = f(ctx)", "x = getattr(AR, '%s')(ctx)"])
def test_mutation_training_name_is_caught(name, form, tmp_path, capsys):
    rc, out = run_iso(tmp_path, form % name, capsys)
    assert rc == 1 and ("имя обучения" in out or "строка '%s'" % name in out)


@pytest.mark.parametrize("line", ['z = AC.z_of("valid", 0, "cal")', 'S = AC.SEEDS["valid"]', 'w = "valid"'])
def test_mutation_valid_set_is_caught(line, tmp_path, capsys):
    rc, out = run_iso(tmp_path, line, capsys)
    assert rc == 1 and "'valid'" in out


@pytest.mark.parametrize("mod", ["al_rule", "al_tune", "al_syn", "r_walk", "am_walk", "am_run", "al_run", "ac_syn"])
@pytest.mark.parametrize("form", ["from models_v2.s18 import %s", "import models_v2.s18.%s as RW", "from models_v2.s18.%s import x"])
def test_mutation_import_of_training_module_is_caught(mod, form, tmp_path, capsys):
    rc, out = run_iso(tmp_path, form % mod, capsys)
    assert rc == 1 and "импорт %s" % mod in out


@pytest.mark.parametrize("line", ["import importlib; RW = importlib.import_module('models_v2.s18.r_walk')", "RW = __import__('models_v2.s18.r_walk')"])
def test_mutation_dynamic_import_is_caught(line, tmp_path, capsys):
    rc, _ = run_iso(tmp_path, line, capsys)
    assert rc == 1


def test_mutation_inside_function_is_caught(tmp_path, capsys):
    rc, out = run_iso(tmp_path, "", capsys, edits=[("def good(o: dict) -> bool:\n", "def good(o: dict) -> bool:\n    AR.walk2(o)\n", 1)])
    assert rc == 1 and "имя обучения" in out


def test_neutered_scanner_is_reported_by_builtin_mutants(monkeypatch, capsys):
    X = H.real()[2]
    monkeypatch.setattr(X, "scan", lambda src: [])
    monkeypatch.setattr(X, "dynamic", lambda: [])
    assert X.check_iso() == 1 and "не пойман" in capsys.readouterr().out


def test_dynamic_failure_makes_check_iso_fail(monkeypatch, capsys):
    X = H.real()[2]
    monkeypatch.setattr(X, "dynamic", lambda: ["путь оракула вызвал обучение: x"])
    assert X.check_iso() == 1 and "путь оракула" in capsys.readouterr().out


def test_calls_journal_with_valid_set_is_caught(monkeypatch, capsys):
    """Журнал `AC.CALLS` с вызовом не настроечного набора — rc 1; журнал восстанавливается."""
    X, AC = H.real()[2], H.real()[0].AC
    monkeypatch.setattr(X, "dynamic", lambda: [])
    saved = list(AC.CALLS)
    try:
        AC.CALLS.append(("valid", 0, "cal"))
        rc = X.check_iso()
    finally:
        AC.CALLS[:] = saved
    assert rc == 1 and "CALLS" in capsys.readouterr().out and AC.CALLS == saved


def test_theta_or_dynamic_path_never_calls_training(monkeypatch, tmp_path):
    """Динамически: функции обучения подменены на падающие; боевой `theta_or` на искусственных звеньях проходит."""
    import importlib

    from test_s18_ac_or_rule import TH0, E, make_eb, run
    called = []

    def boom(*a, **k):
        called.append(1)
        raise AssertionError("обучение вызвано")
    for mod, names in (("al_rule", ("walk2", "month2")), ("r_walk", ("walk_variant", "fit_month", "choose")), ("r_loss", ("fit_r",)), ("cm_model", ("fit",)),
                       ("cm_walk", ("walk_variant", "fit_month"))):
        m = importlib.import_module("models_v2.s18." + mod)
        for n in names:
            monkeypatch.setattr(m, n, boom, raising=False)
    o, _ = run(monkeypatch, tmp_path, TH0, TH0 + 0.2 * E[2], [TH0 + 0.3 * E[3]], make_eb(TH0))
    assert o["sel"] == "theta_star" and not called and o["bad_calls"] == 0


def cli(*args, mod="models_v2.s18.ac_or"):
    return subprocess.run([sys.executable, "-W", "ignore", "-m", mod, *args], cwd=str(H.ROOT), capture_output=True, text=True)


def test_cli_usage_rc2_for_unknown_and_empty_args():
    H.real()
    assert cli().returncode == 2 and cli("--nonsense").returncode == 2 and "usage" in cli("--bogus").stdout


def test_ac_or_chk_own_entry_really_runs_check():
    snap = H.snapshot()
    p = cli("--check-pre", mod="models_v2.s18.ac_or_chk")
    assert p.returncode == 0 and p.stdout.startswith("O.G2: OK") and H.snapshot() == snap


@pytest.mark.skipif(not SLOW, reason="AC_SLOW=1: динамика --check-iso (L-BFGS-B θ_A на мире mem r = 0, ~минуты)")
@pytest.mark.parametrize("mod", ["models_v2.s18.ac_or", "models_v2.s18.ac_or_x"])
def test_cli_check_iso_prints_a_g1_ok_via_every_entry_read_only(mod):
    snap = H.snapshot()
    p = cli("--check-iso", mod=mod)
    assert p.returncode == 0 and p.stdout.startswith("A.G1: OK"), (p.stdout, p.stderr[-500:])
    assert H.snapshot() == snap, H.changed(snap, H.snapshot())


@pytest.mark.skipif(not SLOW, reason="AC_SLOW=1")
def test_real_dynamic_ok_restores_functions_and_mutation_is_caught(monkeypatch):
    import importlib
    X, O = H.real()[2], H.real()[0]
    rw = importlib.import_module("models_v2.s18.r_walk")
    before = rw.fit_month
    assert X.dynamic() == [] and rw.fit_month is before                           # честный путь: обучение не вызвано, подмены сняты
    monkeypatch.setattr(O, "e_b", lambda W, th: rw.fit_month(None, None, None, None, None))      # мутант: оракул зовёт обучение
    bad = X.dynamic()
    assert bad and "обучение" in bad[0] and rw.fit_month is before                # пойман и функции восстановлены даже после падения
