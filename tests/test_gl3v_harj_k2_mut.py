"""HARJ-K2, мутанты: копия модуля с подложенной правкой (в памяти, на диск не пишется); проверка известного ответа обязана проходить на боевом модуле и падать на мутанте.
Мутанты карточки круга 2 (разд. 7): «исключена только пара с целью, окно не проверено», «порог ln 5 заменён списком дат», «исключение применено и к строкам оценки», «σ̂² с дефектными парами», «закрыто + 1», «ворота по dev»,
«выбор по минимуму full», «full выше выбранной до записи выбора», «расчёт до регистрации»."""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import pytest

from models_v2.gl3v.harj_k2 import core, defect, run, spec as S, walk
from tests.test_gl3v_harj_k2_known import DEFECT, anchor, check_eval_keys, check_pairs, synth


def mutant(mod_name: str, *repl: tuple):
    """Копия модуля с заменами (каждая обязана встретиться ровно один раз); относительные импорты работают."""
    mod = importlib.import_module(mod_name)
    src = Path(mod.__file__).read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутация: фрагмент встречается {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(f"{mod_name}__mut", loader=None))
    m.__package__, m.__file__ = mod.__package__, mod.__file__
    exec(compile(src, mod.__file__, "exec"), m.__dict__)
    return m


@pytest.fixture(scope="module")
def p():
    return synth(defect_at=DEFECT)


def test_mutant_window_not_checked_fails(p):
    days = defect.scan(p)
    check_pairs(defect, p, days)
    with pytest.raises(AssertionError):
        check_pairs(mutant("models_v2.gl3v.harj_k2.defect", ("            flag[j:j + WIN] = True\n", "            pass\n")), p, days)


def test_mutant_target_not_checked_fails(p):
    days = defect.scan(p)
    with pytest.raises(AssertionError):
        check_pairs(mutant("models_v2.gl3v.harj_k2.defect", ("            if j - h >= 0:\n                flag[j - h] = True\n", "")), p, days)


def test_mutant_date_list_instead_of_rule_fails(p):
    """Порог ln 5 заменён списком дат (дата IRAO из круга 1): дефект другой бумаги и даты не найден."""
    assert len(defect.scan(p)) == 1
    mut = mutant("models_v2.gl3v.harj_k2.defect", ("    hit = r.abs() > LN5\n", "    hit = (p['ticker'] == 'IRAO') & (p['date'] == '2015-01-20')\n"))
    assert len(mut.scan(p)) == 0


def test_mutant_threshold_changed_fails(p):
    mut = mutant("models_v2.gl3v.harj_k2.defect", ("LN5 = float(np.log(5.0))", "LN5 = float(np.log(500.0))"))
    assert len(mut.scan(p)) == 0, "порог 500 пропускает ×107"


def test_mutant_exclusion_applied_to_evaluation_rows_fails():
    check_eval_keys(core)
    with pytest.raises(AssertionError):
        check_eval_keys(mutant("models_v2.gl3v.harj_k2.core", ("        te = _test(pr, y, cfg)\n", "        te = drop_bad(pr, _test(pr, y, cfg), bad)\n")))


def test_mutant_sigma2_with_defect_pairs_fails(p):
    st, bad = S.by(1, "1a"), defect.bad_pairs(p, defect.scan(p), 1)  # уровни: дефект на шкале RV виден (в ln-форме он мягкий)
    good = anchor(p, st, bad, True)
    mut = anchor(p, st, bad, True, mod=mutant("models_v2.gl3v.harj_k2.core", ("    s2_rows = fit_rows\n", "    s2_rows = tr0\n")))
    assert good["s2"] < 1e-6 and good["s2"] < 0.01 * mut["s2"], "σ̂² с дефектными парами обязана быть на порядки больше"


def test_mutant_closed_plus_one_fails(p):
    """«Закрыто + 1»: обучение якоря a — до 31.12.(a − 1) вместо 31.12.(a − 2): защита падает PitError, боевой код проходит."""
    st, bad = S.by(1, "1v"), defect.bad_pairs(p, defect.scan(p), 1)
    anchor(p, st, bad, True, a=2019)
    mut = mutant("models_v2.gl3v.harj_k2.core", ('wf.split(pr, a, 0, cfg["rule"], cfg["freq"], cfg["window"], 0), pr, None, a)[0]', 'wf.split(pr, a + 1, 0, cfg["rule"], cfg["freq"], cfg["window"], 0), pr, None, a)[0]'))
    with pytest.raises(Exception) as e:  # класс исключения у копии модуля свой
        anchor(p, st, bad, True, a=2019, mod=mut)
    assert e.type.__name__ == "PitError"


class Log:
    """Лента событий обхода: full открывается («full»), выбор записан («select»); dev_q — числа dev (для мутанта «ворота по dev»)."""

    DEV = {"1a": 0.4, "1b": 0.4, "1v": 0.4, "2": 0.3, "3": 0.3}

    def __init__(self, q: dict):
        self.q, self.log = q, []

    def __call__(self, s):
        self.log.append(("full", s.n))
        return self.q[s.n]

    def dev_q(self, s):
        return self.DEV[s.n]

    def on_select(self, s, q):
        self.log.append(("select", s.n))


STEPS5 = S.STEPS[5][:5]  # 1a 1b 1v 2 3
ADM = {s.n: True for s in S.STEPS[5]}
Q = {"1a": 1.3, "1b": 0.79, "1v": 0.75, "2": 0.631, "3": 0.60}  # ступень 3 ниже всех, но первая прошедшая ворота 0,74 — 2
WANT = [("full", "1a"), ("full", "1b"), ("full", "1v"), ("full", "2"), ("select", "2")]


def check_walk(mod) -> None:
    """Первая снизу прошедшая ворота по full — 2; выбор записан сразу после её full; full ступени 3 не открывался."""
    L = Log(Q)
    sel, done = mod.choose(STEPS5, ADM, L, 0.74, L.on_select)
    assert sel is not None and sel.n == "2" and L.log == WANT and "3" not in done


def test_walk_first_pass_and_record_before_next_full():
    check_walk(walk)


@pytest.mark.parametrize("repl", [
    [("        q = q_full(s)\n", "        q = q_full.dev_q(s)\n")],
    [("            return s, done\n    return None, done\n", "            pass\n    best = min(done, key=done.get)\n    return next(x for x in steps if x.n == best), done\n")],
    [("    done = {}\n    for s in steps:", "    done = {x.n: q_full(x) for x in steps if admitted[x.n]}\n    for s in steps:")],
    [("            return s, done\n    return None, done\n", "            last = s\n    return last, done\n")],
], ids=["ворота_по_dev", "минимум_full", "full_выше_до_записи", "без_остановки"])
def test_mutant_walk_fails(repl):
    with pytest.raises(AssertionError):
        check_walk(mutant("models_v2.gl3v.harj_k2.walk", *repl))


def test_nonadmitted_step_is_skipped_not_opened():
    L = Log(Q)
    sel, _ = walk.choose(STEPS5, {**ADM, "1a": False, "1b": False}, L, 0.74, L.on_select)
    assert ("full", "1a") not in L.log and ("full", "1b") not in L.log and sel.n == "2"


def test_mutant_run_without_registration_fails(tmp_path, monkeypatch):
    """Расчёт до регистрации: боевой cmd_dev отказывает ДО обучения и ничего не пишет; мутант без проверки доходит до расчёта."""
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    calls = []

    def fake_series(*a, **k):
        calls.append(a)
        raise RuntimeError("считали")

    monkeypatch.setattr(core, "series", fake_series)
    with pytest.raises(SystemExit):
        run.cmd_dev()
    assert not calls and not (tmp_path / "out").exists()
    mut = mutant("models_v2.gl3v.harj_k2.run", ("    reg.need_registered()\n    if (S.OUT / DEV).exists():", "    if (S.OUT / DEV).exists():"))
    with pytest.raises(RuntimeError):
        mut.cmd_dev()
    assert calls
