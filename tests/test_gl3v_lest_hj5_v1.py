"""LEST HJ5, Ж-348: правило В1-Ж348 на синтетической таблице с известным ответом, допуск, регистрация full до счёта, отказы. Реальные ряды здесь не считаются; боевой реестр и ряды не трогаются (класс № 226 а).
Мутанты: «ступень без m / с одной оценкой выбрана», «порядок по М17 вместо ключа», «порог устойчивости отсекает», «ворота по dev», «full у ступени выше выбранной», «счёт до регистрации»."""
from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_hj5 import calc, crit, spec as S, tab, v1

TK = [f"T{i:02d}" for i in range(17)]
YR = [2017, 2018, 2019, 2020, 2021]
REAL_REG = reestr.REESTR


def row(n, name, eligible=True, full=0.65, dev=0.38, bad=False):
    """Строка обхода; bad — устойчивость В2 провалена по всем порогам (бумаги, годы, кризис), ворота — по full."""
    t = {k: (3.0 if bad else 0.5) for k in TK}
    return {"n": n, "name": name, "eligible": eligible, "admitted": eligible, "m17_full": None, "m17_dev": dev, "_full": full, "tickers": t, "years": {y: (3.0 if bad else 0.5) for y in YR},
            "crisis_pct": 40.0 if bad else 0.0, "tickers_e1": t, "years_e1": {y: 0.0 for y in YR}}


def run(rows):
    calls = []

    def full_of(r):
        calls.append(r["name"])
        return r["_full"]
    return v1.choose(rows, full_of), calls


def ladder():
    return [row(1, "a", eligible=False, full=0.50), row(2, "b", full=0.72), row(3, "c", full=0.7178), row(4, "d", full=0.60)]


def test_first_eligible_with_full_not_above_gate_is_chosen_boundary_included_and_nothing_above_is_computed():
    chosen, calls = run(ladder())
    assert chosen == "c" and calls == ["b", "c"]          # a не допущена (full не нужен), d выше выбранной — full не считается


def test_gate_is_inclusive_and_strict():
    assert run([row(1, "x", full=0.7178)])[0] == "x" and run([row(1, "x", full=0.71781)])[0] is None and run([row(1, "x", full=0.7178), row(2, "y", full=0.6)])[0] == "x"


def test_none_passes_gives_none_and_every_eligible_is_walked():
    chosen, calls = run([row(1, "a", full=0.8), row(2, "b", eligible=False, full=0.5), row(3, "c", full=0.9)])
    assert chosen is None and calls == ["a", "c"]


def test_first_in_key_order_not_minimum_and_mutant_order_by_m17_is_caught(monkeypatch):
    rows = lambda: [row(1, "a", full=0.70), row(2, "b", full=0.60)]  # noqa: E731
    assert run(rows())[0] == "a"
    monkeypatch.setattr(v1, "order", lambda rs: sorted(rs, key=lambda r: r["_full"]))
    assert run(rows())[0] == "b" != "a"


def test_stability_thresholds_do_not_cut_and_mutant_that_cuts_is_caught(monkeypatch):
    rows = lambda: [row(1, "a", full=0.65, bad=True), row(2, "b", full=0.60)]  # noqa: E731
    assert not crit.dev_ok(rows()[0], "b2") and run(rows())[0] == "a"
    monkeypatch.setattr(v1, "usable", lambda r: bool(r["eligible"] and crit.dev_ok(r, "b2")))
    assert run(rows())[0] == "b"


def test_gate_is_on_full_not_dev_and_mutant_is_caught(monkeypatch):
    rows = lambda: [row(1, "a", full=0.90, dev=0.38), row(2, "b", full=0.60, dev=0.38)]  # noqa: E731
    assert run(rows())[0] == "b"
    monkeypatch.setattr(v1, "gate_value", lambda r: r["m17_dev"])
    assert run(rows())[0] == "a"


@pytest.mark.parametrize("rv,jump,k,ok", [("sum", True, 2, True), ("sum", True, 1, True), ("d_wm", True, 2, True), ("sum_dw", True, 2, False), ("wm", True, 1, False), ("d", True, 2, False),
                                          ("sum", False, 2, False), ("sum", True, 9, False), ("sum", True, 3, False)])
def test_eligibility_known_answers(rv, jump, k, ok):
    assert v1.eligible(S.HSpec(5, rv, "pool", 0, False, "lnJ", jump, k)) is ok


def test_ladder_eligibility_is_steps_7_to_24():
    assert [st.n for st in S.LADDER if v1.eligible(S.cfg_of(st.raw))] == list(range(7, 25))


def test_mutant_step_without_m_or_with_one_estimate_is_caught(monkeypatch):
    no_m, one_est = S.HSpec(5, "sum_dw", "pool", 0, False, "lnJ", True, 2), S.HSpec(5, "sum", "pool", 0, False, "lnJ", True, 9)
    mk = lambda: [row(1, "a", eligible=v1.eligible(no_m), full=0.6), row(2, "b", eligible=v1.eligible(one_est), full=0.6), row(3, "c", full=0.65)]  # noqa: E731
    assert run(mk())[0] == "c"
    monkeypatch.setattr(S, "admitted", lambda cfg: S.members(cfg) >= {"d", "w", "J"})
    assert run(mk())[0] == "a"                                         # мутант: ступень без m выбрана
    monkeypatch.undo()
    monkeypatch.setattr(v1, "MAX_K", 9)
    monkeypatch.setattr(v1, "MIN_REEST_FULL", 1)
    assert run(mk())[0] == "b"                                         # мутант: ступень с одной оценкой на старте выбрана


def test_full_above_chosen_is_reported_unless_it_is_a_prior_series():
    rows = [row(i, n) for i, n in enumerate("abcde", 1)]
    assert v1.above_problems(rows, "c", set(), set(), set()) == []
    assert v1.above_problems(rows, "c", {"d"}, set(), set()) and v1.above_problems(rows, "c", set(), set(), {"e"})
    assert v1.above_problems(rows, "c", {"d"}, {"d"}, {"d"}) == [] and v1.above_problems(rows, "b", {"c"}, set(), set()) and v1.above_problems(rows, None, {"c"}, set(), set()) == []


class Stub:
    """Движок-заглушка: кадр full из нескольких строк до 2025 включительно."""

    def __init__(self, last="2025-12-30"):
        self.last, self.calls = last, 0

    def final(self, st, window):
        self.calls += 1
        return pd.DataFrame({"date": pd.to_datetime(["2025-12-29", self.last]), "ticker": "A", "rv": 1.0, "f": 1.0})

    def pick(self, st):
        return st.kl


@pytest.fixture
def world(tmp_path, monkeypatch):
    mine = lambda: [(r["kind"], r["id"], r.get("time")) for r in reestr.read(REAL_REG) if r["id"].startswith("LEST.V1.HJ5.")]  # noqa: E731
    before = mine()
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "ряды")
    monkeypatch.setattr(S, "RESULT", tmp_path / "rezultat")
    monkeypatch.setattr(S, "inputs_sha", lambda: "f" * 64)
    monkeypatch.setattr(tab, "m17_win", lambda fr, w: 0.65)
    S.OUT.mkdir(parents=True)
    yield tmp_path
    assert mine() == before, "тест записал свои строки в боевой реестр"


L1 = S.BY_NAME["L1"]


def test_compute_refuses_before_registration_and_writes_nothing(world):
    eng = Stub()
    with pytest.raises(SystemExit, match="не зарегистрирован до счёта"):
        v1.compute_full(eng, L1)
    assert eng.calls == 0 and not list(S.OUT.glob("*.parquet")) and not S.REGISTRY.exists()


def test_registered_then_computed_series_is_later_than_registration_and_result_recorded(world):
    v1.register_full(L1)
    reg = v1.reg_row(L1)
    assert reg["scope"] == "full" and reg["h"] == "5" and reg["id"] == "LEST.V1.HJ5.L1.full" and reg["code_sha"] == S.code_sha() and f"карточка {S.card_sha()[:16]}" in reg["note"]
    assert v1.compute_full(Stub(), L1) == 0.65
    p = S.series_path(L1, "full")
    assert datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") >= reg["time"]
    rows = reestr.read(S.REGISTRY)
    assert [(r["kind"], r["scope"]) for r in rows] == [("reg", "full"), ("res", "full")] and float(rows[1]["qlike_dev"]) == 0.65
    with pytest.raises(SystemExit, match="уже записан"):
        v1.compute_full(Stub(), L1)
    with pytest.raises(reestr.RegistryError):
        v1.register_full(L1)


def test_changed_code_or_card_after_registration_stops_the_calculation(world, monkeypatch):
    v1.register_full(L1)
    real_code = S.code_sha
    monkeypatch.setattr(S, "code_sha", lambda: "0" * 64)
    with pytest.raises(SystemExit, match="sha кода изменился"):
        v1.compute_full(Stub(), L1)
    monkeypatch.setattr(S, "code_sha", real_code)
    monkeypatch.setattr(S, "card_sha", lambda: "1" * 64)
    with pytest.raises(SystemExit, match="карточка изменена"):
        v1.compute_full(Stub(), L1)
    assert not list(S.OUT.glob("*.parquet"))


def test_dates_after_2025_are_refused_and_no_series_is_written(world):
    v1.register_full(L1)
    with pytest.raises(calc.Beyond2025):
        v1.compute_full(Stub(last="2026-01-12"), L1)
    assert not list(S.OUT.glob("*.parquet"))


def test_full_of_registers_each_step_just_before_its_calculation_and_check_mode_computes_nothing(world):
    r = {"name": "L1"}
    with pytest.raises(SystemExit, match="проверка ничего не считает"):
        v1.make_full_of(Stub(), False)(r)
    assert not S.REGISTRY.exists()
    fn = v1.make_full_of(Stub(), True)
    assert fn(r) == 0.65 and [(x["kind"], x["id"]) for x in reestr.read(S.REGISTRY)] == [("reg", "LEST.V1.HJ5.L1.full"), ("res", "LEST.V1.HJ5.L1.full")]
    assert fn(r) == 0.65 and len(reestr.read(S.REGISTRY)) == 2          # второй вызов читает ряд, не регистрирует и не считает


def test_unknown_flag_and_second_run_are_refused_without_writing(world, capsys):
    assert v1.main(["--help"]) == 2 and not v1.outdir().exists()
    v1.outdir().mkdir(parents=True)
    (v1.outdir() / "REZULTAT_V1.md").write_text("x")
    with pytest.raises(SystemExit, match="уже записаны"):
        v1.run_v1()
    assert os.listdir(v1.outdir()) == ["REZULTAT_V1.md"]
