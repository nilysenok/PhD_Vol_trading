"""LEST HJ5, Ж-349: правило коридора на синтетической таблице с известным ответом (границы 0,703 и 0,740 входят), остановка на первой ступени в коридоре, условие переоценки, регистрация full до счёта, отказы.
Реальные ряды здесь не считаются; боевой реестр и ряды не трогаются (класс № 226 а). Мутанты: «остановка не срабатывает (считает ниже ступени в коридоре)», «коридор по dev вместо full», «граница сдвинута (в т. ч. строгое неравенство)»,
«расчёт до регистрации», «ступень с одной оценкой на старте засчитана»."""
from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_hj5 import calc, kor, kor_tab as T, spec as S, tab

REAL_REG = reestr.REESTR
P1, L3 = S.BY_NAME["P1"], S.BY_NAME["L3"]


def row(n, name, dev=0.38, har=True, reest=True, rng=(0.0, 9.0)):
    return {"n": n, "name": name, "id": f"id.{name}", "har": har, "missing": [] if har else ["m"], "reest_ok": reest, "m17_dev": dev, "m17_full": None, "exp_rng": rng, "exp_text": "x",
            "params": 4, "est_dev": 12, "k": 2, "reest_full": 5, "kl": "KL0"}


def run(rows, full):
    calls = []

    def full_of(r):
        calls.append(r["name"])
        return full[r["name"]], "old"
    return kor.walk(rows, full_of), calls


def scenario():
    """a ниже, b выше цели, c ровно на нижней границе (в коридоре), d ниже — не должна считаться; у b dev лежит в коридоре, у c и d — нет."""
    rows = [row(1, "a", dev=0.40), row(2, "b", dev=0.71), row(3, "c", dev=0.40), row(4, "d", dev=0.40), row(5, "e", dev=0.40)]
    return rows, {"a": 0.6324, "b": 0.7706, "c": 0.703, "d": 0.65, "e": 0.72}


def known_answer_walk():
    rows, full = scenario()
    stop, calls = run(rows, full)
    assert stop == "c" and calls == ["a", "b", "c"]
    assert [r["in_corr"] for r in rows[:3]] == [False, False, True] and [r["pos"] for r in rows[:3]] == ["ниже коридора", "выше цели (цель не достигнута)", "в коридоре"]
    assert [r["stopped_by"] for r in rows[3:]] == ["c", "c"] and all(r["m17_full"] is None and r["decision"] == "не считался: остановка на c" for r in rows[3:])
    assert rows[2]["stop"] and rows[2]["decision"].startswith("СТОП") and not rows[0]["stop"]


def known_answer_edges():
    for v, want in ((0.703, True), (0.740, True), (0.70299, False), (0.74001, False), (0.7030000001, True), (0.6324, False), (0.7469, False), (0.5, False)):
        assert kor.in_corridor(v) is want, v
    assert kor.in_corridor(None) is False


def test_constants_are_owner_corridor_and_target_buffer():
    assert (kor.CORR_LO, kor.CORR_HI) == (0.703, 0.740) and kor.CORR_HI == S.TARGET and kor.CORR_LO == round(0.95 * S.TARGET, 4)
    plan = (S.ROOT / "docs/plany/lestnicy/CIKLY_KORIDOR.md").read_text()
    assert "| HAR-J h5 | 0,703–0,740 |" in plan and T.cor_text(kor.CORR_LO, kor.CORR_HI) == "0,703–0,740"


def test_corridor_edges_known_answer():
    known_answer_edges()


def test_walk_stops_at_first_in_corridor_and_never_asks_below():
    known_answer_walk()


def test_upper_boundary_is_in_and_stops():
    rows = [row(1, "a"), row(2, "b")]
    stop, calls = run(rows, {"a": 0.740, "b": 0.72})
    assert stop == "a" and calls == ["a"] and rows[0]["in_corr"] and rows[1]["stopped_by"] == "a"


def test_none_in_corridor_walks_every_step_to_the_floor():
    rows = [row(1, "a"), row(2, "b"), row(3, "c")]
    stop, calls = run(rows, {"a": 0.63, "b": 0.77, "c": 0.93})
    assert stop is None and calls == ["a", "b", "c"] and not any(r["stop"] for r in rows) and all(r["decision"].startswith("дальше") for r in rows)


def test_not_har_in_corridor_stops_and_is_marked_for_owner():
    rows = [row(1, "a"), row(2, "n", har=False)]
    stop, _ = run(rows, {"a": 0.63, "n": 0.72})
    assert stop == "n" and "решение владельца" in rows[1]["decision"] and "нет m" in rows[1]["decision"]
    assert T.first_line(rows, 0.703, 0.740).startswith("Ступень в коридоре 0,703–0,740: n") and "НЕ HAR" in T.first_line(rows, 0.703, 0.740)


def test_step_with_rare_reestimation_is_marked_and_not_counted_in_corridor():
    rows = [row(1, "c1", reest=False), row(2, "b")]
    stop, calls = run(rows, {"c1": 0.72, "b": 0.60})
    assert stop is None and calls == ["c1", "b"] and rows[0]["in_corr"] is False and "переоценка реже раза в два года" in rows[0]["decision"]


def test_reestimation_condition_known_answers_from_code():
    assert all(kor.reest_ok(S.cfg_of(S.BY_NAME[n].raw)) for _, n, _, _ in kor.PLAN)                    # все 11 ступеней: k ≤ 2, не меньше двух якорей на full
    assert not kor.reest_ok(S.with_k(S.cfg_of("L1"), 9)) and not kor.reest_ok(S.with_k(S.cfg_of("L1"), 3)) and kor.reest_ok(S.with_k(S.cfg_of("L1"), 2))


def test_plan_is_the_eleven_steps_in_plan_order_and_ladder_is_downwards():
    assert [(n, name) for n, name, _, _ in kor.PLAN] == list(enumerate(["P1", "L3", "L2", "P1k0", "L1", "N2", "N2k0", "DW", "L0b", "DJ", "L0a"], 1))
    ns = [S.BY_NAME[name].n for _, name, _, _ in kor.PLAN]
    assert ns == list(range(11, 0, -1))


def mutant_caught(monkeypatch, attr, fn, scenario_fn):
    scenario_fn()                                               # честный код проходит
    monkeypatch.setattr(kor, attr, fn)
    with pytest.raises(AssertionError):
        scenario_fn()                                           # мутант — нет
    monkeypatch.undo()


def test_mutant_stop_does_not_fire_is_caught(monkeypatch):
    mutant_caught(monkeypatch, "should_stop", lambda r: False, known_answer_walk)


def test_mutant_corridor_by_dev_instead_of_full_is_caught(monkeypatch):
    mutant_caught(monkeypatch, "gate_value", lambda r: r["m17_dev"], known_answer_walk)


@pytest.mark.parametrize("lo,hi", [(0.7031, 0.740), (0.7029, 0.740), (0.703, 0.7399), (0.703, 0.7401)])
def test_mutant_shifted_boundary_is_caught(monkeypatch, lo, hi):
    scenario_fn = lambda: (known_answer_edges(), known_answer_walk())  # noqa: E731
    scenario_fn()
    monkeypatch.setattr(kor, "CORR_LO", lo)
    monkeypatch.setattr(kor, "CORR_HI", hi)
    with pytest.raises(AssertionError):
        scenario_fn()


def test_mutant_strict_inequality_is_caught(monkeypatch):
    mutant_caught(monkeypatch, "in_corridor", lambda m: m is not None and kor.CORR_LO < m < kor.CORR_HI, known_answer_edges)


def test_mutant_rare_reestimation_counted_is_caught(monkeypatch):
    def scen():
        rows = [row(1, "c1", reest=False), row(2, "b")]
        stop, calls = run(rows, {"c1": 0.72, "b": 0.60})
        assert stop is None and calls == ["c1", "b"]
    mutant_caught(monkeypatch, "counts", lambda r: kor.in_corridor(r["m17_full"]), scen)


def test_cikly_frame_and_first_line_known_answers():
    rows, full = scenario()
    run(rows, full)
    fr = T.cikly_frame(rows, 0.703, 0.740)
    assert list(fr["М17_full"][3:]) == ["не считался: остановка на c"] * 2 and list(fr["в_коридоре"][:3]) == ["нет", "нет", "да"] and list(fr["цикл"]) == [f"H5-{i}" for i in range(1, 6)]
    assert T.first_line(rows, 0.703, 0.740).startswith("Ступень в коридоре 0,703–0,740: c")
    rows2 = [row(1, "a"), row(2, "z")]
    run(rows2, {"a": 0.77, "z": 0.93})
    assert T.first_line(rows2, 0.703, 0.740).startswith("Пол достигнут вне коридора: запас задан целью, упрощать некуда (пол z")
    assert T.neighbours(rows2, 0.6324, 0.703, 0.740) == ((0.6324, "S1 (старт)"), (0.77, "a"))


def test_neighbours_nearest_below_and_above_by_value():
    rows = [row(1, "a"), row(2, "b"), row(3, "c"), row(4, "d")]
    run(rows, {"a": 0.6435, "b": 0.7469, "c": 0.7706, "d": 0.627})
    assert T.neighbours(rows, 0.6324, 0.703, 0.740) == ((0.6435, "a"), (0.7469, "b"))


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
    mine = lambda: [(r["kind"], r["id"], r.get("time")) for r in reestr.read(REAL_REG) if r["id"].startswith("LEST.KOR.HJ5.")]  # noqa: E731
    before = mine()
    monkeypatch.setattr(S, "REGISTRY", tmp_path / "REESTR.csv")
    monkeypatch.setattr(S, "OUT", tmp_path / "ряды")
    monkeypatch.setattr(S, "RESULT", tmp_path / "rezultat")
    monkeypatch.setattr(S, "inputs_sha", lambda: "f" * 64)
    monkeypatch.setattr(tab, "m17_win", lambda fr, w: 0.65)
    S.OUT.mkdir(parents=True)
    yield tmp_path
    assert mine() == before, "тест записал свои строки в боевой реестр"


def test_compute_refuses_before_registration_and_writes_nothing(world):
    eng = Stub()
    with pytest.raises(SystemExit, match="не зарегистрирован до счёта"):
        kor.compute_full(eng, P1)
    assert eng.calls == 0 and not list(S.OUT.rglob("*.parquet")) and not S.REGISTRY.exists()


def test_mutant_calculation_without_registration_check_is_caught(world, monkeypatch):
    def scen():
        eng = Stub()
        try:
            kor.compute_full(eng, P1)
        except (SystemExit, reestr.RegistryError):                # мутант без проверки считает и пишет ряд, а запись результата уже падает — но ряд записан
            pass
        assert eng.calls == 0 and not list(S.OUT.rglob("*.parquet"))
    scen()
    monkeypatch.setattr(kor, "need_reg", lambda st: {})
    with pytest.raises(AssertionError):
        scen()


def test_registered_then_computed_series_is_later_than_registration_in_kor_dir_and_result_recorded(world):
    kor.register_full(P1)
    reg = kor.reg_row("LEST.KOR.HJ5.P1.full")
    assert reg["scope"] == "full" and reg["h"] == "5" and reg["cycle"] == "LEST-HJ5-KOR" and reg["code_sha"] == S.code_sha() and f"карточка {S.card_sha()[:16]}" in reg["note"]
    assert kor.compute_full(Stub(), P1) == 0.65
    p = kor.kor_path(P1)
    assert p.parent.name == "KOR" and not S.series_path(P1, "full").exists() and datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") >= reg["time"]
    rows = reestr.read(S.REGISTRY)
    assert [(r["kind"], r["scope"]) for r in rows] == [("reg", "full"), ("res", "full")] and float(rows[1]["qlike_dev"]) == 0.65
    with pytest.raises(SystemExit, match="уже записан"):
        kor.compute_full(Stub(), P1)
    with pytest.raises(reestr.RegistryError):
        kor.register_full(P1)


def test_changed_code_or_card_after_registration_stops_the_calculation(world, monkeypatch):
    kor.register_full(L3)
    real_code = S.code_sha
    monkeypatch.setattr(S, "code_sha", lambda: "0" * 64)
    with pytest.raises(SystemExit, match="sha кода изменился"):
        kor.compute_full(Stub(), L3)
    monkeypatch.setattr(S, "code_sha", real_code)
    monkeypatch.setattr(S, "card_sha", lambda: "1" * 64)
    with pytest.raises(SystemExit, match="карточка изменена"):
        kor.compute_full(Stub(), L3)
    assert not list(S.OUT.rglob("*.parquet"))


def test_dates_after_2025_are_refused_and_no_series_is_written(world):
    kor.register_full(P1)
    with pytest.raises(calc.Beyond2025):
        kor.compute_full(Stub(last="2026-01-12"), P1)
    assert not list(S.OUT.rglob("*.parquet"))


def test_full_of_registers_just_before_calculation_reads_existing_series_and_check_mode_computes_nothing(world):
    r = {"st": P1}
    with pytest.raises(SystemExit, match="проверка ничего не считает"):
        kor.make_full_of(Stub(), False)(r)
    assert not S.REGISTRY.exists()
    fn = kor.make_full_of(Stub(), True)
    assert fn(r) == (0.65, "kor") and [(x["kind"], x["id"]) for x in reestr.read(S.REGISTRY)] == [("reg", "LEST.KOR.HJ5.P1.full"), ("res", "LEST.KOR.HJ5.P1.full")]
    assert fn(r) == (0.65, "kor") and len(reestr.read(S.REGISTRY)) == 2          # второй вызов читает ряд: не регистрирует и не считает
    S.series_path(L3, "full").write_bytes(kor.kor_path(P1).read_bytes())
    assert kor.make_full_of(Stub(), False)({"st": L3}) == (0.65, "old")           # ряд, посчитанный до правила, читается как есть


def test_registered_but_not_computed_step_is_resumed_without_second_registration(world):
    kor.register_full(P1)
    assert kor.make_full_of(Stub(), True)({"st": P1}) == (0.65, "kor") and [x["kind"] for x in reestr.read(S.REGISTRY)] == ["reg", "res"]


def test_unknown_flag_and_second_run_are_refused_without_writing(world):
    assert kor.main(["--help"]) == 2 and not kor.cikly_dir().exists()
    kor.cikly_dir().mkdir(parents=True)
    (kor.cikly_dir() / "ITOG.md").write_text("x")
    with pytest.raises(SystemExit, match="уже записаны"):
        kor.run_kor()
    assert os.listdir(kor.cikly_dir()) == ["ITOG.md"]


def test_write_text_never_overwrites_with_different_content(tmp_path):
    p = tmp_path / "a" / "SHAG.md"
    kor.write_text(p, "x")
    kor.write_text(p, "x")
    with pytest.raises(SystemExit, match="не перезаписывается"):
        kor.write_text(p, "y")
