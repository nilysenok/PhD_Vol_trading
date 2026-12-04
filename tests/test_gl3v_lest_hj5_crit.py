"""LEST HJ5: таблица решения В2 (и справочные В1, В3) на синтетике с известным ответом. Мутанты: «ворота по dev вместо full», «порог В2 сдвинут», «ступень без J допущена», «full у ступени, которой он не нужен».
Правило мутанта: подмена функции/порога обязана изменить решение — тест сверяет честное решение и то, что мутант ему не равен."""
from __future__ import annotations

import pytest

from models_v2.gl3v.lest_hj5 import crit, spec as S

TK = [f"T{i:02d}" for i in range(17)]
YR = [2017, 2018, 2019, 2020, 2021]


def mk(n, name, admitted=True, bad_t=0, bad_y=0, crisis=0.0, full=0.65, dev=0.38, e1_t=0.0, e1_y=0.0):
    """Строка ступени: bad_t бумаг и bad_y лет с потерей 1,5 % (> 1,0 %), остальные — 0,5 %."""
    t = {k: (1.5 if i < bad_t else 0.5) for i, k in enumerate(TK)}
    y = {k: (1.5 if i < bad_y else 0.5) for i, k in enumerate(YR)}
    return {"n": n, "name": name, "admitted": admitted, "tickers": t, "years": y, "crisis_pct": crisis, "m17_full": None, "m17_dev": dev, "_full": full,
            "tickers_e1": {k: e1_t for k in TK}, "years_e1": {k: e1_y for k in YR}}


def run(rows):
    calls = []

    def full_of(r):
        calls.append(r["name"])
        return r["_full"]
    return crit.walk(rows, full_of), calls


def ladder():
    return [mk(1, "a", admitted=False, full=0.60),                      # устойчива и ворота, но не HAR-J
            mk(2, "b", bad_t=4),                                          # 13 бумаг — не проходит
            mk(3, "c", bad_y=2),                                          # 3 года — не проходит
            mk(4, "d", crisis=1.01),                                      # кризис выше 1,0
            mk(5, "e", full=0.72),                                        # ворота full не проходит (> 0,7178)
            mk(6, "f", full=0.7178),                                      # граница включительно — проходит
            mk(7, "g", full=0.60)]


def test_b2_takes_first_admitted_passing_all_four_boundaries_included():
    picks, _ = run(ladder())
    assert picks["b2"] == "f"


def test_boundaries_are_inclusive_and_strict_exactly_at_the_limit():
    r = mk(1, "x", bad_t=3)                       # 14 бумаг ≤ 1,0 — проходит
    assert crit.b2_lines({**r, "m17_full": 0.7178}) == {"gate": True, "tickers": True, "years": True, "crisis": True}
    r = mk(1, "x", bad_t=4)                       # 13 бумаг — нет
    assert not crit.b2_lines({**r, "m17_full": 0.7178})["tickers"]
    r = mk(1, "x", bad_y=2)                       # 3 года — нет; 4 года — да
    assert not crit.b2_lines({**r, "m17_full": 0.7})["years"] and crit.b2_lines({**mk(1, "x", bad_y=1), "m17_full": 0.7})["years"]
    edge = {k: 1.0 for k in TK}                   # потеря ровно 1,0 % проходит
    assert crit.b2_lines({**mk(1, "x"), "tickers": edge, "crisis_pct": 1.0, "m17_full": 0.7178})["tickers"]
    assert crit.b2_lines({**mk(1, "x"), "crisis_pct": 1.0})["crisis"] and not crit.b2_lines({**mk(1, "x"), "crisis_pct": 1.0000001})["crisis"]
    assert not crit.b2_lines({**mk(1, "x"), "m17_full": 0.71781})["gate"]


@pytest.mark.parametrize("bad", [None, float("nan")])
def test_empty_or_nan_crisis_window_does_not_pass(bad):
    assert not crit.b2_lines({**mk(1, "x"), "crisis_pct": bad})["crisis"]


def test_non_hj_step_never_chosen_by_b2_but_counted_by_b1():
    picks, _ = run([mk(1, "a", admitted=False, full=0.60), mk(2, "b", full=0.60)])
    assert picks["b2"] == "b" and picks["b1"] == "a"


def test_no_step_passes_gives_none():
    picks, _ = run([mk(1, "a", bad_t=17), mk(2, "b", full=0.9)])
    assert picks["b2"] is None


def test_full_is_computed_lazily_only_where_needed():
    rows = ladder()
    picks, calls = run(rows)
    assert calls == ["a", "e", "f"] or calls == ["a", "e", "f", "g"], calls  # b, c, d провалили dev-условие В2; a — нужна В1
    assert "b" not in calls and "c" not in calls and "d" not in calls
    assert all(r["m17_full"] is None for r in rows if r["name"] in ("b", "c", "d"))


def test_after_all_criteria_resolved_no_more_full():
    rows = [mk(1, "a", full=0.60), mk(2, "b", full=0.60), mk(3, "c", full=0.60)]
    picks, calls = run(rows)
    assert picks == {"b2": "a", "b1": "a", "b3a": "a", "b3b": "a"} and calls == ["a"]


def test_b3_is_reference_only_against_e1_and_uses_three_percent():
    rows = [mk(1, "a", e1_t=3.5, e1_y=3.5, full=0.60), mk(2, "b", e1_t=3.0, e1_y=3.0, full=0.60)]
    picks, _ = run(rows)
    assert picks["b3a"] == "b" and picks["b3b"] == "b"           # ровно 3,0 % проходит
    rows = [mk(1, "a", e1_t=0.0, e1_y=0.0, full=0.60)]
    rows[0]["years_e1"][2019] = 3.5
    picks, _ = run(rows)
    assert picks["b3a"] is None and picks["b3b"] == "a"           # 4 из 5 лет — вариант «4 из 5», не «5 из 5»


def test_b1_b3_do_not_change_b2_choice():
    base = ladder()
    p1, _ = run(base)
    changed = ladder()
    for r in changed:
        r["tickers_e1"] = {k: 99.0 for k in TK}
        r["years_e1"] = {k: 99.0 for k in YR}
    p2, _ = run(changed)
    assert p1["b2"] == p2["b2"] == "f" and p2["b3a"] is None and p2["b3b"] is None


# ---- мутанты ------------------------------------------------------------------------------------------------------------------------------------------------------
def test_mutant_gate_by_dev_instead_of_full_is_caught(monkeypatch):
    rows = [mk(1, "a", full=0.9, dev=0.38), mk(2, "b", full=0.60, dev=0.38)]
    honest, _ = run(rows)
    assert honest["b2"] == "b"
    monkeypatch.setattr(crit, "passes", lambda r, k: crit.dev_ok(r, k) and bool(r["m17_dev"] <= S.GATE))
    mut, _ = run([mk(1, "a", full=0.9, dev=0.38), mk(2, "b", full=0.60, dev=0.38)])
    assert mut["b2"] == "a" != honest["b2"]


@pytest.mark.parametrize("name,val", [("MIN_TICKERS", 13), ("MIN_YEARS", 3), ("LIM_PCT", 1.6), ("GATE", 0.7500)])
def test_mutant_shifted_b2_threshold_is_caught(monkeypatch, name, val):
    honest, _ = run(ladder())
    monkeypatch.setattr(S, name, val)
    mut, _ = run(ladder())
    assert mut["b2"] != honest["b2"] == "f"


def test_mutant_step_without_j_admitted_is_caught(monkeypatch):
    nj = S.HSpec(5, "sum", "pool", 0, False, "lnJ", False, 2)
    assert not S.admitted(nj) and S.members(nj) == {"d", "w", "m"}
    rows = [mk(1, "a", admitted=S.admitted(nj), full=0.6), mk(2, "b", full=0.6)]
    assert run(rows)[0]["b2"] == "b"
    monkeypatch.setattr(S, "admitted", lambda cfg: S.members(cfg) >= {"d", "w", "m"})
    assert S.admitted(nj)
    rows = [mk(1, "a", admitted=S.admitted(nj), full=0.6), mk(2, "b", full=0.6)]
    assert run(rows)[0]["b2"] == "a"                                       # мутант выбрал бы ступень без J: тест на допуск падает


def test_each_missing_member_blocks_admission():
    for rv, jump in (("d", True), ("sum_dw", True), ("wm", True), ("sum", False)):
        assert not S.admitted(S.HSpec(5, rv, "pool", 0, False, "lnJ", jump, 2)), (rv, jump)
    for rv in ("sum", "d_wm", "dwm"):
        assert S.admitted(S.HSpec(5, rv, "pool", 0, False, "lnJ", True, 2))


def test_reserve_sign_and_scale():
    assert crit.reserve_pct(0.6324) == pytest.approx(14.54, abs=0.01)
    assert crit.reserve_pct(0.8) < 0 and crit.reserve_pct(None) is None
