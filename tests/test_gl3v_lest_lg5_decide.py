"""Лестница LG5: таблица решения В2 на синтетике с известным ответом; мутанты «ворота по dev», «порог сдвинут», «лучшая вместо первой» ловятся."""
from __future__ import annotations

import pytest

from models_v2.gl3v.lest_lg5 import decide

GATE = 0.776


def st(sid="A1", full=0.70, dev=0.37, t=14, y=4, cr=1.0, **kw) -> dict:
    ey = {2017: 1.0, 2018: 2.0, 2019: 3.0, 2020: 0.5, 2021: 1.0}
    et = {f"T{i}": 1.0 for i in range(16)} | {"T16": 4.0}
    return {"sid": sid, "variant": "K", "id": sid + ".K", "m17_full": full, "m17_dev": dev, "tickers_ok": t, "years_ok": y, "crisis_pct": cr, "exact_years": ey, "exact_tickers": et,
            "exact_crisis_pct": 1.0, "m17_dev_": dev, "reserve_pct": 0.0, "admitted": True} | kw


def test_boundaries_are_inclusive_known_answer():
    r = decide.b2(st(full=GATE, t=14, y=4, cr=1.0), GATE)
    assert r == {"gate": True, "tickers": True, "years": True, "crisis": True, "pass": True}


@pytest.mark.parametrize("kw,row", [({"full": 0.7761}, "gate"), ({"t": 13}, "tickers"), ({"y": 3}, "years"), ({"cr": 1.0001}, "crisis"), ({"cr": None}, "crisis")])
def test_each_row_fails_alone(kw, row):
    r = decide.b2(st(**kw), GATE)
    assert r[row] is False and r["pass"] is False and all(r[k] for k in decide.ROWS if k != row)


def test_mutant_gate_by_dev_instead_of_full_is_caught():
    s = st(full=0.9, dev=0.37)
    assert decide.b2(s, GATE)["pass"] is False
    assert decide.b2(s, GATE, gate_key="m17_dev")["pass"] is True  # мутант пропустил бы: тест выше падает на мутации


def test_mutant_shifted_threshold_is_caught():
    s = st(cr=1.2, t=13)
    assert decide.b2(s, GATE)["pass"] is False
    assert decide.b2(s, GATE, lim=1.5, min_t=13)["pass"] is True


def test_selection_is_first_passing_not_best_m17():
    stats = [st("A1", full=0.70, t=12), st("A2", full=0.69, cr=3.0), st("A3", full=0.60), st("A4", full=0.50)]
    d = decide.decision(stats, GATE)
    assert d["B2"]["sid"] == "A3"
    best = min((s for s in stats if decide.b2(s, GATE)["pass"]), key=lambda s: s["m17_full"])
    assert best["sid"] == "A4" != d["B2"]["sid"]  # «лучшая по М17» — другая ступень


def test_b1_gate_only_and_b3_against_exact_do_not_change_b2():
    stats = [st("A1", full=0.70, t=1, y=0, cr=9.0), st("A2", full=0.70)]
    d = decide.decision(stats, GATE)
    assert d["B1"]["sid"] == "A1" and d["B2"]["sid"] == "A2"
    # границы В3 включительно: год 3,0 %, бумага 4,0 %, кризис 1,0 % — проходит
    assert decide.b3(st(), GATE) == {"gate": True, "years": True, "tickers": True, "crisis": True, "pass": True}
    assert decide.b3(st(cr=1.0, exact_tickers={"T0": 4.01}), GATE)["tickers"] is False


def test_b3_years_over_3_percent_fails():
    s = st()
    s["exact_years"] = dict(s["exact_years"]) | {2019: 3.01}
    assert decide.b3(s, GATE)["years"] is False


def test_not_admitted_stage_is_skipped():
    stats = [st("A1", admitted=False), st("A2")]
    assert decide.decision(stats, GATE)["B2"]["sid"] == "A2"


def test_nothing_passes_gives_none():
    assert decide.decision([st(t=0)], GATE)["B2"] is None
