"""xgbtik st13: сводка сверки (`st13_sverka.metrics`): отклонения от цели, односторонняя мера B (только хуже цели), числа хуже цели > 5 %, IRAO, М16 без IRAO; отказ без открытия пар.

Известный ответ: факт = цель × 1,04 → +4 %, B = 4 %, ничего хуже 5 %; факт = цель × 1,07 на одном числе → B = 7 %, одно число хуже 5 %; факт = цель × 0,6 в меру не входит (вниз не штрафуется).
"""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import otchet_popytki as P, st13_sverka as V

T = {(w, h): 1.0 + 0.1 * h + (0.0 if w == "full" else 0.5) for w in ("full", "test2019") for h in (1, 5, 22)}


def fake(k_full=1.04, k_19=1.04, odd=None):
    byh = {}
    for h in (1, 5, 22):
        f, t = T[("full", h)] * k_full, T[("test2019", h)] * k_19
        if odd and odd[1] == h:
            f = T[("full", h)] * odd[0]
        byh[h] = {"full": f, "t19": t, "dev": 0.3, "tik_full": pd.Series({"IRAO": 1.5, "SBER": 0.2}), "tik_t19": pd.Series({"IRAO": 2.5, "SBER": 0.3}), "m16_full": 0.7, "m16_t19": 0.8}
    return {("T12_17o_d", "T2p"): byh}


def get(rows, pokaz, h, okno):
    return [r[6] for r in rows if r[3] == pokaz and r[4] == h and r[5] == okno][0]


def test_metrics_known_deviation_and_measure():
    rows = V.metrics(fake(), T)
    assert get(rows, "otkl_pct", 5, "full") == pytest.approx(4.0) and get(rows, "B_pct", 0, "6 chisel") == pytest.approx(4.0) and get(rows, "chisla_huzhe_5pct", 0, "6 chisel") == 0
    assert get(rows, "QLIKE", 1, "full") == 1.5 and get(rows, "QLIKE", 22, "2019") == 2.5 and get(rows, "M16_bez_IRAO", 5, "full") == 0.7 and get(rows, "M17_dev", 1, "dev") == 0.3


def test_measure_counts_only_worse_than_target_and_over_5_percent():
    rows = V.metrics(fake(odd=(1.07, 5)), T)
    assert get(rows, "B_pct", 0, "6 chisel") == pytest.approx(7.0) and get(rows, "chisla_huzhe_5pct", 0, "6 chisel") == 1
    rows = V.metrics(fake(k_full=0.6, k_19=0.6), T)  # намного лучше цели: вклад 0, отклонение отрицательное
    assert get(rows, "B_pct", 0, "6 chisel") == 0 and get(rows, "otkl_pct", 1, "full") == pytest.approx(-40.0) and get(rows, "chisla_huzhe_5pct", 0, "6 chisel") == 0


def test_build_refuses_when_pairs_not_opened(tmp_path):
    ctx = P.Ctx(doc=tmp_path)
    (tmp_path / "POPYTKI.csv").write_text("popytka;krug;stupen;forma;data_vremya;okna_otkryty;sha_vhodov;sha_koda;reshenie_vladeltsa\n1;5;T12_17o;T2p;x;y;a;b;c\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        V.build(ctx)
    assert "не открыты" in str(e.value)
