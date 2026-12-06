"""HARJ-ITOG2 (блок 8, круг 2): два периода рядом — «до 2025» и «до 03.02.2026» (`i2_period`). Известный ответ на синтетике: у каждой бумаги по одной строке в году, r = rv/f задан, потеря строки = q(r) = r − ln r − 1.
Мутанты: 2026 год входит в «среднее по годам»; строка с датой цели после 03.02.2026 входит в период; год по дате цели вместо даты прогноза; доля замен без строк rv ≤ 0 (единое определение — все строки ряда)."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.harj_itog2 import i2_period as P, i2_spec as S
from tests.test_gl3v_harj_gl3_metriki import F0, q, syn

H = S.HORIZONS


def full_frame(c2017: float = 2.0) -> pd.DataFrame:
    """Девять лет по одной строке на бумагу: 2017 — r = c2017, остальные r = 1 (потеря 0)."""
    d = syn({(2017, 0): c2017} | {(y, 0): 1.0 for y in range(2018, 2026)})
    return d.assign(repl=False)


def y26_frame(r: float = 3.0, k: int = 0, shift: int = 1) -> pd.DataFrame:
    """Одна строка 2026 года на бумагу (дата 05.01.2026 + k дней, цель через `shift` дней), r задан."""
    return syn({(2026, k): r}, tp_shift_days=shift).assign(repl=False)


def tick_rows(date: str, tp: str, r: float, rv_zero: bool = False, repl: bool = False) -> pd.DataFrame:
    """Строки на все 17 бумаг с заданными датой прогноза и датой цели."""
    return pd.DataFrame([{"date": pd.Timestamp(date), "tp": pd.Timestamp(tp), "ticker": t, "rv": 0.0 if rv_zero else r * F0, "f": F0, "repl": repl, "anchor": "x"} for t in data.TICKERS])


def test_period_numbers_known_answer_and_nine_year_mean_excludes_2026():
    """До 2025: q(2)/9. До 03.02.2026: (q(2) + q(3))/10. Среднее по годам — девять лет: q(2)/9; мутант (десять лет с 2026) даёт (q(2) + q(3))/10."""
    full, z = full_frame(), y26_frame()
    b = P.frame_b(full, z)
    ys = P.year_m17(b)
    assert P.mean9(ys) == pytest.approx(q(2.0) / 9, rel=1e-12)
    assert float(ys.mean()) == pytest.approx((q(2.0) + q(3.0)) / 10, rel=1e-12) and float(ys.mean()) != pytest.approx(P.mean9(ys), rel=1e-6)  # мутант «2026 в среднем по годам» отличается
    Zf, Z26 = {h: full for h in H}, {h: z for h in H}
    Zt = {h: syn({(2018, 0): 1.0, (2019, 0): 1.0}).assign(repl=False) for h in H}
    s = P.six(Zf, Zt, Z26)
    assert s["A"][0][1] == pytest.approx(q(2.0) / 9, rel=1e-12) and s["B"][0][1] == pytest.approx((q(2.0) + q(3.0)) / 10, rel=1e-12)
    assert s["god"][0][1] == pytest.approx(q(2.0) / 9, rel=1e-12) and s["A"][1][1] == 0.0
    t = P.chisla_table(Zf, Zt, Z26)
    r = t[(t["h"] == 1) & (t["число"] == "full")].iloc[0]
    assert r["среднее_по_годам_9"] == pytest.approx(q(2.0) / 9, rel=1e-12) and r["до_03.02.2026"] == pytest.approx((q(2.0) + q(3.0)) / 10, rel=1e-12)
    assert r["откл_до_03.02.2026_%"] == pytest.approx(100 * ((q(2.0) + q(3.0)) / 10 / S.FULL_GOAL[1] - 1), rel=1e-12)


def test_target_after_limit_not_in_period_and_date_after_limit_refused():
    """Строка 2026 с датой прогноза 03.02.2026 и целью 10.02.2026 в период не входит (число не меняется); дата прогноза позже 03.02.2026 — отказ."""
    full, z = full_frame(), y26_frame()
    late = y26_frame(r=100.0, k=29, shift=7)  # прогноз 03.02.2026, цель 10.02.2026
    assert (late["date"] == pd.Timestamp("2026-02-03")).all() and (late["tp"] > P.LAST).all()
    base = P.m17_or_nan(P.frame_b(full, z), P.YEARS_B)
    both = P.m17_or_nan(P.frame_b(full, pd.concat([z, late], ignore_index=True)), P.YEARS_B)
    assert both == pytest.approx(base, rel=1e-12)
    mutant = pd.concat([P.prep(full), P.prep(z), P.prep(late)], ignore_index=True)  # то, что дал бы мутант «строка с целью после 03.02.2026 входит»
    assert P.m17_or_nan(mutant, P.YEARS_B) != pytest.approx(base, rel=1e-3)
    with pytest.raises(P.PeriodError):
        P.rows26(y26_frame(k=30))  # прогноз 04.02.2026


def test_year_by_forecast_date_not_target_date():
    """Прогноз 30.12.2025 с целью 02.01.2026 — строка 2025 года (по дате прогноза): потеря q(10) входит в 2025, 2026 остаётся q(3). Мутант (год по цели) переносит её в 2026."""
    full = pd.concat([full_frame(), tick_rows("2025-12-30", "2026-01-02", 10.0)], ignore_index=True)
    ys = P.year_m17(P.frame_b(full, y26_frame()))
    assert ys[2025] == pytest.approx(q(10.0) / 2, rel=1e-12) and ys[2026] == pytest.approx(q(3.0), rel=1e-12)
    by_tp = P.prep(full).assign(date=lambda d: d["tp"])  # мутант: год по дате цели
    assert P.year_m17(P.frame_b(by_tp, y26_frame()))[2026] != pytest.approx(q(3.0), rel=1e-3)


def test_replacement_share_counts_all_rows_including_rv_le_zero():
    """Доля замен = замены / все строки ряда (включая rv ≤ 0). Год 2020: 17 строк r = 1 и 17 строк rv = 0 с repl = True: доля 50 %, строк ряда 34; мутант «только rv > 0» дал бы 17 строк и долю 100 %."""
    extra = tick_rows("2020-06-01", "2020-06-02", 1.0, rv_zero=True, repl=True)
    full = pd.concat([full_frame(), extra], ignore_index=True)
    t = P.years_table({h: full for h in H}, {h: y26_frame() for h in H})
    r = t[(t["h"] == 1) & (t["строка"] == "2020")].iloc[0]
    assert (r["строк"], r["замен"], r["доля_замен_%"]) == (34, 17, 50.0)
    pos = full[full["rv"] > 0]
    assert 100.0 * pos[pos["date"].dt.year == 2020]["repl"].mean() != r["доля_замен_%"]  # мутант отличается
    f = P.filter_table({h: full for h in H}, {h: y26_frame() for h in H})
    a = f[(f["h"] == 1) & (f["период"] == P.PER_A)].iloc[0]
    assert (a["прогнозов"], a["замен"], a["строк_rv_не_больше_0"]) == (17 * 9 + 34 - 17, 17, 17)


def test_planks_of_block8_boundary_included_and_stricter_wins():
    """Планки блока 8: 0 — D ≤ 2 %, 1 — ≤ 1,5 %, 2 — ≤ 1 %; граница включается (допуск 1e-9); выше 2 % — планки нет."""
    assert P.plank(1.999964) == 0 and P.plank(2.0) == 0 and P.plank(1.5) == 1 and P.plank(1.0) == 2 and P.plank(0.3) == 2
    assert P.plank(2.0 + 1e-6) is None and P.plank(2.172224) is None  # период до 03.02.2026 базовой: планки 0 нет
    assert [p for p, _ in P.PLANKI] == [0, 1, 2]
