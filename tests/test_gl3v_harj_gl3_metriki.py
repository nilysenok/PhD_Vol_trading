"""HARJ-GLAVA3: метрики на синтетике с ИЗВЕСТНЫМ ответом. QLIKE = r − ln r − 1 (r = rv/f); два усреднения; RMSE и MAE на уровнях RV × 10⁴.
Мутанты: год по дате цели вместо даты прогноза; строка 2026 входит в среднее; RMSE без корня; тест 2019 — срез общего ряда."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.harj_gl3 import g3_konst as K, g3_metriki as M

F0 = 1e-3


def q(r: float) -> float:
    return r - np.log(r) - 1.0


def syn(rows: dict, tp_shift_days: int = 1) -> pd.DataFrame:
    """17 бумаг; rows = {(год, номер строки в году): r}; у каждой бумаги одни и те же строки; rv = r·F0, f = F0 → потеря строки = q(r)."""
    out = []
    for t in data.TICKERS:
        for (y, k), r in rows.items():
            d = pd.Timestamp(y, 1, 5) + pd.Timedelta(days=k)
            out.append({"date": d, "ticker": t, "rv": r * F0, "f": F0, "tp": d + pd.Timedelta(days=tp_shift_days), "anchor": "x"})
    return pd.DataFrame(out)


def two_averages_frame() -> pd.DataFrame:
    """2017: 10 строк с r = 2; 2018–2025: по одной строке с r = 1 (потеря 0). Известно: М17 full = 10·q(2)/18; среднее девяти годовых = q(2)/9."""
    rows = {(2017, k): 2.0 for k in range(10)} | {(y, 0): 1.0 for y in range(2018, 2026)}
    return syn(rows)


def test_qlike_and_two_averages_known_answer():
    fr = two_averages_frame()
    t = M.year_table(fr, 1)
    assert t.attrs["M17_window"] == pytest.approx(10 * q(2.0) / 18, rel=1e-12)  # по бумагам: пул строк бумаги за все годы
    assert M.nine_mean(t, "qlike_m17") == pytest.approx(q(2.0) / 9, rel=1e-12)  # среднее девяти годовых
    assert t.attrs["D1"] == pytest.approx(q(2.0) / 9, rel=1e-12)
    assert t.attrs["M17_window"] != pytest.approx(M.nine_mean(t, "qlike_m17"), rel=1e-3)  # два усреднения различимы
    assert list(t["n_строк"]) == [170] + [17] * 8


def test_year_by_forecast_date_not_target_date():
    """Строка с датой прогноза 28.12.2018 и целью 03.01.2019 — в 2018. Мутант «год по дате цели» относит её к 2019 и меняет и число строк, и М17 года."""
    rows = {(y, 0): 1.0 for y in K.YEARS} | {(2018, 1): 1.0, (2018, 2): 1.0}
    fr = syn(rows)
    moved = fr["date"] == pd.Timestamp(2018, 1, 5) + pd.Timedelta(days=2)
    fr.loc[moved, "rv"] = 4.0 * F0
    fr.loc[moved, "date"] = pd.Timestamp(2018, 12, 28)
    fr.loc[moved, "tp"] = pd.Timestamp(2019, 1, 3)
    t = M.year_table(fr, 1).set_index("год")
    mutant = M.year_table(fr.assign(date=fr["tp"]), 1).set_index("год")
    assert t.loc[2018, "n_строк"] == 3 * 17 and t.loc[2019, "n_строк"] == 17
    assert t.loc[2018, "qlike_m17"] == pytest.approx(q(4.0) / 3, rel=1e-12)
    assert mutant.loc[2019, "n_строк"] == 2 * 17 and mutant.loc[2018, "n_строк"] == 2 * 17
    assert mutant.loc[2019, "qlike_m17"] != pytest.approx(t.loc[2019, "qlike_m17"], rel=1e-3)


def test_2026_row_not_in_nine_mean():
    t = M.year_table(two_averages_frame(), 1)
    base = M.nine_mean(t, "qlike_m17")
    with_2026 = pd.concat([t, pd.DataFrame([{"год": 2026, "qlike_m17": 100.0, "qlike_pul": 100.0}])], ignore_index=True)
    assert M.nine_mean(with_2026, "qlike_m17") == pytest.approx(base, rel=1e-15)
    assert float(with_2026["qlike_m17"].mean()) != pytest.approx(base, rel=1e-3)  # мутант: среднее десяти строк
    with pytest.raises(ValueError):
        M.nine_mean(t[t["год"] != 2020], "qlike_m17")  # дыра в годах — отказ, а не среднее восьми


def test_row_2026_filters_and_counts():
    rows = {(2026, 0): 2.0, (2026, 1): 2.0, (2025, 0): 3.0}
    fr = syn(rows, tp_shift_days=1)
    r = M.row_2026(fr)
    assert r["n_строк"] == 2 * 17 and r["n_бумаг"] == 17 and r["qlike_m17"] == pytest.approx(q(2.0), rel=1e-12) and r["qlike_pul"] == pytest.approx(q(2.0), rel=1e-12)
    assert M.row_2026(syn({(2025, 0): 3.0}))["n_строк"] == 0 and np.isnan(M.row_2026(syn({(2025, 0): 3.0}))["qlike_m17"])
    short = fr[fr["ticker"] != "SBER"]
    assert np.isnan(M.row_2026(short)["qlike_m17"]) and M.row_2026(short)["n_бумаг"] == 16  # не 17 бумаг — М17 не определён, пул есть
    assert not np.isnan(M.row_2026(short)["qlike_pul"])


def test_rmse_mae_known_answer_and_mutants():
    """rv = (3e-3, 1e-3), f = 1e-3: ошибки (2e-3, 0); RMSE = 1e4·√(2e-6) = 10√2, MAE = 1e4·1e-3 = 10. Мутант «RMSE без корня» — 0,02."""
    rows = {(2020, 0): 3.0, (2020, 1): 1.0}
    x = M.level_metrics(syn(rows))
    assert x["rmse_e4"] == pytest.approx(10 * np.sqrt(2), rel=1e-12) and x["mae_e4"] == pytest.approx(10.0, rel=1e-12)
    assert x["rmse_e4_bumaga"] == pytest.approx(10 * np.sqrt(2), rel=1e-12) and x["mae_e4_bumaga"] == pytest.approx(10.0, rel=1e-12)
    no_root = 1e4 * np.mean(np.array([2e-3, 0.0]) ** 2)
    assert x["rmse_e4"] != pytest.approx(no_root, rel=1e-3) and x["rmse_e4"] != pytest.approx(x["mae_e4"], rel=1e-3)
    assert x["n"] == 2 * 17 and x["qlike_m17"] == pytest.approx((q(3.0) + q(1.0)) / 2, rel=1e-12)


def test_level_metrics_drop_nonpositive_rv_and_other_years():
    rows = {(2020, 0): 3.0, (2020, 1): 1.0, (2026, 0): 50.0}
    fr = syn(rows)
    fr.loc[(fr["ticker"] == "AFLT") & (fr["date"].dt.year == 2020) & (fr["rv"] > 2e-3), "rv"] = 0.0  # rv ≤ 0 исключается
    x = M.level_metrics(fr)
    assert x["n"] == 2 * 17 - 1  # 2026 не входит, строка rv ≤ 0 отброшена


def test_test2019_only_separate_run():
    """Срез общего ряда (якоря 2019-01-01, без метки отдельного прогона) отвергается; отдельный прогон принимается и даёт 2018 и 2019 раздельно."""
    sep = syn({(2018, 0): 2.0, (2018, 1): 2.0, (2019, 0): 4.0}).assign(anchor="test2019")
    r = M.test2019(sep, 1)
    assert r["qlike_2019"] == pytest.approx(q(4.0), rel=1e-12) and r["qlike_2018"] == pytest.approx(q(2.0), rel=1e-12) and (r["n_2019"], r["n_2018"]) == (17, 34)
    for bad in (sep.assign(anchor="2019-01-01"), sep.drop(columns="anchor"), pd.concat([sep, sep.assign(anchor="2019-01-01")])):
        with pytest.raises(ValueError):
            M.test2019(bad, 1)


def test_nonpositive_forecast_refused():
    fr = syn({(2020, 0): 2.0})
    fr.loc[0, "f"] = 0.0
    with pytest.raises(ValueError):
        M.clean(fr)
    assert K.LIMIT == pd.Timestamp("2026-02-03")
