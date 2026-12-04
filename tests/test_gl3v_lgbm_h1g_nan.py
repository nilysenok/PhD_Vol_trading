"""В10-H1G: что получают lx, lx5 в днях с < 42 барами, в сессиях выходного дня 2025 и после остановки торгов (замечания З2, З3 проверки H1A). Синтетика, ручной ответ.

Бары дня — «монотонный рост» (`rng.mono_bars`): x_D = K, lx = ln K. Панель — все даты сессий, включая выходные, короткий день и дату после «остановки».
Путь — боевой (`table.build` → `bars.bars_table` → `rng.lx_feats`), файл баров — parquet на tmp_path. Мутанты: фильтр выходных снят; порог 42 баров снят; lx5 без требования «все пять».
Поведение признаков не менялось: тест фиксирует действующий код.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_gl3v_lgbm_h1f_syn import mutant
from test_gl3v_lgbm_h1g_bars import write

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import rng
from models_v2.gl3v.lgbm_h1f import spec as s1f
from models_v2.gl3v.lgbm_h1g import table

# (дата сессии, число баров основной сессии): будни, суббота и воскресенье 2025, короткий день (30 баров), пауза в календаре (остановка), снова будни
DAYS = [("2025-03-03", 50), ("2025-03-04", 51), ("2025-03-05", 52), ("2025-03-06", 53), ("2025-03-07", 47), ("2025-03-08", 53), ("2025-03-09", 53),
        ("2025-03-10", 30), ("2025-03-11", 49), ("2025-03-12", 48), ("2025-03-13", 46), ("2025-03-14", 45), ("2025-04-07", 44), ("2025-04-08", 43)]
K = {pd.Timestamp(d): n for d, n in DAYS}
RETAINED = [d for d in K if K[d] >= 42 and d.dayofweek < 5]  # сессии, попавшие в таблицу сессий


def bars_for(days=DAYS) -> pd.DataFrame:
    parts = []
    for d, n in days:
        b = rng.mono_bars(days=1, n_main=n).iloc[:n].copy()  # только основная сессия (n баров 10:00…)
        b["begin"] = pd.Timestamp(d) + (b["begin"] - b["begin"].dt.normalize())
        parts.append(b)
    return pd.concat(parts, ignore_index=True)


def panel() -> pd.DataFrame:
    d = pd.DatetimeIndex([pd.Timestamp(x) for x, _ in DAYS])
    return pd.DataFrame({"date": d, "ticker": "AFLT", "volume": np.linspace(1e6, 2e6, len(d)), "rv": 1e-4})


def build(tmp_path, monkeypatch, lx_feats=None) -> pd.DataFrame:
    write(tmp_path, "AFLT", bars_for())
    monkeypatch.setattr(data, "TICKERS", ("AFLT",))
    if lx_feats is not None:
        monkeypatch.setattr(rng, "lx_feats", lx_feats)
    return table.build(s1f.CANDS["H1-5.OBA"], panel(), tmp_path, "full").set_index("date")


def expected() -> pd.DataFrame:
    """Ручной ответ: lx = ln K у сессий таблицы; lx5 — среднее ln K по 5 ПОСЛЕДНИМ строкам таблицы сессий (пропущенные дни окно не прерывают)."""
    lnk = pd.Series({d: np.log(K[d]) for d in RETAINED})
    lx5 = lnk.rolling(5).mean()
    return pd.DataFrame({"lx": lnk, "lx5": lx5}).reindex(pd.DatetimeIndex(list(K)))


def test_known_answer_short_day_weekend_and_gap(tmp_path, monkeypatch):
    F, e = build(tmp_path, monkeypatch), expected()
    assert np.allclose(F["lx"], e["lx"], atol=1e-9, rtol=0, equal_nan=True) and np.allclose(F["lx5"], e["lx5"], atol=1e-9, rtol=0, equal_nan=True)
    nan_lx = set(F.index[F["lx"].isna()])
    assert nan_lx == {pd.Timestamp(x) for x in ("2025-03-08", "2025-03-09", "2025-03-10")}, "NaN lx: суббота, воскресенье, день с 30 барами"
    assert F.loc["2025-03-07", "lx5"] == pytest.approx(np.mean(np.log([50, 51, 52, 53, 47])))      # первая сессия с пятью предыдущими
    assert F.loc[:"2025-03-06", "lx5"].isna().all()                                                  # первые 4 сессии бумаги
    assert F.loc[["2025-03-08", "2025-03-09", "2025-03-10"], "lx5"].isna().all()                     # в дни без строки сессии lx5 тоже NaN


def test_day_after_short_day_has_lx5_through_the_gap(tmp_path, monkeypatch):
    """З2: lx5 следующего дня определён и берёт пять последних СЕССИЙ таблицы (04, 05, 06, 07, 11 марта) — через выходные и короткий день."""
    F = build(tmp_path, monkeypatch)
    want = np.mean(np.log([51, 52, 53, 47, 49]))
    assert F.loc["2025-03-11", "lx5"] == pytest.approx(want, abs=1e-9)
    assert F.loc["2025-04-07", "lx5"] == pytest.approx(np.mean(np.log([49, 48, 46, 45, 44])), abs=1e-9), \
        "после паузы календаря окно из пяти последних сессий таблицы (11–14 марта, 7 апреля): пауза окно не прерывает"


def test_dates_not_in_panel_stay_in_window_but_not_in_table(tmp_path, monkeypatch):
    """Дата сессии без строки панели из таблицы признаков уходит (левое слияние), но входит в окно lx5 соседних дней."""
    write(tmp_path, "AFLT", bars_for())
    monkeypatch.setattr(data, "TICKERS", ("AFLT",))
    p = panel()
    p = p[p["date"] != "2025-03-05"].reset_index(drop=True)
    F = table.build(s1f.CANDS["H1-5.OBA"], p, tmp_path, "full").set_index("date")
    assert pd.Timestamp("2025-03-05") not in F.index
    assert F.loc["2025-03-07", "lx5"] == pytest.approx(np.mean(np.log([50, 51, 52, 53, 47])))  # день 05.03 в окне, хотя строки панели нет


def test_mutant_weekend_filter_removed_is_caught(tmp_path, monkeypatch):
    bad = mutant("models_v2.gl3v.lgbm_h1a.rng", ("& (pd.DatetimeIndex(ud).dayofweek < 5)", ""))
    F = build(tmp_path, monkeypatch, bad.lx_feats)
    assert F["lx"].notna()["2025-03-08"], "мутант даёт lx выходному дню — известный ответ (NaN) его отличает"
    assert not np.allclose(F["lx5"], expected()["lx5"], equal_nan=True)


def test_mutant_min_bars_removed_is_caught(tmp_path, monkeypatch):
    bad = mutant("models_v2.gl3v.lgbm_h1a.rng", ("keep = (K >= MIN_BARS) &", "keep = (K >= 1) &"))
    F = build(tmp_path, monkeypatch, bad.lx_feats)
    assert F["lx"].notna()["2025-03-10"] and not np.allclose(F["lx"], expected()["lx"], equal_nan=True)


def test_mutant_lx5_min_periods_relaxed_is_caught(tmp_path, monkeypatch):
    bad = mutant("models_v2.gl3v.lgbm_h1a.rng", ('out["lx"].rolling(ROLL5, min_periods=ROLL5)', 'out["lx"].rolling(ROLL5, min_periods=1)'))
    F = build(tmp_path, monkeypatch, bad.lx_feats)
    assert F["lx5"].notna()["2025-03-03"] and not np.allclose(F["lx5"], expected()["lx5"], equal_nan=True)


def test_zero_rv_day_gives_nan_lx_and_blocks_next_five_lx5():
    """День с нулевым RV (все бары без движения): x_D не определён → lx NaN, строка остаётся; lx5 NaN в окнах, содержащих эту строку."""
    days = [(d.strftime("%Y-%m-%d"), 50) for d in pd.bdate_range("2025-03-03", periods=9)]
    b = bars_for(days)
    flat = b["begin"].dt.normalize() == pd.Timestamp(days[2][0])
    b.loc[flat, ["open", "high", "low", "close"]] = 100.0
    out = rng.lx_feats(b, 0).set_index("date")
    assert out["lx"].isna().sum() == 1 and out["lx"].isna().idxmax() == pd.Timestamp(days[2][0])
    assert out["lx5"].notna().tolist() == [False] * 7 + [True, True]  # окна, содержащие день 3 (строки 3–7), и первые 4 сессии — NaN
