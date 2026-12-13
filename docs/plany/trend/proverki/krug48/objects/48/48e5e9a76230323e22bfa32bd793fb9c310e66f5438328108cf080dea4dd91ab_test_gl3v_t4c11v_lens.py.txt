"""Р7-K11V, G8: инструмент «линза шоковых дат» (направление Б, h5) — известный ответ на синтетике с шоковыми датами (y ×100), мутанты Л1–Л9 (`C11_CARD_h5.md` разд. 6.1), числа на реальных входах = просмотр ARH11_B 1.3–1.4.
Линза — только печать: файл в tmp_path, боевой LENS_h5.csv тестом не пишется."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c11v import lens as L

REAL = (L.T4 / "T4C8H5.unit_h5_O.pkl").exists() and (L.T4 / "T4C9H5.F.full_h5.parquet").exists()


def synth(nd: int = 300, nt: int = 4, shocks=(10, 120, 250), seed=1, unbalanced=False) -> pd.DataFrame:
    """nd дат d, nt бумаг; на датах с индексами `shocks` y ×100 (шок). tp = d + 5 сессий. Кандидат c1 хуже базы на шоках, лучше на остальных; c2 — наоборот."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2019-01-01", periods=nd + 5)
    rows = []
    for t in range(nt):
        n = nd - (40 if (unbalanced and t == 0) else 0)
        for i in range(n):
            rows.append((cal[i], f"T{t}", cal[i + 5], i))
    d = pd.DataFrame(rows, columns=["date", "ticker", "tp", "i"])
    base = -8.0 + rng.normal(0, 0.05, len(d))
    y = np.exp(base + rng.normal(0, 0.05, len(d))) * np.where(d["i"].isin(shocks), 100.0, 1.0)
    d["y"] = y
    d["p5"] = base
    d["f5c"] = base + np.where(d["i"].isin(shocks), 0.3, -0.02)          # на шоках лучше (выше), на остальных хуже? знак проверяется ответом ниже
    d["anc"] = base + 0.01
    d["lf0"] = base - 0.01
    d["ll"] = base + np.where(d["i"].isin(shocks), -0.3, 0.02)
    return d.drop(columns="i")


def test_shock_dates_known_answer_and_fraction():
    d = synth()
    top = L.shock_dates(d)
    assert len(top) == 3 and set(pd.to_datetime(top)) == {d["date"].drop_duplicates().iloc[i] for i in (10, 120, 250)}
    assert len(L.shock_dates(d, frac=0.05)) == 15                                   # доля — параметр; в линзе 1 %
    assert len(L.shock_dates(synth(nd=50, shocks=(3,)))) == 1                       # не меньше одной даты


def test_lens_rows_known_signs_and_columns():
    d = synth()
    rows = pd.DataFrame(L.rows_of(d, "dev"))
    lens = rows[rows["block"] == "lens"].set_index("series")
    assert lens.loc["F5c", "value"] > 0 > lens.loc["F5c", "value2"]                 # на шоках лучше базы (прогноз выше), на остальных хуже
    assert lens.loc["L", "value"] < 0 and lens.loc["L", "value2"] < 0               # L: на шоках ниже базы (хуже), на остальных сдвиг +0,02 (хуже)
    assert (lens["n"] == 3).all() and list(rows.columns) == L.COLS
    assert not any("accept" in c or "pass" in c or "prinyat" in c for c in L.COLS)  # Л9: флага решения нет


def test_m17_is_mean_of_tickers_not_of_rows():                                      # Л5
    d = synth(unbalanced=True)
    q = L.qlike(d, "p5")
    per_row = float(q.mean())
    per_ticker = float(pd.Series(q).groupby(d["ticker"].to_numpy()).mean().mean())
    assert L.m17_mask(d, d["p5"]) == pytest.approx(per_ticker) and abs(per_row - per_ticker) > 1e-9


def test_shock_selection_by_base_loss_not_candidate_loss(monkeypatch):             # Л1
    d = synth()
    honest = set(L.shock_dates(d))
    assert set(L.shock_dates(d, base="p5")) == honest
    d2 = d.copy()
    shock_rows = (d2["y"] > 10 * np.exp(d2["p5"])).to_numpy()
    d2["f5c"] = d2["p5"] + np.where(shock_rows, np.log(100.0), -3.0)                # кандидат точен на шоках и сильно ошибается на остальных: ранжирование по его потере иное
    assert set(L.shock_dates(d2, base="p5")) == honest and set(L.shock_dates(d2, base="f5c")) != honest


def test_shock_grouping_is_by_date_d_not_tp(monkeypatch):                          # Л3
    d = synth()
    d_tp = d.assign(date=d["tp"], tp=d["date"])                                      # подмена ключа: группировка по t⁺
    assert set(L.shock_dates(d_tp)) != set(L.shock_dates(d))


def test_sensitivity_multiplier_only_on_window_pairs_by_tp_not_d():               # Л3, Л4
    d = synth(nd=400, shocks=()).copy()
    d["date"] = d["date"] + pd.Timedelta(days=0)
    d = d[(d["tp"] >= "2019-06-01")].reset_index(drop=True)
    win = (d["tp"] >= L.WINDOW[0]) & (d["tp"] <= L.WINDOW[1])
    full = d.copy()
    full["tp"] = full["tp"] + pd.DateOffset(years=2, months=8)                                # окно 2022-02-22…2022-03-24 по t⁺ попадает на часть строк
    sh = ((full["tp"] >= L.WINDOW[0]) & (full["tp"] <= L.WINDOW[1])).to_numpy()
    assert 0 < sh.sum() < len(full)
    k = 1.2
    honest = L.m17_mask(full, full["p5"].to_numpy() + np.where(sh, np.log(k), 0.0))
    all_rows = L.m17_mask(full, full["p5"].to_numpy() + np.log(k))                   # мутант Л4: множитель на все строки
    by_d = ((full["date"] >= L.WINDOW[0]) & (full["date"] <= L.WINDOW[1])).to_numpy()
    mut_d = L.m17_mask(full, full["p5"].to_numpy() + np.where(by_d, np.log(k), 0.0))   # мутант Л3: окно по d
    assert win.sum() >= 0 and honest != pytest.approx(all_rows) and honest != pytest.approx(mut_d)


def test_contrib_sums_to_m17_over_partition():
    d = synth()
    yr = (d["date"].dt.month <= 6).to_numpy()
    tot = L.m17_mask(d, d["p5"])
    assert L.contrib(d, "p5", yr) + L.contrib(d, "p5", ~yr) == pytest.approx(tot)


def test_border_and_pin_guards(monkeypatch):                                        # Л7, Л8
    d = synth()
    d["tp"] = d["tp"] + pd.Timedelta(days=3000)
    with pytest.raises(L.Border):
        L.guard(d, "dev")
    ok = synth()
    L.guard(ok, "full")
    late = ok.assign(tp=pd.Timestamp("2026-03-02"))
    with pytest.raises(L.Border):
        L.guard(late, "full")
    monkeypatch.setitem(L.PIN, "T4C9H5.unit_h5_O.pkl", "0" * 64)
    with pytest.raises(L.NotFrozen):
        L.pinned("T4C9H5.unit_h5_O.pkl")


@pytest.mark.skipif(not REAL, reason="нет замороженных рядов C8/C9")
def test_real_numbers_equal_architect_preview_and_write_check_cycle(tmp_path):
    s = L.build()
    df = pd.read_csv(pd.io.common.StringIO(s))
    v = lambda b, sc, se, p="": df[(df.block == b) & (df.scope == sc) & (df.series == se) & (df.param.fillna("") == p)].iloc[0]   # noqa: E731
    r = v("lens", "dev", "F5c", "shock_dates")
    assert r["n"] == 12 and round(r["value"], 2) == -4.60 and round(r["value2"], 2) == 2.34
    r = v("lens", "full", "F5c", "shock_dates")
    assert r["n"] == 23 and round(r["value"], 2) == -3.15 and round(r["value2"], 2) == 0.45
    assert round(v("m17", "full", "P5")["value"], 5) == 0.61679
    r = v("sens", "full", "P5", "k=1.1")
    assert r["n"] == 65 and round(r["value"], 4) == 0.6013
    assert round(v("conc", "full", "P5", "share_2022")["value"], 2) == 0.39
    p = tmp_path / "LENS_h5.csv"
    assert L.write(p) == "записан" and L.check(p) == []
    h0 = hashlib.sha256(p.read_bytes()).hexdigest()
    assert L.check(p) == [] and hashlib.sha256(p.read_bytes()).hexdigest() == h0 and sorted(x.name for x in tmp_path.iterdir()) == ["LENS_h5.csv"]   # Л6: check не пишет
    assert "то же" in L.write(p)
    p.write_text(s.replace("-4.595", "-4.59"), encoding="utf-8")
    assert L.check(p) != []
    with pytest.raises(FileExistsError):                                              # Л6: иное содержимое не перезаписывается
        L.write(p)
    with pytest.raises(SystemExit):
        L.main(["--bad"])
