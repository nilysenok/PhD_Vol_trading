"""Тестировщик C7, лист T: границы чтения и определение цели. Мутанты карточек: h1 № 21; h5 № 11, 27; h22 № 19 (бары и t⁺ за 2025-12-31 / 2021-12-31, данные ≥ 2026-03-02 не читаются).
Всё на синтетике: подмены `pd.read_parquet` / `load_main` живут только внутри `MonkeyPatch.context()`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_gl3v_t4c7_t_mut as MU
from models_v2 import daily as DL
from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_m10 as M
from models_v2.gl3v.t4c7 import cp_load as L, feat_h1 as FE, feat_h5 as F5, inputs as I

ts = pd.Timestamp
TK0 = data.TICKERS[0]


def keys_check():
    days = pd.bdate_range("2021-10-01", periods=70)
    rv = np.arange(1.0, 71.0) ** 2
    panel = pd.DataFrame({"date": days, "ticker": TK0, "rv": rv, "bv": rv, "jump": 0.0})
    seen = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pd, "read_parquet", lambda path, columns=None, filters=None: seen.append(filters) or panel)
        K = I.keys(I.DEV_END, (1, 5))
    assert seen == [[("date", "<=", I.DEV_END)]], "панель шкалы О читается без границы dev"
    i = 10
    assert K["y5"].iloc[i] == rv[i + 5] and K["tp5"].iloc[i] == days[i + 5]               # цель h5 — RV дня t⁺ = d + 5, не средняя за 5 сессий
    assert K["y1"].iloc[i] == rv[i + 1] and K["date"].max() <= I.DEV_END


def test_t29_target_is_rv_of_tplus_and_scale_o_panel_bounded_h5_n11_h1_n21():
    """Мутанты: цель h5 = средняя RV за 5 следующих сессий; панель читается без границы 2021-12-31 (читает и 2022+)."""
    avg = ('d[f"y{h}"], d[f"tp{h}"] = by["rv"].shift(-h), by["date"].shift(-h)',
           'd[f"y{h}"], d[f"tp{h}"] = by["rv"].transform(lambda s: s.rolling(h).mean().shift(-h)), by["date"].shift(-h)')
    MU.caught(keys_check, (I, "keys", avg))
    MU.caught(keys_check, (I, "keys", ('lim = DEV_END if end <= DEV_END else data.CUT["full"]', 'lim = data.CUT["full"]')))


def store_filter_check():
    seen = []
    df = pd.DataFrame({"ticker": [TK0], "date": [ts("2021-12-30")], "xD": [1.0], "z2": [1.0], "z3": [1.0], "xWs": [1.0]})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pd, "read_parquet", lambda path, columns=None, filters=None: seen.append(filters) or df)
        FE.load_store(I.DEV_END)
    assert seen == [[("date", "<=", I.DEV_END)]]


def test_t30_store_read_with_date_bound_h1_n21():
    """Мутант: склад M10 читается без фильтра даты (бары после границы окна попадают в блоки)."""
    MU.caught(store_filter_check, (FE, "load_store", ('filters=[("date", "<=", end)]', "filters=None")))


def write_series(root, rows):
    p = root / I.R / "KAL/x.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["date", "ticker", "rv", "tp", "f_s0"]).assign(c_s0=1.0).to_parquet(p, index=False)


def tplus_check(root):
    ser = I.Ser("sx", "kal", "HAR-J", "KL1", {"dev": [["KAL/x.parquet"]], "full": [["KAL/x.parquet"]]})
    write_series(root, [(ts("2021-12-29"), "A", 1.0, ts("2021-12-30"), 1.0), (ts("2021-12-30"), "A", 1.0, ts("2022-01-04"), 1.0)])
    try:
        d = I.read_series(ser, 1, "dev", None)
    except I.SpecMismatch as e:                                                             # свой сторож кода сработал на утечке — но фильтр обязан сработать раньше
        raise AssertionError("t⁺ > 2021-12-31 дошло до сторожа: фильтр t⁺ не отсёк строку") from e
    assert list(d["date"]) == [ts("2021-12-29")] and d["tp"].max() <= I.DEV_END
    write_series(root, [(ts("2025-12-29"), "A", 1.0, ts("2026-02-26"), 1.0), (ts("2025-12-30"), "A", 1.0, ts("2026-03-03"), 1.0)])
    f = I.read_series(ser, 22, "full", None)
    assert list(f["date"]) == [ts("2025-12-29")] and f["tp"].max() < ts("2026-03-02")      # данные ≥ 2026-03-02 не читаются и в full


def test_t31_series_rows_with_tplus_beyond_window_are_dropped_h1_n21_h5_n27_h22_n19(tmp_path, monkeypatch):
    """Мутанты: на dev строки с t⁺ > 2021-12-31 остаются; в full граница t⁺ сдвинута за 2026-03-02."""
    monkeypatch.setattr(I, "ROOT", tmp_path)
    ck = lambda: tplus_check(tmp_path)  # noqa: E731
    MU.caught(ck, (I, "read_series", ('(DEV_END if scope == "dev" else pd.Timestamp("2026-02-27"))', 'pd.Timestamp("2026-02-27")')))
    MU.caught(ck, (I, "read_series", ('pd.Timestamp("2026-02-27")', 'pd.Timestamp("2026-03-31")')))


def full_files_check(root):
    a = pd.DataFrame({"date": [ts("2025-12-30"), ts("2026-01-05")], "ticker": TK0, "slot": np.int16(0), "r": 0.1})
    b = pd.DataFrame({"date": [ts("2025-12-30"), ts("2026-01-05")], "ticker": TK0, "nb": 50, "rvo": 1.0})
    a.to_parquet(L.OUT, index=False)
    b.to_parquet(L.OUT_DAYS, index=False)
    MU.must_raise(data.ScopeError, L.read_files)                                           # файл разложения с датами > 2025-12-31 — отказ


def test_t32_cp_full_file_beyond_2025_is_refused_h5_n27(tmp_path, monkeypatch):
    """Мутант: проверка границы файла `C7_cp*.parquet` снята."""
    monkeypatch.setattr(L, "OUT", tmp_path / "C7_cp.parquet")
    monkeypatch.setattr(L, "OUT_DAYS", tmp_path / "C7_cp_days.parquet")
    MU.caught(lambda: full_files_check(tmp_path), (L, "read_files", ('if a["date"].max() > END["full"]:', "if False:")))


def parts_check(root):
    pd.DataFrame({"ticker": [TK0], "date": [ts("2022-01-04")], "c": [1.0], "p": [1.0], "ok": [True]}).to_parquet(L.OUT.with_name("C7_cp_parts_dev.parquet"), index=False)
    MU.must_raise(data.ScopeError, lambda: F5.load_parts("dev"))                           # таблица разложения dev с датой 2022 — отказ


def test_t33_parts_table_beyond_dev_is_refused_h5_n27(tmp_path, monkeypatch):
    """Мутант: `load_parts` не проверяет границу окна."""
    monkeypatch.setattr(L, "OUT", tmp_path / "C7_cp.parquet")
    MU.caught(lambda: parts_check(tmp_path), (F5, "load_parts", ('if cp["date"].max() > L.END[scope]:', "if False:")))


def bars(days):
    b = [pd.Timestamp(d) + pd.Timedelta(hours=10, minutes=10 * k) for d in days for k in range(53)]
    return pd.DataFrame({"begin": b, "close": np.arange(len(b), dtype=float) + 100.0, "open": 1.0, "high": 1.0, "low": 1.0, "volume": 1.0})


def bars_check():
    main = bars(["2021-12-30", "2022-01-04"])                                              # второй день — за границей dev
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(M, "load_main", lambda t: (main, main))
        mp.setattr(DL, "intraday_returns", lambda m: pd.DataFrame({"r": np.full(len(m), 0.001)}))
        mp.setattr(M, "rv_diss", lambda allb: pd.Series(1.0, index=pd.DatetimeIndex(sorted(set(allb["begin"].dt.normalize())))))
        cl = F5.closes(I.DEV_END)
        dates, R, nb, rvo = L.ticker_days(TK0, I.DEV_END)
    assert cl["date"].max() <= I.DEV_END and len(cl) == len(data.TICKERS)                  # закрытия LEV — только основная сессия ≤ границы
    assert list(dates) == [ts("2021-12-30")] and R.shape == (1, 53) and list(nb) == [53] and len(rvo) == 1


def test_t34_bars_after_window_end_are_not_read_h1_n21_h5_n27_h22_n19():
    """Мутанты: бары после границы окна читаются в закрытиях LEV (`closes`) и в доходностях баров (`ticker_days`)."""
    MU.caught(bars_check, (F5, "closes", ('main = main[main["begin"] <= end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]', "pass")))
    MU.caught(bars_check, (L, "ticker_days", ('main, allb = main[main["begin"] <= end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)], allb[allb["begin"].dt.normalize() <= end]', "pass")))
