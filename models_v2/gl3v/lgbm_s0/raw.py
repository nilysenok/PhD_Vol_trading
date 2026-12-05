"""Лист В15-S0: сырьё внешних рядов (только чтение, предикат даты <= 2021-12-31 ПРИ чтении) и сборка таблиц признаков по режимам доступности.

Режимы: `fresh` — как собрана матрица диссертации (точное соединение метки с днём MOEX + протяжка); `rule` — только то, что известно на 18:50 дня строки (`pravila.RULE`);
`rule1` — `rule` и ещё сдвиг на одну строку календаря (консервативнее правила). Признаки по таблицам считает построитель проекта (`external_features.ExternalFeatureBuilder`, pandas-путь, без правки).
Усечение по d (`cut_raw`): из сырья убираются наблюдения, недоступные на d (`pravila`), календарь обрезается по d; значение признака строки d считается только из оставшегося.
"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from models_v2.gl3v.lgbm_s0 import pravila as rules

CUT = pd.Timestamp("2021-12-31")
CUT_TXT = "2021-12-31 23:59:59"
F02 = "moex_discovery/data/dataset_final/02_external/"
YF = {"brent": "BZ_F", "vix": "VIX", "sp500": "GSPC", "gold": "GC_F", "dxy": "DX_Y_NYB", "eem": "EEM", "wti": "CL_F", "tbill_3m": "IRX", "treasury_10y": "TNX", "treasury_5y": "FVX"}
MF = {"cpi_ru": "cpi_russia", "cpi_us": "cpi_usa", "unemp_us": "unemployment_usa", "m2_ru": "m2_russia", "pmi_ru": "pmi_russia", "key_rate_cbr": "key_rate_cbr", "fed_rate": "fed_rate", "si_fut": "si_fut_daily"}
CLOSE_END = "18:50"  # последний допустимый begin бара (срез проекта)


def read_dev(path, columns=None, col: str = "date") -> pd.DataFrame:
    """parquet с предикатом `col <= 2021-12-31` на уровне чтения (строки позже в память не попадают); отказ, если всё же попали."""
    flt = (ds.field(col) <= CUT_TXT) if col == "begin" else (ds.field(col) <= CUT.to_pydatetime())
    t = ds.dataset(str(path)).to_table(columns=columns, filter=flt).to_pandas()
    if col == "date":
        t["date"] = pd.to_datetime(t["date"])
        if len(t) and t["date"].max() > CUT:
            raise SystemExit(f"отказ: {path}: прочитана дата {t['date'].max().date()} позже {CUT.date()}")
    return t


def load_builder(repo) -> type:
    """ExternalFeatureBuilder проекта (файл читается как есть); подкласс берёт готовые таблицы."""
    sp = importlib.util.spec_from_file_location("efb_s0", Path(repo) / "moex_volatility/src/data/external_features.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)

    class B(m.ExternalFeatureBuilder):
        def __init__(self, r, y, mc):
            super().__init__(".", use_polars=False)
            self._r, self._y, self._m = r, y, mc

        def load_moex_indices_rv(self):
            return self._r.drop(columns=["low_bars", "source"], errors="ignore")

        def load_yahoo(self):
            return self._y.copy()

        def load_macro(self):
            return self._m.copy()
    return B


class Raw:
    """Сырьё dev: календарь MOEX (даты yahoo.parquet), rv_moex, сырые ряды Yahoo и макро, бары 11 индексов (begin <= 2021-12-31)."""

    def __init__(self, root):
        r = Path(root)
        self.root = r
        self.yahoo_tab = read_dev(r / F02 / "yahoo.parquet")
        self.macro_tab = read_dev(r / F02 / "macro.parquet")
        self.rvm = read_dev(r / F02 / "rv_moex.parquet")
        self.cal = pd.DatetimeIndex(self.yahoo_tab["date"]).sort_values()
        self.yraw = {k: read_dev(r / "moex_discovery/data/external/yahoo/raw" / f"{v}.parquet", ["date", "close"]).dropna().sort_values("date") for k, v in YF.items()}
        self.mraw = {k: self._macro(k, v) for k, v in MF.items()}
        self.bars = {t: self._bars(t) for t in rules.IDX}
        self._cut = None

    def _macro(self, k, f) -> pd.DataFrame:
        d = read_dev(self.root / "moex_discovery/data/external/macro/raw" / f"{f}.parquet", ["date", "close" if k == "si_fut" else "value"])
        return d.rename(columns={"close": "value"}).dropna().sort_values("date").reset_index(drop=True)

    def _bars(self, t) -> pd.DataFrame:
        d = read_dev(self.root / F02 / "candles_10m" / f"{t}.parquet", ["begin", "close"], col="begin")
        d["begin"] = pd.to_datetime(d["begin"])
        d["date"] = d["begin"].dt.normalize()
        return d.sort_values("begin").reset_index(drop=True)

    def rvm_cut(self) -> pd.DataFrame:
        """rv_moex со срезом 18:50 (считается один раз)."""
        if self._cut is None:
            self._cut = rvm_cut(self)
        return self._cut


def rv_by_day(bars: pd.DataFrame, cut: str | None = None) -> pd.DataFrame:
    """Формула проекта (`create_external_final.py`): rv_daily = сумма квадратов ln(c_i/c_{i-1}) внутри дня, close — последний бар, дни с < 10 барами пропускаются; cut — последний допустимый begin."""
    b = bars if cut is None else bars[bars["begin"].dt.strftime("%H:%M") <= cut]
    g = b.groupby("date")["close"]
    out = pd.DataFrame({"rv_daily": g.apply(lambda c: float(np.sum(np.diff(np.log(c.to_numpy())) ** 2))), "close": g.last(), "n_bars": g.size()})
    return out[out["n_bars"] >= 10]


def rvm_cut(raw: Raw, tickers=rules.IDX, cut: str | None = CLOSE_END) -> pd.DataFrame:
    """rv_moex с пересчётом rv_daily/close/n_bars по барам begin <= cut для строк не `filled`, где после среза >= 10 баров."""
    r = raw.rvm.copy()
    for t in tickers:
        c = rv_by_day(raw.bars[t], cut)
        m = (r["ticker"] == t) & (r["source"] != "filled") & r["date"].isin(c.index)
        d = r.loc[m, "date"]
        for col in ("rv_daily", "close", "n_bars"):
            r.loc[m, col] = c.loc[d, col].to_numpy()
        r.loc[m, "rv_annualized"] = np.sqrt(r.loc[m, "rv_daily"] * 252)
    return r


def avail_date(k: str, labels: pd.Series) -> pd.Series:
    """Дата, с которой наблюдение доступно: m30 — конец месяца метки + 30 дней; le — метка; lt — метка + 1 день (доступно со строки d > метки)."""
    rule = rules.RULE[k]
    if rule == "m30":
        return labels + pd.offsets.MonthEnd(0) + pd.Timedelta(days=30)
    return labels + pd.Timedelta(days=1) if rule == "lt" else labels


def cut_raw(raw: Raw, d: pd.Timestamp) -> Raw:
    """Копия сырья без недоступного на d: Yahoo с меткой >= d, макро с датой доступности > d, календарь и rv_moex после d; бары не нужны (используется `rvm_cut` кэш)."""
    c = copy.copy(raw)
    c.cal = raw.cal[raw.cal <= d]
    c.yraw = {k: r[r["date"] < d] for k, r in raw.yraw.items()}
    c.mraw = {k: r[avail_date(k, r["date"]) <= d] for k, r in raw.mraw.items()}
    c.rvm = raw.rvm[raw.rvm["date"] <= d]
    return c


def yahoo_table(raw: Raw, mode: str) -> pd.DataFrame:
    """date + 10 столбцов уровней. fresh: протяжка метки на календарь MOEX (+ bfill начала); rule: последнее значение с меткой < d."""
    cal = pd.DataFrame({"date": raw.cal})
    out = {"date": raw.cal}
    for k, r in raw.yraw.items():
        if mode == "fresh":
            out[k] = r.set_index("date")["close"].reindex(raw.cal.union(r["date"])).ffill().bfill().reindex(raw.cal).to_numpy()
        else:
            out[k] = pd.merge_asof(cal, r.rename(columns={"close": "v"}), on="date", allow_exact_matches=False)["v"].to_numpy()
    return pd.DataFrame(out)


def macro_table(raw: Raw, mode: str) -> pd.DataFrame:
    """date + 8 столбцов уровней. fresh: точное соединение метки с днём MOEX + протяжка (метки вне календаря теряются); rule: значение с наибольшей меткой среди доступных на d."""
    cal = pd.DataFrame({"date": raw.cal})
    out = {"date": raw.cal}
    for k, r in raw.mraw.items():
        if mode == "fresh":
            out[k] = r.drop_duplicates("date", keep="last").set_index("date")["value"].reindex(raw.cal).ffill().to_numpy()
        else:
            a = r.assign(date=avail_date(k, r["date"])).sort_values("date")
            out[k] = pd.merge_asof(cal, a[["date", "value"]].rename(columns={"value": "v"}), on="date")["v"].to_numpy()
    return pd.DataFrame(out)


def rvm_mode(raw: Raw, mode: str, d: pd.Timestamp | None) -> pd.DataFrame:
    """fresh: значения как в файле (строки до d), строка d — со срезом 18:50 (вечер дня d недоступен); rule и rule1: все строки со срезом."""
    cut, full = raw.rvm_cut(), raw.rvm
    if mode != "fresh":
        r = cut
    elif d is None:
        r = full
    else:
        r = pd.concat([full[full["date"] < d], cut[cut["date"] == d]], ignore_index=True)
    r = r.sort_values(["ticker", "date"]).reset_index(drop=True)
    if mode == "rule1":
        for c in ("rv_daily", "rv_annualized", "close"):
            r[c] = r.groupby("ticker")[c].shift(1)
    return r if d is None else r[r["date"] <= d]


def tables(raw: Raw, mode: str, d: pd.Timestamp | None = None) -> tuple:
    """(rv_moex, yahoo, macro) режима fresh | rule | rule1; d — усечение по d (сырьё без недоступного на d, строки после d нет)."""
    src = raw if d is None else cut_raw(raw, d)
    base = "fresh" if mode == "fresh" else "rule"
    y, m = yahoo_table(src, base), macro_table(src, base)
    if mode == "rule1":
        y, m = [t.assign(**{c: t[c].shift(1) for c in t.columns if c != "date"}) for t in (y, m)]
    return rvm_mode(raw, mode, d), y, m


def features(raw: Raw, builder: type, mode: str, d: pd.Timestamp | None = None) -> pd.DataFrame:
    """Внешние признаки по таблицам режима (строки — даты календаря, индекс date)."""
    e = builder(*tables(raw, mode, d)).build_all_external_features(verbose=False)
    e["date"] = pd.to_datetime(e["date"])
    return e.set_index("date").sort_index()
