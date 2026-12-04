"""В11-H5R1: данные и типы дат для разбора h5 (`UPR8.LG5.GF175`). Только чтение; обучений нет.

dev — сохранённые ряды `UPR8.LG5.GF175_dev_s{42,43,44}` (только `_dev_`), строки читаются предикатом даты так, что t⁺ ≤ 2021-12-31; КЛ1 — `kal.pit.factor` (как в версии).
Тест 2019 — ряды отдельного прогона `data/regen/gl3v_lgbm/t19/UPR8.LG5.GF175.t19.s*` и замороженный КЛ1 `lgbm_t19.calib.frozen_factor` (как в T19).
Панель — `features_all.parquet` (date, ticker, rv) с предикатом date ≤ 2021-12-31; t⁺ = дата 5-й следующей строки бумаги (как `common.data._add_targets`).
Каждое чтение файла пишется в READS (проверка G3).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from models_v2.gl3v.common.data import FEATURES_DISS, TICKERS  # noqa: E402
from models_v2.gl3v.kal import pit  # noqa: E402
from models_v2.gl3v.lgbm_t19 import calib  # noqa: E402

H, SEEDS = 5, (42, 43, 44)
CUT = pd.Timestamp("2021-12-31")
D_STAR = pd.Timestamp("2018-12-31")
DEV = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v/data/regen/gl3v/UPR8/UPR8.LG5.GF175_dev_s{s}.parquet")
T19 = ROOT / "data/regen/gl3v_lgbm/t19/UPR8.LG5.GF175.t19.s{s}.parquet"
PRINT = ROOT / "moex_volatility/data/predictions/test_2019/lightgbm_h5.parquet"
EXPS = ROOT / "data/calendar/expirations.csv"
REF_DEV, REF_T19 = 0.3693627561804216, 0.404545  # decisions_LG5.json (GF175 m17_dev); T19.md / OTCHET_V10_T19b.md
READS: list = []


class Leak(Exception):
    """Строка с t⁺ позже 2021-12-31 в данных разбора."""


def guard(df: pd.DataFrame, limit: pd.Timestamp = CUT) -> pd.DataFrame:
    """Отказ, если есть строка с t⁺ > limit или датой > limit."""
    if len(df) and (pd.to_datetime(df["tp"]).max() > limit or pd.to_datetime(df["date"]).max() > limit):
        raise Leak(f"строка с t⁺ {pd.to_datetime(df['tp']).max().date()} > {limit.date()}")
    return df


def _read(p: Path, **kw) -> pd.DataFrame:
    READS.append(str(p))
    d = pd.read_parquet(p, **kw)
    d["date"] = pd.to_datetime(d["date"])
    return d


def panel() -> pd.DataFrame:
    """date, ticker, rv, tp, y (RV дня t⁺), только даты ≤ 2021-12-31."""
    P = _read(FEATURES_DISS, columns=["date", "ticker", "rv"], filters=[("date", "<=", CUT)])
    assert P["date"].max() <= CUT
    P = P[P["ticker"].isin(TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = P.groupby("ticker")
    P["tp"], P["y"] = g["date"].shift(-H), g["rv"].shift(-H)
    return P


def dev_frames(P: pd.DataFrame) -> list:
    """Кадры по зёрнам: date, ticker, rv, f (сырой), tp, F (с КЛ1 PIT), только t⁺ ≤ 2021-12-31 (предикат чтения по дате)."""
    last = P[P["tp"].notna()].groupby("ticker")["date"].max()
    assert last.nunique() == 1, "конец dev различается по бумагам"
    out = []
    for s in SEEDS:
        d = _read(Path(str(DEV).format(s=s)), columns=["date", "ticker", "rv", "f"], filters=[("date", "<=", last.iloc[0])])
        m = d.merge(P[["date", "ticker", "tp", "y"]], on=["date", "ticker"], how="left", validate="one_to_one")
        assert m["tp"].notna().all() and np.allclose(m["rv"], m["y"], rtol=1e-12), "факт ряда ≠ RV панели в t⁺"
        m = guard(m.sort_values(["date", "ticker"]).reset_index(drop=True))
        m["F"] = m["f"].to_numpy(float) * pit.factor(m[["date", "ticker", "rv", "f", "tp"]], "KL1")
        out.append(m.drop(columns="y"))
    return out


def t19_frames() -> tuple:
    """(кадры 2019 с замороженным КЛ1, кадры 2017–2018 с PIT КЛ1 по датам ≤ D_STAR — пул прошлых строк для замороженных поправок, множители)."""
    test, past, cs = [], [], []
    for s in SEEDS:
        d = _read(Path(str(T19).format(s=s)))
        d["tp"] = pd.to_datetime(d["tp"])
        guard(d, pd.Timestamp("2020-02-10"))
        hist = d[d["year"] < 2019].sort_values(["date", "ticker"]).reset_index(drop=True)
        c = calib.frozen_factor(hist)
        cs.append(c)
        t = d[d["year"] == 2019].reset_index(drop=True)
        test.append(t.assign(F=t["f"].to_numpy(float) * c)[["date", "ticker", "rv", "f", "tp", "F"]])
        h = hist[hist["date"] <= D_STAR].reset_index(drop=True)
        past.append(h.assign(F=h["f"].to_numpy(float) * pit.factor(h[["date", "ticker", "rv", "f", "tp"]], "KL1"))[["date", "ticker", "rv", "f", "tp", "F"]])
    return test, past, cs


def printed() -> pd.DataFrame:
    d = _read(PRINT, filters=[("date", "<", pd.Timestamp("2026-03-02"))])
    return d.rename(columns={"rv_actual": "rv", "rv_pred": "F"})[["date", "ticker", "rv", "F"]]


def qlike(rv, F) -> np.ndarray:
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def losses(frames: list, col: str = "F") -> pd.DataFrame:
    """date, ticker, rv, tp, L (среднее QLIKE по зёрнам), e (среднее ln(RV/F) по зёрнам); строки rv ≤ 0 — вне (как evalq.align)."""
    b = frames[0]
    for f in frames[1:]:
        assert (f["date"].to_numpy() == b["date"].to_numpy()).all() and (f["ticker"].to_numpy() == b["ticker"].to_numpy()).all()
    ok = b["rv"].to_numpy(float) > 0
    L = b.loc[ok, ["date", "ticker", "rv", "tp"]].copy()
    L["L"] = np.mean([qlike(f["rv"].to_numpy(float)[ok], f[col].to_numpy(float)[ok]) for f in frames], axis=0)
    L["e"] = np.mean([np.log(f["rv"].to_numpy(float)[ok] / f[col].to_numpy(float)[ok]) for f in frames], axis=0)
    return L.reset_index(drop=True)


def m17(L: pd.DataFrame) -> float:
    g = L.groupby("ticker")["L"].mean()
    assert len(g) == 17, f"бумаг {len(g)}"
    return float(g.mean())


def contrib(L: pd.DataFrame, mask) -> float:
    """Вклад строк mask в М17 (Σ потерь бумаги по mask / строк бумаги, среднее по 17)."""
    n = L.groupby("ticker")["L"].size()
    s = L["L"].where(np.asarray(mask), 0.0).groupby(L["ticker"]).sum()
    return float((s / n).mean())


# ---- типы даты цели ------------------------------------------------------------------------------------------------------------------------
def sessions(P: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.sort(P["date"].unique()))


def ny_rank(dates, S: pd.DatetimeIndex, month_start: int | None = None) -> np.ndarray:
    """k = номер сессии нового года (1…5), в которую попадает t⁺ = d + 5 сессий, если до конца года на d осталось < 5 сессий; иначе 0.
    Известно на d: нужно только число оставшихся сессий текущего года (календарь года опубликован до его начала).
    month_start = m (2…12) — плацебо-контроль: то же для границы «конец месяца m−1 → первые 5 сессий месяца m»."""
    d = pd.DatetimeIndex(dates)
    pos = S.searchsorted(d)
    if month_start is None:
        end = pd.DatetimeIndex([pd.Timestamp(y, 12, 31) for y in d.year])
        left = S.searchsorted(end, side="right") - pos - 1
        return np.where(left < H, H - left, 0)
    out = np.zeros(len(d), int)
    for y in np.unique(d.year):
        first = S.searchsorted(pd.Timestamp(y, month_start, 1))
        k = first - pos  # сессий от d до первой сессии месяца m (не включая d)
        hit = (d.year == y) & (k >= 1) & (k <= H)
        out[hit] = (H - k + 1)[hit]
    return out


def types(tp: pd.Series, S: pd.DatetimeIndex, exp_q: set) -> pd.DataFrame:
    """Описательные типы фактической даты цели t⁺ (сессии панели ≤ 2021-12-31). Будний день без сессии = праздник / нерабочий день."""
    u = pd.DatetimeIndex(np.unique(pd.DatetimeIndex(tp)))
    days = pd.date_range(S.min(), CUT)
    hol = pd.DatetimeIndex(days[(days.dayofweek < 5) & ~days.isin(S)])

    def near(sign, K):
        return np.array([any((x + pd.Timedelta(days=sign * k)) in hol for k in range(1, K + 1)) for x in u])
    i = S.searchsorted(u)
    gap = np.asarray((u - S[np.maximum(i - 1, 0)]).days)
    y0 = S.searchsorted(pd.DatetimeIndex([pd.Timestamp(y, 1, 1) for y in u.year]))
    third = (u.dayofweek == 3) & (u.day >= 15) & (u.day <= 21)
    T = pd.DataFrame({"first5_of_year": i - y0 < H, "jan_legal_holiday": (u.month == 1) & (u.day <= 8) & (u.dayofweek < 5),
                      "between_holidays": near(-1, 5) & near(1, 5), "after_long_break": gap >= 4, "pre_holiday": near(1, 3),
                      "saturday": u.dayofweek == 5, "exp_quarter": u.isin(list(exp_q)), "exp_month_3thu": third & ~u.isin(list(exp_q)),
                      "dow": u.dayofweek}, index=u)
    return T.loc[pd.DatetimeIndex(tp)].reset_index(drop=True)


def exp_quarter() -> set:
    """Квартальные экспирации ≤ 2021-12-31: файл отсортирован по дате, чтение строк обрывается на первой дате 2022 года."""
    READS.append(str(EXPS))
    out = set()
    with open(EXPS, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["date"] > "2021-12-31":
                break
            out.add(pd.Timestamp(row["date"]))
    return out
