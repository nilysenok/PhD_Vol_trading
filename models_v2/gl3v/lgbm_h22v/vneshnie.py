"""Внешние ряды листа В16-RVI22 и признаки рыночного уровня на календаре сессий Мосбиржи (PIT). Только чтение `data/regen/gl3v_lgbm/vneshnie/` (sha — SHA256SUMS.txt).

Читаются строки с датой ≤ 31.12.2021 и < 2026-03-02 (предикат при чтении; чтение останавливается на первом блоке строк после границы).
Сдвиг ряда: 0 — значение даты d (строка даты d; нет строки — пропуск, без заполнения); 1 — значение последней непустой строки источника строго раньше d
(если она старше предыдущей сессии календаря — «устаревшая» строка, число таких строк считается и раскрывается). Окна — по сессиям календаря, строгие (нет данных в окне — пропуск).
Рыночная RV сессии d = среднее по 17 бумагам ln(RV + 1e-10) (единое определение с Д1). Премия = ln RVI − ln(100·√(252·exp(среднее рыночной ln RV за 22 сессии))), в единицах годовой волатильности, %.
После регистрации карточек файл не правится (ключ рядов включает его sha).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22n import panel

REPO = Path(__file__).resolve().parents[3]
EXT = REPO / "data/regen/gl3v_lgbm/vneshnie"
CUT, LIMIT, EPS = panel.CUT, pd.Timestamp("2026-03-02"), 1e-10
# имя → (файл, столбец даты, столбцы значений, объявленный сдвиг в сессиях)
SERIES = {
    "RVI": ("iss_RVI_history.csv", "tradedate", ("close",), 0),
    "IMOEX": ("iss_IMOEX_history.csv", "tradedate", ("close", "high", "low"), 0),
    "RTSI": ("iss_RTSI_history.csv", "tradedate", ("close",), 0),
    "USD_CB": ("cbr_usd_rub_official.csv", "date_of_rate", ("rub_per_usd",), "действует"),  # Date — день вступления в силу; записей на понедельники нет (курс пятницы)
    "USD_BIRZH": ("iss_USD000UTSTOM_history.csv", "tradedate", ("close",), 1),
    "VIX": ("fred_VIXCLS.csv", "date", ("value",), 1),
    "OVX": ("fred_OVXCLS.csv", "date", ("value",), 1),
    "VXEEM": ("fred_VXEEMCLS.csv", "date", ("value",), 1),
    "BRENT": ("fred_DCOILBRENTEU.csv", "date", ("value",), 1),
}
BLOCK_RVI = ("lnrvi", "prem", "d5_lnrvi", "d22_lnrvi")
BLOCK_FULL = BLOCK_RVI + ("rng", "rng5", "rng22", "usd5", "lnvix", "lnovx", "lnbrent")
EXT_FILES = tuple(v[0] for v in SERIES.values())


def read_ext(name: str) -> pd.DataFrame:
    """Таблица ряда по датам (индекс), значения ≤ 0 и нечисловые — пропуск; строки только с датой ≤ 31.12.2021 и < 2026-03-02."""
    rel, dcol, vcols, _ = SERIES[name]
    parts = []
    for ch in pd.read_csv(EXT / rel, usecols=[dcol, *vcols], chunksize=400):
        ch[dcol] = pd.to_datetime(ch[dcol])
        keep = ch[(ch[dcol] <= CUT) & (ch[dcol] < LIMIT)]
        parts.append(keep)
        if len(keep) < len(ch):
            break
    t = pd.concat(parts).set_index(dcol).sort_index()
    t = t.apply(pd.to_numeric, errors="coerce")
    t = t.where(t > 0)
    if len(t) and t.index.max() > CUT:
        raise SystemExit(f"отказ: ряд {name} содержит дату позже {CUT.date()}")
    return t


def ext_sha() -> str:
    """Хэш входов (Д5): sha256 используемых csv, как они лежат (сверка с SHA256SUMS.txt — отдельной командой)."""
    h = hashlib.sha256()
    for f in sorted(EXT_FILES):
        h.update(hashlib.sha256((EXT / f).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def check_sums() -> list:
    """Расхождения sha256 используемых файлов с SHA256SUMS.txt (пусто = OK)."""
    want = {}
    for ln in (EXT / "SHA256SUMS.txt").read_text().splitlines():
        p = ln.split()
        if len(p) >= 2:
            want[p[1]] = p[0]
    return [f for f in EXT_FILES if hashlib.sha256((EXT / f).read_bytes()).hexdigest() != want.get(f)]


def on_calendar(s: pd.Series, cal: pd.DatetimeIndex, lag: int) -> tuple:
    """(значения на сессиях cal, булев вектор «устаревшая строка»). lag 0 — точное совпадение даты; lag 1 — последняя непустая строка строго раньше d."""
    s = s.dropna()
    if lag == 0:
        return s.reindex(cal), np.zeros(len(cal), bool)
    sd = s.index.to_numpy("datetime64[ns]")
    # lag 1 — строго раньше d; "действует" — курс, вступивший в силу не позже d (записи ЦБ известны накануне вступления; это не заполнение)
    pos = np.searchsorted(sd, cal.to_numpy("datetime64[ns]"), side="left" if lag == 1 else "right") - 1
    ok = pos >= 0
    p = np.clip(pos, 0, None)
    vals = np.where(ok, s.to_numpy(float)[p], np.nan)
    prev = np.r_[np.datetime64("NaT"), cal.to_numpy("datetime64[ns]")[:-1]]
    stale = ok & (sd[p] < prev) if lag == 1 else ok & (sd[p] < cal.to_numpy("datetime64[ns]"))  # «не строка даты d»: число строк, взятых из более ранней записи
    return pd.Series(vals, index=cal), stale


def market(root, log: list | None = None) -> pd.Series:
    """Рыночная ln RV по датам сессий (среднее по 17 бумагам ln(RV + 1e-10)); строки панели ≤ 31.12.2021, фильтр при чтении."""
    t = panel.read_filtered(root, panel.DISS_REL, ["date", "ticker", "rv"], log)
    t = t[t["ticker"].isin(data.TICKERS)]
    return np.log(t["rv"].astype(float) + EPS).groupby(t["date"]).mean().sort_index()


def roll(x: pd.Series, n: int, fn: str = "mean") -> pd.Series:
    """Строгое окно из n сессий: нет всех n значений — пропуск."""
    return getattr(x.rolling(n, min_periods=n), fn)()


def features(mkt: pd.Series) -> tuple:
    """(таблица признаков по сессиям mkt.index, справка: устаревшие строки по рядам). Все столбцы блока `BLOCK_FULL`."""
    cal, f, info = mkt.index, {}, {}

    def get(name: str, col: str) -> pd.Series:
        t = read_ext(name)
        x, stale = on_calendar(t[col], cal, SERIES[name][3])
        info[f"{name}.{col}"] = {"lag": SERIES[name][3], "nan": int(x.isna().sum()), "stale": int(stale.sum()), "max_date": str(t.index.max().date())}
        return x

    lnrvi = np.log(get("RVI", "close"))
    f["lnrvi"] = lnrvi
    f["prem"] = lnrvi - (np.log(100.0) + 0.5 * np.log(252.0) + 0.5 * roll(mkt, 22))
    f["d5_lnrvi"], f["d22_lnrvi"] = lnrvi - lnrvi.shift(5), lnrvi - lnrvi.shift(22)
    f["rng"] = np.log(get("IMOEX", "high") / get("IMOEX", "low"))
    f["rng5"], f["rng22"] = roll(f["rng"], 5), roll(f["rng"], 22)
    usd = np.log(get("USD_CB", "rub_per_usd"))
    f["usd5"] = (usd - usd.shift(5)).abs()
    for k, nm, col in (("lnvix", "VIX", "value"), ("lnovx", "OVX", "value"), ("lnbrent", "BRENT", "value")):
        f[k] = np.log(get(nm, col))
    return pd.DataFrame(f, index=cal), info


def shift_cyclic(F: pd.DataFrame, n: int = 252) -> pd.DataFrame:
    """Контроль: значение блока даты i берётся с сессии i − n (по кругу); распределение и автокорреляция сохраняются, привязка ко времени разрушена."""
    return pd.DataFrame(np.roll(F.to_numpy(), n, axis=0), index=F.index, columns=F.columns)


def permute_years(F: pd.DataFrame, shift: int = 3) -> pd.DataFrame:
    """Контроль: блок года Y заменяется блоком года перестановки (индекс года по кругу + shift), позиция сессии внутри года сохраняется (по границе — последняя сессия)."""
    yr = F.index.year.to_numpy()
    ys = sorted(set(yr))
    out = np.full(F.shape, np.nan)
    src = {y: np.flatnonzero(yr == ys[(i + shift) % len(ys)]) for i, y in enumerate(ys)}
    for y in ys:
        dst = np.flatnonzero(yr == y)
        s = src[y]
        out[dst] = F.to_numpy()[s[np.minimum(np.arange(len(dst)), len(s) - 1)]]
    return pd.DataFrame(out, index=F.index, columns=F.columns)
