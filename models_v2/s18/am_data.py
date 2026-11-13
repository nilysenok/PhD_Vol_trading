"""S-AM-DATA (Ж-268; `docs/otchety/harj_struct/S_AM_SPEC.md` разд. 3, 10; `AM_AUDIT.md` разд. 1.2 п. 1–4, 3.1 R1–R9): часы торговой активности SBER.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Читает только бары SBER (`fwd_src.Src`: begin, close, volume, value) и календарь 3124 сессий; RV, BV, J, компоненты не читает.
Публичное API:
- `R0` (2016-06-03), `NORM = 250`, `LO = 0.25`, `HI = 4.0`, `SHIFT = 252`, `Q_WIN = 22`, `ACT_PATH` (= AM/act.parquet).
- `norm(v)`: N_r = среднее v за 250 ПРЕДЫДУЩИХ сессий (r >= 250, иначе NaN); `ratio(v, N)`; `shifted(a)`: a_{r-252} при r >= r0, иначе 1 (без переноса); `q22(a, seg)`: ln((1/22)·Σ a за 22 строки сегмента), NaN, пока окно не целиком в сегменте.
- `activity(cut=LAST_SESSION, src=None, bars=None) -> DataFrame`: индекс — канонические сессии <= cut; колонки v (рубли основной сессии), n_bars, u1 (медиана value/(volume·close)), N, a_raw, a (clip), a_clock (1 до r0), a_shift (S-AMP), q22 (S-AMX), seg. Отказ SystemExit: U1 вне [0,9; 1,1], v <= 0 или нет баров у канонической сессии (без подстановок, Д4).
- `session_stats(bars, cal)`, `u2_days(vol)`: список дней, где volume вне [0,2; 5]·медиана 20 прошлых (печатается, не исключается).
Запуск: `python3 -W ignore -m models_v2.s18.am_data [--check | --check-pit | --check-shift | --write]` (проверки только читают; код — `am_data_chk.py`)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2 import daily as D
from models_v2.s17.fwd_src import LAST_SESSION, ROOT, Src

R0 = pd.Timestamp("2016-06-03")
NORM, LO, HI, SHIFT, Q_WIN = 250, 0.25, 4.0, 252, 22
CAL_PATH = ROOT / "data/fwd/models/calendar.parquet"
AM_DIR = ROOT / "data/regen/harj_struct/AM"
ACT_PATH = AM_DIR / "act.parquet"
COLS = ["v", "n_bars", "u1", "N", "a_raw", "a", "a_clock", "a_shift", "q22", "seg"]


def norm(v: np.ndarray) -> np.ndarray:
    """N_r — среднее v предыдущих NORM сессий; сессия r в норму не входит (R3)."""
    out = np.full(len(v), np.nan)
    if len(v) > NORM:
        out[NORM:] = np.lib.stride_tricks.sliding_window_view(v[:-1], NORM).mean(axis=1)
    return out


def ratio(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    return v / n


def shifted(a: np.ndarray) -> np.ndarray:
    """a^P_r = a_{r-SHIFT} при r >= r0, иначе 1; по строкам сессий, без переноса."""
    i0 = NORM + SHIFT
    out = np.ones(len(a))
    out[i0:] = a[i0 - SHIFT:len(a) - SHIFT]
    return out


def q22(a: np.ndarray, seg: np.ndarray) -> np.ndarray:
    out = np.full(len(a), np.nan)
    for s in np.unique(seg):
        ix = np.flatnonzero(seg == s)
        if len(ix) >= Q_WIN:
            w = np.lib.stride_tricks.sliding_window_view(a[ix], Q_WIN).sum(axis=1)
            out[ix[Q_WIN - 1:]] = np.log(w / Q_WIN)
    return out


def session_stats(bars: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """R1: v = Σ value баров основной сессии 10:00…18:40; только канонические сессии."""
    b = D.main_session(bars[["begin", "close", "volume", "value"]])
    b = b.assign(date=b["begin"].dt.normalize(), rel=b["value"] / (b["volume"] * b["close"]))
    g = b.groupby("date")
    t = pd.DataFrame({"v": g["value"].sum(), "n_bars": g["value"].size(), "u1": g["rel"].median(),
                      "vmin": g["value"].min(), "vol": g["volume"].sum()})
    return t.reindex(cal)


def u2_days(vol: pd.Series) -> list:
    med = vol.shift(1).rolling(20).median()
    r = vol / med
    return list(vol.index[(r < 0.2) | (r > 5)])


def activity(cut=LAST_SESSION, src=None, bars=None) -> pd.DataFrame:
    cal = pd.DatetimeIndex(pd.read_parquet(CAL_PATH, columns=["date"])["date"])
    cal = cal[cal <= pd.Timestamp(cut)]
    bars = (src or Src()).bars("SBER", cut) if bars is None else bars
    t = session_stats(bars, cal)
    if t["v"].isna().any() or (t["v"] <= 0).any() or (t["vmin"] <= 0).any():
        raise SystemExit("R7: сессия без баров / с value <= 0 — стоп, без подстановки: %s" % list(t.index[~(t["v"] > 0)][:5]))
    if ((t["u1"] < 0.9) | (t["u1"] > 1.1)).any():
        raise SystemExit("R2/U1: единицы value/(volume·close) вне [0,9; 1,1]: %s" % list(t.index[(t["u1"] < 0.9) | (t["u1"] > 1.1)][:5]))
    v = t["v"].to_numpy(float)
    n = norm(v)
    a_raw = ratio(v, n)
    a = np.clip(a_raw, LO, HI)
    clock = np.where(np.arange(len(v)) >= NORM + SHIFT, a, 1.0)
    seg = (cal > D.GAP[1]).astype(int)
    out = pd.DataFrame({"v": v, "n_bars": t["n_bars"].to_numpy(int), "u1": t["u1"].to_numpy(float), "N": n,
                        "a_raw": a_raw, "a": a, "a_clock": clock, "a_shift": shifted(a),
                        "q22": q22(clock, seg), "seg": seg}, index=cal)
    out.index.name = "d"
    return out[COLS]


def write(act: pd.DataFrame | None = None) -> None:
    act = activity() if act is None else act
    AM_DIR.mkdir(parents=True, exist_ok=True)
    act.to_parquet(ACT_PATH)


def main(argv) -> int:
    from models_v2.s18 import am_data_chk as K
    mode = argv[0] if argv else "--check"
    if mode == "--write":
        write()
        print("записано:", ACT_PATH)
        return 0
    fn = {"--check": K.check, "--check-pit": K.check_pit, "--check-shift": K.check_shift}[mode]
    bad = fn()
    print("ОК" if not bad else "FAIL: " + "; ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
