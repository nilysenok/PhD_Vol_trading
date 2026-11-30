"""C11 V1 (arhitektor, лист Р7-ARH-V1): общий кадр dev h22 для диагностик угла V1 (толкование (71)).

Только чтение сохранённых рядов dev и панели dev (t⁺ ≤ 2021-12-31 проверяется сторожем); ничего не пишет, кроме stdout.
Числа — «потолок / просмотр»: диагностика до регистрации C11 V1, не выбор и не регистрация эффекта.
Цель h22 = RV ОДНОГО дня t⁺ = d + 22 строки бумаги (`common/data.py:74`, шкала О).

Ряды (ln F, выровнены по ключу (date, ticker) ядра HAR-J h22 KAL dev — 21 097 строк):
- lk   — HAR-J FINAL h22 КЛ0 (ядро FIX R8); lk1 — та же с КЛ1;
- j1b  — HAR-J h22 J1b КЛ0 (рекомендованная простая, `T1c10.J1b`);
- M22, HS22 — гибриды C8/C9 (PIN); P5 — гибрид h5 C8 (P5½) дня d; H1 — гибрид h1 C8 (HH½) дня d;
- c5, c1 — ядро HAR-J h5/h1 КЛ1 дня d;
- gru, gru_raw — GRU h22 с КЛ1 / без (`KAL.GRU`), lstm — LSTM h22 КЛ1;
- признаки дня d из панели dev: lrv0 = ln RV_d, lrvw = ln RV^w_d (5), lrvm = ln RV^m_d (22), lrvq = ln среднего RV 66 сессий,
  lrvy = ln среднего RV 250 сессий (≤ d), js = доля скачка за 22 сессии ΣJ/ΣRV.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C10/diag"))
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C9/diag"))
import c10_common as K  # noqa: E402

C = K.C
END = pd.Timestamp("2021-12-31")
T1 = ROOT / "data/regen/gl3v/T1"
qlike, m17, dm, row, fmt, HEAD = C.qlike, C.m17, C.dm, C.row, C.fmt, C.HEAD


def _kal_ln(model: str, kl: str, h: int, key: pd.DataFrame, raw: bool = False) -> np.ndarray:
    d = pd.read_parquet(K.KAL / f"KAL.{model}.{kl}.dev.h{h}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    K.guard(d)
    m = key[["date", "ticker"]].merge(d, on=["date", "ticker"], how="left", validate="one_to_one")
    v = m["f_s0"].to_numpy() / (m["c_s0"].to_numpy() if raw else 1.0)
    return np.log(v)


def _t1(name: str, key: pd.DataFrame) -> np.ndarray:
    d = pd.read_parquet(T1 / name)
    d["date"] = pd.to_datetime(d["date"])
    K.guard(d)
    col = next(c for c in ("f_s0", "f", "F") if c in d.columns)
    m = key[["date", "ticker"]].merge(d[["date", "ticker", col]], on=["date", "ticker"], how="left", validate="one_to_one")
    return np.log(m[col].to_numpy())


def _panel_feats(key: pd.DataFrame) -> pd.DataFrame:
    p = K.panel()[["date", "ticker", "rv", "jump"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    bad = ~(p["rv"] > 0)
    p["rvx"] = p["rv"].where(~bad).groupby(p["ticker"]).ffill()
    g = p.groupby("ticker", sort=False)["rvx"]
    p["lrv0"] = np.log(p["rvx"])
    p["lrvw"] = np.log(g.transform(lambda s: s.rolling(5).mean()))
    p["lrvm"] = np.log(g.transform(lambda s: s.rolling(22).mean()))
    p["lrvq"] = np.log(g.transform(lambda s: s.rolling(66).mean()))
    p["lrvy"] = np.log(g.transform(lambda s: s.rolling(250, min_periods=120).mean()))
    jj = p["jump"].clip(lower=0).fillna(0.0)
    sj = jj.groupby(p["ticker"]).transform(lambda s: s.rolling(22).sum())
    sr = p["rvx"].groupby(p["ticker"]).transform(lambda s: s.rolling(22).sum())
    p["js"] = (sj / sr).clip(0, 1)
    p["vov"] = p["lrv0"].groupby(p["ticker"]).transform(lambda s: s.rolling(22).std())
    cols = ["date", "ticker", "lrv0", "lrvw", "lrvm", "lrvq", "lrvy", "js", "vov"]
    return key[["date", "ticker"]].merge(p[cols], on=["date", "ticker"], how="left", validate="one_to_one")


def frame() -> pd.DataFrame:
    """Кадр dev h22 (ключ ядра KAL), все ряды — ln F; сторож dev."""
    key = K.core(22)
    K.guard(key)
    f = key.copy()
    f["lk1"] = _kal_ln("HARJ", "KL1", 22, key)
    hy = K.hybrids(22, key)
    f["M22"], f["HS22"] = hy["M22"], hy["HS22"]
    f["P5"] = K.other_h(5, key, "hyb")
    f["H1"] = K.other_h(1, key, "hyb")
    f["c5"] = K.other_h(5, key, "core")
    f["c1"] = K.other_h(1, key, "core")
    f["j1b"] = _t1("T1c10.J1b.KL0.dev.h22.parquet", key)
    f["gru"] = _kal_ln("GRU", "KL1", 22, key)
    f["gru_raw"] = _kal_ln("GRU", "KL1", 22, key, raw=True)
    f["lstm"] = _kal_ln("LSTM", "KL1", 22, key)
    pf = _panel_feats(key)
    for c in pf.columns[2:]:
        f[c] = pf[c].to_numpy()
    f["year"] = f["date"].dt.year
    K.guard(f)
    return f


def shift252(f: pd.DataFrame, v: np.ndarray, fill: np.ndarray) -> np.ndarray:
    """Сдвиг на 252 строки бумаги без переноса; первые 252 — fill (класс № 174, 218 (е))."""
    return C.shift_sessions(f[["date", "ticker"]], v, 252, fill=fill)
