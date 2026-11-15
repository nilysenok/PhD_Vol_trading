"""W1-F, данные (`docs/otchety/harj_struct/W1/F/CARD.md` разд. 2, 6): опора F⁰ = S-RCK, цель RV t⁺ — побитно из `R/rck.parquet`; признаки дня d — из `CM/feat.parquet`. Только чтение складов.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Публичное API:
- `build(x, f) -> dict`: x — кадр rck (d, t_plus, rv, F), f — кадр feat (d, j, rv, c_m, p_m, u_m); проверки дат и календаря. Ключи: x, d, tp, rv, F0, lnF0, js (J/RV дня d), lv (ln F⁰_d − ln RV_m,d), src (строка D_M сессии s(d) − 252 или −1).
- `load(check=True) -> dict`: чтение складов, sha256 файлов и списков дат (отказ при расхождении), затем `build`.
- `z_raw(D, U, c, rows) -> (n, 3)`: z₁ = ln(1 + #{последние 22 пары с t⁺ ≤ d: U > c}), z₂ = js, z₃ = lv. U пар с t⁺ > d не читается: счёт идёт по префиксу пар, отсортированных по t⁺.
- `z_shift(D, U, c, rows) -> (n, 3)`: z строки src (сдвиг на 252 сессии календаря `feat.parquet`, без переноса); строки без источника — NaN.
Запуск: модуль без CLI (проверки — `wf_chk`)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "data/regen/harj_struct"
RCK, FEAT = H / "R/rck.parquet", H / "CM/feat.parquet"
RCK_SHA = "97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81"      # = снимок w1_guard 15.11
FEAT_SHA = "e31691e0d0dfff1f083d17f97f126ff0afb462d7b07db35f1c5549304b433029"
SHA_T = "09e01f40b0b7cad96605f3df411ccba151c7ecdaceac78b8b15114ea9523b5ca"         # пакет W1 разд. 2
SHA_DT = "eac29f43cafc1add278b50771182b8ec95eadc3dc81f90db7a2a92db562b776d"
N_D, WIN, SHIFT = 2198, 22, 252


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_dates(x: pd.DataFrame) -> tuple:
    t = pd.to_datetime(x["t_plus"]).dt.strftime("%Y-%m-%d")
    d = pd.to_datetime(x["d"]).dt.strftime("%Y-%m-%d")
    return (hashlib.sha256(("\n".join(t) + "\n").encode()).hexdigest(),
            hashlib.sha256(("\n".join(d + "," + t) + "\n").encode()).hexdigest())


def build(x: pd.DataFrame, f: pd.DataFrame) -> dict:
    x = x[["d", "t_plus", "rv", "F"]].reset_index(drop=True)
    d, tp = pd.DatetimeIndex(x["d"]), pd.DatetimeIndex(x["t_plus"])
    if len(x) != N_D or not (tp.is_monotonic_increasing and tp.is_unique and (d < tp).all()):
        raise SystemExit("rck: не 2198 пар, t⁺ не возрастает или d ≥ t⁺ — отказ")
    sess = pd.DatetimeIndex(f["d"])
    if not (sess.is_monotonic_increasing and sess.is_unique):
        raise SystemExit("feat: календарь сессий не возрастает — отказ")
    pos = sess.get_indexer(d)
    if (pos < 0).any():
        raise SystemExit("feat: нет сессии для %d дат d — отказ" % int((pos < 0).sum()))
    g = f.iloc[pos]
    rvm = (g["c_m"] + g["p_m"] + g["u_m"]).to_numpy(float)
    F0 = x["F"].to_numpy(float)
    js = (g["j"] / g["rv"]).to_numpy(float)
    lv = np.log(F0) - np.log(rvm)
    if not (np.isfinite(js).all() and np.isfinite(lv).all() and (F0 > 0).all()):
        raise SystemExit("входы дня d: не конечны или F⁰ ≤ 0 — отказ")
    sp = pos - SHIFT
    sd = np.where(sp >= 0, sess.asi8[np.maximum(sp, 0)], -1)
    row = pd.Index(d.asi8).get_indexer(sd)
    src = np.where(sp >= 0, row, -1)
    return dict(x=x, d=d.to_numpy("datetime64[ns]"), tp=tp.to_numpy("datetime64[ns]"), rv=x["rv"].to_numpy(float),
                F0=F0, lnF0=np.log(F0), js=js, lv=lv, src=src.astype(int), pos=pos.astype(int))


def read_frames() -> tuple:
    x = pd.read_parquet(RCK, columns=["d", "t_plus", "rv", "F"])
    f = pd.read_parquet(FEAT, columns=["j", "rv", "c_m", "p_m", "u_m"]).reset_index()
    return x, f


def load(check: bool = True) -> dict:
    if check and (sha_file(RCK), sha_file(FEAT)) != (RCK_SHA, FEAT_SHA):
        raise SystemExit("sha256 rck.parquet / feat.parquet ≠ зафиксированных — отказ")
    x, f = read_frames()
    if check and sha_dates(x) != (SHA_T, SHA_DT):
        raise SystemExit("sha256 списка t⁺ или пар (d, t⁺) ≠ пакету W1 — отказ")
    return build(x, f)


def z_raw(D: dict, U: np.ndarray, c: float, rows) -> np.ndarray:
    rows = np.asarray(rows, int)
    n = np.searchsorted(D["tp"], D["d"][rows], side="right")          # пары с t⁺ ≤ d — префикс D_M
    ex = np.concatenate([[0], np.cumsum(np.asarray(U, float) > c)])
    cnt = ex[n] - ex[np.maximum(n - WIN, 0)]
    return np.column_stack([np.log1p(cnt), D["js"][rows], D["lv"][rows]])


def z_shift(D: dict, U: np.ndarray, c: float, rows) -> np.ndarray:
    rows = np.asarray(rows, int)
    s = D["src"][rows]
    out = np.full((len(rows), 3), np.nan)
    ok = s >= 0
    if ok.any():
        out[ok] = z_raw(D, U, c, s[ok])
    return out
