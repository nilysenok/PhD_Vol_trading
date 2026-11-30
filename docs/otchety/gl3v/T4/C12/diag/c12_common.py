"""C12 диагностики (arhitektor, лист Р7-ARH12, толкование (71)): кадр dev «базы C10/C9 + компоненты каналов C8 + версии R9».

Только чтение сохранённых рядов dev (даты и t⁺ ≤ 2021-12-31, сторож); full-файлы не открываются (чтение рядов — с фильтром
date ≤ 2021-12-31, цели t⁺ — из лёгкой панели dev `t4c7.inputs.keys(DEV_END)`); пишет только stdout. Числа — «потолок / просмотр».

Ключ кадра h — ключ единицы действующего F: h1 `T4C10H1` (F = HG), h5 `T4C9H5` (F = F5c), h22 `T4C9H22` (F = HS22).
Компоненты действующих каналов — как построены в C7–C9 (`t4c7.inputs.frame`: ядро lk, X lx, L ll — геометрическое среднее зёрен);
LIN h1 = 2·ln HH½ − ln B0c8 (HH½ = ½ ln B0c8 + ½ ln LIN, C8). Версии R9 — файлы манифеста FIX R9 с КЛ манифеста
(КЛ1 — `kal.calc.calibrate` по закрытым парам на dev-кадре, как `t4c7.inputs` для `T3S2.R2`); многозерновые — геометрическое
среднее зёрен (канал, ARH7 1.3); М17 для сверки с FIX — среднее потерь зёрен (Д7, класс № 221/222).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import pickle  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C9/diag"))
import c9_common as C  # noqa: E402
from models_v2.gl3v.kal import calc as kcalc, spec as kspec  # noqa: E402
from models_v2.gl3v.t4c7 import inputs as c7in  # noqa: E402

END = pd.Timestamp("2021-12-31")
T4 = ROOT / "data/regen/gl3v/T4"
qlike, m17, dm, row, shift_sessions, half_weights = C.qlike, C.m17, C.dm, C.row, C.shift_sessions, C.half_weights

# Версии R9 (FIX R9, коммит 5c425631): id → (h, КЛ, группы файлов зёрен dev, пути от data/regen/gl3v/)
R9 = {
    "X1.S5S1": (1, "KL1", [["T2/T2S5.S1_h1_dev_s42.parquet"]]),
    "X1.S3S1": (1, "KL1", [["U/T2S3/S1_h1_dev_s42.parquet"]]),
    "J1.K1E1": (1, "KL0", [["T1/T1s5.Z.K1E1.KL0.dev.h1.parquet"]]),
    "X5.K2": (5, "KL1", [[f"T2/T2S5.K2_h5_dev_s{s}.parquet"] for s in (42, 43, 44)]),
    "X5.D1": (5, "KL1", [[f"U/T2S2/D1_h5_s{s}.parquet"] for s in (42, 43, 44)]),
    "L5.S4S1": (5, "KL1", [["T3/T3S4.h5.S1.h5.s42.parquet"]]),
    "J5.FINAL": (5, "KAL", [["KAL/KAL.HARJ.KL1.dev.h5.parquet"]]),
    "J5.E2P6": (5, "KL0", [["T1/T1S7.h5.Z.E2P6.KL1.dev.parquet"]]),  # файл уже с КЛ1 (имя манифеста)
    "X22.Kc": (22, "KL0", [["U/T2S4/Kc_h22_s42.parquet"]]),
    "J22.J1b": (22, "KL0", [["T1/T1c10.J1b.KL0.dev.h22.parquet"]]),
    "J22.FINAL": (22, "KL0", [["T1/T1-FULL-FINAL_h22.parquet"]]),
}


def unit(name: str) -> dict:
    d = pickle.load(open(T4 / name, "rb"))
    u = d.get("u", d)
    k = u["key"].reset_index(drop=True).copy()
    k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
    if k["tp"].max() > END or k["date"].max() > END:
        raise SystemExit(f"{name}: кадр выходит за dev")
    u["key"] = k
    return u


def _align(key: pd.DataFrame, d: pd.DataFrame, col: str, who: str) -> np.ndarray:
    m = key[["date", "ticker"]].merge(d[["date", "ticker", col]], on=["date", "ticker"], how="left", validate="one_to_one")
    v = m[col].to_numpy(float)
    if np.isnan(v).any():
        raise SystemExit(f"{who}: нет {int(np.isnan(v).sum())} строк ключа")
    return v


def r9(sid: str, key: pd.DataFrame) -> dict:
    """ln F версии R9 по ключу: lf — геометрическое среднее зёрен (канал), seeds — ln F каждого зерна; rv = y ключа (проверка)."""
    h, kl, groups = R9[sid]
    K = c7in.keys(END, (h,))
    seeds = []
    for grp in groups:
        if kl == "KAL":
            d = pd.read_parquet(ROOT / "data/regen/gl3v" / grp[0], filters=[("date", "<=", END)])
            d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
            d = d[d["tp"] <= END].rename(columns={"f_s0": "f"})
        else:
            d = pd.concat([c7in._read(p, END) for p in grp], ignore_index=True)
            d = c7in._with_tp(d, K, h, sid).sort_values(["date", "ticker"]).reset_index(drop=True)
            if kl == "KL1":
                cell = kspec.Cell("BASE", "BASE", h, "BASE", False, kspec.NO5, ())
                d = kcalc.calibrate(d, "KL1", cell)[["date", "ticker", "rv", "f", "tp"]]
        if pd.to_datetime(d["tp"]).max() > END:
            raise SystemExit(f"{sid}: t⁺ за dev")
        d = d.assign(lf=np.log(d["f"].to_numpy(float)))
        lf = _align(key, d, "lf", sid)
        rv = _align(key, d, "rv", sid)
        if not np.allclose(rv, key["y"].to_numpy(float), rtol=1e-9, atol=0):
            raise SystemExit(f"{sid}: rv ≠ y ключа")
        seeds.append(lf)
    S = np.vstack(seeds)
    return {"lf": S.mean(axis=0), "seeds": S}


def m17_seeds(key, y, S) -> float:
    """М17 как в FIX: потери зёрен усредняются по строке (Д7)."""
    return m17(key, np.mean([qlike(y, s) for s in S], axis=0))


def frame(h: int) -> tuple[pd.DataFrame, dict]:
    """Ключ (date, ticker, tp, y) действующего F и словарь ln F рядов по ключу."""
    if h == 1:
        u = unit("T4C10H1.unit_h1_O.pkl")
        key, s = u["key"], u["series"]
        c8 = unit("T4C8H1.unit_h1_O.pkl")
        if not (c8["key"][["date", "ticker"]].values == key[["date", "ticker"]].values).all():
            raise SystemExit("ключи C8 и C10 h1 различны")
        out = {"F": C.as_ln(s["HG"]), "HH½": C.as_ln(s["B0"]), "B0c8": C.as_ln(c8["series"]["B0"]), "K": C.as_ln(s["K"])}
        out["LIN"] = 2 * out["HH½"] - out["B0c8"]
        if np.abs(C.as_ln(c8["series"]["HH½"]) - out["HH½"]).max() > 1e-12:
            raise SystemExit("HH½ C8 ≠ B0 C10")
    elif h == 5:
        u = unit("T4C9H5.unit_h5_O.pkl")
        key, s = u["key"], u["series"]
        out = {"F": C.as_ln(s["F5c"]), "P5½": C.as_ln(s["B0"])}
    else:
        u = unit("T4C9H22.unit_h22_O.pkl")
        key, s = u["key"], u["series"]
        out = {"F": C.as_ln(s["HS22"]), "M22": C.as_ln(s["B0"])}
    fr = c7in.frame(h, "dev")
    fr["date"] = pd.to_datetime(fr["date"])
    for c, nm in (("lk", "F0"), ("lx", "X"), ("ll", "L")):
        out[nm] = _align(key, fr, c, f"c7 {nm}")
    y = key["y"].to_numpy(float)
    if not np.allclose(_align(key, fr, "y", "c7 y"), y, rtol=1e-12):
        raise SystemExit("y C7 ≠ y единицы")
    return key, out


def other(name: str, col: str, key: pd.DataFrame) -> np.ndarray:
    """ln F ряда другой единицы (другой горизонт), выпущенного в тот же день d: соединение по (date, ticker), не по t⁺."""
    u = unit(name)
    d = u["key"][["date", "ticker"]].copy()
    d["v"] = C.as_ln(u["series"][col])
    return _align(key, d, "v", f"{name}:{col}")


def corr_u(key, y, series: dict) -> pd.DataFrame:
    """Корреляции ошибок u = ln y − ln F (пул строк, после вычета среднего бумаги)."""
    tk = key["ticker"].to_numpy()
    U = {}
    for k, v in series.items():
        u = np.log(y) - v
        U[k] = u - pd.Series(u).groupby(tk).transform("mean").to_numpy()
    return pd.DataFrame(U).corr().round(4)


HEAD, fmt = C.HEAD, C.fmt
