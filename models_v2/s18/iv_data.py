"""S-IV, лист IV-DATA (`docs/otchety/harj_struct/S_IV_SPEC.md`, разд. 4, 9, 11): признаки φ1–φ4 пилота IV на 2198 датах окна D_M.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Только чтение сохранённых рядов; прогнозов, реестра, CHECKPOINT не пишет.
Признаки (все известны на d 18:40, одна строка на дату d, порядок дат = `rck.parquet`):
- φ1 = ln(F0_d / B_mix,d): F0 = `rck.F`, B_mix = M = √(K2·K3) из `x1_w3_core.load`;
- φ2 = π_d (`rck.pi`); φ3 = g_d (`w5g.gap`, 0/1); φ4 = ln(RV_d / (c_m + p_m + u_m)) по строке сессии d `cm_feat.load_feat`.
Публичное API:
- `FEATURES`, `RCK`, `W5G`: имена признаков и пути рядов.
- `load_tables() -> dict`: rck (d, F, pi), w5g (d, gap), feat (rv, c_m, p_m, u_m; индекс d), M (Series, индекс d). RV t⁺ не читается: колонка `rv` у `rck` и `w5g` не загружается (`x1_w3_core.load` читает её внутри для собственных сверок, значения здесь не берутся).
- `phi_tables(rck, w5g, feat, M) -> (d, Phi)`: d — DatetimeIndex длины n, Phi — n × 4; отказ (SystemExit) при несовпадении дат, дыре, нефинитном или недопустимом значении (с датой, без ffill, Д4).
- `phi_iv() -> (d, Phi)`: то же на сохранённых рядах (API для IV-SYN/IV-RUN и Г1).
- `f0() -> (d, F0)`: F0 = `rck.F` (без RV). `y_f0() -> (rv, F0)`: только для листа IV-RUN после регистрации.
Запуск: `python3 -W ignore -m models_v2.s18.iv_data [--check | --check-pit]` (проверки только читают; код — `iv_data_chk.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RCK = "data/regen/harj_struct/R/rck.parquet"
W5G = "data/regen/harj_x1/W5/w5g.parquet"
FEAT = "data/regen/harj_struct/CM/feat.parquet"
FEATURES = ("ln_F0_over_Bmix", "pi", "gap", "ln_RV_over_mem")


def load_tables() -> dict:
    from models_v2.s16 import x1_w3_core as C
    rck = pd.read_parquet(ROOT / RCK, columns=["d", "F", "pi"])
    w5g = pd.read_parquet(ROOT / W5G, columns=["d", "gap"])
    feat = pd.read_parquet(ROOT / FEAT, columns=["rv", "c_m", "p_m", "u_m"])
    x = C.load()
    return dict(rck=rck, w5g=w5g, feat=feat, M=pd.Series(x["M"].to_numpy(float), index=pd.DatetimeIndex(x["d"])))


def arrays(rck, w5g, feat, M) -> dict:
    """Выравнивание по датам rck без заполнения пропусков; нефинитность не проверяется (см. `phi_tables`)."""
    d = pd.DatetimeIndex(rck["d"])
    if not d.equals(pd.DatetimeIndex(w5g["d"])):
        raise SystemExit("w5g: даты не равны rck.d")
    if not d.equals(pd.DatetimeIndex(M.index)):
        raise SystemExit("B_mix: даты не равны rck.d")
    miss = d.difference(feat.index)
    if len(miss):
        raise SystemExit("feat: нет сессии d = %s (%d дат); ffill запрещён" % (miss[0].date(), len(miss)))
    f = feat.loc[d]
    return dict(d=d, F0=rck["F"].to_numpy(float), pi=rck["pi"].to_numpy(float), gap=w5g["gap"].to_numpy(float),
                M=M.to_numpy(float), rv=f["rv"].to_numpy(float),
                mem=(f["c_m"] + f["p_m"] + f["u_m"]).to_numpy(float))


def phi_from_arrays(a: dict) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack([np.log(a["F0"] / a["M"]), a["pi"], a["gap"], np.log(a["rv"] / a["mem"])])


def phi_tables(rck, w5g, feat, M) -> tuple:
    a = arrays(rck, w5g, feat, M)
    for k in ("F0", "M", "rv", "mem"):
        bad = ~(np.isfinite(a[k]) & (a[k] > 0))
        if bad.any():
            raise SystemExit("IV-DATA: %s не конечен или ≤ 0 на %s (%d дат)" % (k, a["d"][bad][0].date(), bad.sum()))
    phi = phi_from_arrays(a)
    bad = ~np.isfinite(phi).all(axis=1)
    if bad.any():
        raise SystemExit("IV-DATA: φ не конечен на %s (%d дат)" % (a["d"][bad][0].date(), bad.sum()))
    return a["d"], phi


def phi_iv() -> tuple:
    t = load_tables()
    return phi_tables(t["rck"], t["w5g"], t["feat"], t["M"])


def f0() -> tuple:
    r = pd.read_parquet(ROOT / RCK, columns=["d", "F"])
    return pd.DatetimeIndex(r["d"]), r["F"].to_numpy(float)


def y_f0() -> tuple:
    """(RV t⁺, F0) — только для IV-RUN после регистрации (разд. 11); в листе IV-DATA не вызывается."""
    r = pd.read_parquet(ROOT / RCK, columns=["rv", "F"])
    return r["rv"].to_numpy(float), r["F"].to_numpy(float)


if __name__ == "__main__":
    from models_v2.s18 import iv_data_chk
    sys.exit(iv_data_chk.main(sys.argv[1:]))
