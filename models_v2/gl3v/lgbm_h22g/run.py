"""Ряды кандидатов над кадром окна — теми же функциями `lgbm_h22c` (`Env.s3`, `cap`, `cal`, `layers4`, `env.gmix`), что и на dev; М17, сверка с dev-рядами — `lgbm_h22f.run`.

H22-10.S4  : F3 → срез → пол (S3) → потолок (β PIT) → календарь (γ PIT).
H22-11.ENS : ½ ln F3 + ½ ln MON → срез → пол → потолок → календарь (γ PIT); все параметры PIT — заново на ансамбле.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22c.env import gmix
from models_v2.gl3v.lgbm_h22f import run as R
from models_v2.gl3v.lgbm_h22g import frame as Fr, window as W

m17_of, dev_diff, dev_rows, YEARS_DEV, YEARS_FULL = R.m17_of, R.dev_diff, R.dev_rows, R.YEARS_DEV, R.YEARS_FULL


def series_of(cand: W.Cand, e: Fr.FullEnv) -> dict:
    """{метка: ряд по строкам кадра}; финальный ряд — `cand.final`."""
    f3 = e.D["f3"].to_numpy()
    if cand.name == "H22-10.S4":
        s3 = e.s3(f3)
        cap = e.cap(s3)[0]
        return {"S3": s3, "CAP": cap, "S4": e.cal(cap)[0]}
    pre = gmix(f3, e.D["mon"].to_numpy(), W.ENS_W)
    s3 = e.s3(pre)
    return {"ENS.pre": pre, "ENS.S3": s3, "ENS": e.layers4(s3, W.USE_CAL)}


def passed(m17_full: float) -> bool:
    """Ворота цели: М17 full ≤ цели (ровно цель — пройдены)."""
    return bool(m17_full <= W.GOAL)


def compare_refs(paths: W.Paths, D: pd.DataFrame, S: dict, same_keys: bool) -> tuple:
    """По каждому проверенному dev-ряду кандидата: [(метка, строк, max |Δ ln F|, побитно)] и общий худший max."""
    out, worst = [], 0.0
    for label, _, _ in paths.cand.refs:
        ref = pd.read_parquet(paths.ref(label))
        mx, eq = dev_diff(D, S[label], ref, same_keys)
        out.append((label, len(ref), mx, eq))
        worst = max(worst, mx)
    return out, worst


def final_rows(paths: W.Paths, D: pd.DataFrame) -> np.ndarray:
    """Маска dev-части кадра по ключам проверенного ряда кандидата."""
    return dev_rows(D, pd.read_parquet(paths.final_ref))
