"""INV_P22, общий загрузчик (arhitektor, только чтение): единица dev `T4C8H{h}.unit_h{h}_O.pkl` -> ctx как у `t4c8.run.ctx_of`.
Full-файлы не читаются; даты кадра dev ≤ 2021-12-31 (проверяется). Ничего не пишет."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))
T4 = ROOT / "data/regen/gl3v/T4"

from models_v2.gl3v.common.proc_r_loss import ell as QLIKE  # noqa: E402
from models_v2.gl3v.t4c8.run import ctx_of  # noqa: E402


def unit(h: int) -> dict:
    u = pickle.load(open(T4 / f"T4C8H{h}.unit_h{h}_O.pkl", "rb"))["u"]
    k = u["key"]
    if pd.to_datetime(k["date"]).max() >= pd.Timestamp("2022-01-01") or pd.to_datetime(k["tp"]).max() >= pd.Timestamp("2022-01-01"):
        raise SystemExit("кадр выходит за dev")
    return u


def ctx(u: dict) -> dict:
    return ctx_of(u["h"], u["key"].reset_index(drop=True), u["col"], u["series"]["C1k"])


def m17(c, lnf, mask=None) -> float:
    q = QLIKE(c["y"], lnf)
    tk = c["tk"]
    m = np.ones(len(q), bool) if mask is None else mask
    return float(np.mean([q[m & (tk == t)].mean() for t in np.unique(tk[m])]))
