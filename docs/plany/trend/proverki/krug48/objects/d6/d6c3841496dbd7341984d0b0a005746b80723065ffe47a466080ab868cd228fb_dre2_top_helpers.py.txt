"""E5T / лист E4b: сохранённые ряды и склады архива (только чтение) для `tests/test_dre2_top*.py`; тестов здесь нет."""
import functools

import numpy as np
import pandas as pd

import dre2_helpers  # noqa: F401  (torch первым, № 152)
from models_v2.s17.fwd_src import Src
from models_v2.s18 import wdr_data as WDD
from models_v2.s18 import wdr_walk as WDW  # noqa: F401
from models_v2.s18 import wf_data as WFD
from models_v2.s18 import wk_data as WKD
from models_v2.s19 import dre2_top as TOP

H = WFD.ROOT / "data/regen/harj_struct"
CUT = pd.Timestamp("2026-11-10")


@functools.lru_cache(None)
def saved():
    rd = lambda p: pd.read_parquet(H / p)  # noqa: E731
    return dict(rck=pd.read_parquet(WFD.RCK), wa1=rd("W1/A/W1-A1.parquet"), w8=rd("W8/U/W8-U1.parquet"), w9=rd("W9/X/W9-U1n.parquet"), dre=rd("W15/DR/W15-DRe.parquet"), drr=rd("W15/DR/W15-DRr.parquet"))


@functools.lru_cache(None)
def stores():
    """Архивные склады (K, wdr) и построенные из баров (arch=None) на срезе 2026-11-10."""
    src = Src()
    ka, wa = WKD.load(WKD.OUT), WDD.load(WDD.OUT)
    return dict(ka=ka, wa=wa, k=TOP.k_store_at(CUT, src, WKD.k1_by_target()), w=TOP.wdr_store_at(CUT, src), src=src)


def arr_equal(a, b, keys):
    for k in keys:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if k == "dates":
            x, y = pd.DatetimeIndex(a[k]).to_numpy("datetime64[ns]"), pd.DatetimeIndex(b[k]).to_numpy("datetime64[ns]")
        if np.ascontiguousarray(x).tobytes() != np.ascontiguousarray(y).tobytes():
            return False
    return True


def cut_arch(arch, n_drop):
    """Архив без последних n_drop сессий (новые сессии — через build_prep)."""
    return {k: (pd.DatetimeIndex(v)[:-n_drop] if k == "dates" else np.asarray(v)[:-n_drop]) for k, v in arch.items() if k in WDD.ARR or k in WKD.ARR}
