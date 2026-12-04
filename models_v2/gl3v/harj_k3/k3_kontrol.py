"""HARJ-K3: контроль воспроизведения (карточка круга 3, раздел 6, T6; задание): движок в режиме «пул, k = 2, исключение дефектных пар круга 2» воспроизводит готовые ряды круга 2
`LS2.h{1,5}.1b` (корень, 1 скачок = S3k1) и `.1a` (уровни, 1 скачок = S3u1) до 1e-9. Панель — с заполнением медианой, как у рядов проекта. Это не ступень и не пара реестра: чисел круга 3 не даёт."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_k2 import spec as S2

from . import k3_dvizhok as D, k3_spec as S

PAIRS = (("S3k1", "1b"), ("S3u1", "1a"))
TOL = 1e-9


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Ключи (бумага, дата), факт rv и t⁺ совпадают, и максимальное относительное расхождение f."""
    a = a.sort_values(["ticker", "date"]).reset_index(drop=True)
    b = b.assign(date=pd.to_datetime(b["date"])).sort_values(["ticker", "date"]).reset_index(drop=True)
    keys = len(a) == len(b) and (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all() and (a["date"].to_numpy() == b["date"].to_numpy()).all()
    if not keys:
        return {"ok": False, "n": [len(a), len(b)], "max_rel_f": float("nan")}
    rel = float(np.max(np.abs(a["f"].to_numpy() / b["f"].to_numpy() - 1.0)))
    same = bool(np.allclose(a["rv"], b["rv"], rtol=1e-12, atol=0) and (pd.to_datetime(a["tp"]).to_numpy() == pd.to_datetime(b["tp"]).to_numpy()).all())
    return {"ok": bool(rel <= TOL and same), "n": [len(a), len(b)], "max_rel_f": rel, "rv_tp_equal": same}


def run(h: int, window: str) -> dict:
    out = {}
    for n, n2 in PAIRS:
        p = D.load_panel(window, "median")
        fr, _ = D.forecast(p, S.BY_N[n], h, window, mode="pool", k_anchor=2, excl=True)
        ref = pd.read_parquet(S2.series_path(h, n2, window))
        out[f"{n}~LS2.h{h}.{n2}.{window}"] = compare(fr[fr["date"].dt.year.isin(S.DEV_YEARS if window == "dev" else S.FULL_YEARS)], ref[ref["date"].dt.year.isin(S.DEV_YEARS if window == "dev" else S.FULL_YEARS)])
    return out
