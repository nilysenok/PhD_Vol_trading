"""Конвейер версии `.K` на окне: кадр и среда — `frame.build` (свой календарь), базовый ряд — `lgbm_h22g.run.series_of`, слой K1 — `lgbm_h22k.pipeline.k1_inputs` / `layer.apply`.

Один код для dev и full и для обоих календарей. Кроме рядов возвращает дату цели по календарю на d (`tcal`) и по панели бумаги (`tp`) — для сверки и результата ворот.
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.lgbm_h22f import frame as F
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22k import layer, pipeline as PK
from models_v2.gl3v.lgbm_h22m import frame
from models_v2.gl3v.lgbm_h22m import window as W


def build(root, win, cand: W.Cand, cal: str, log: list | None = None, P=None, F3=None, cal_file=W.CAL_PIT) -> dict:
    """{e, P, S (базовые ряды), k (входы K1 или None), f (финальный ряд версии), g2, tcal (дата цели по календарю на d, NaT — нет), tcat (категория), tp (по панели)}."""
    P = F.read_panel(root, win, log) if P is None else P
    e = frame.build(root, win, cand, cal, log, P, F3, cal_file)
    S = run.series_of(cand.base, e)
    tcal = layer.target_rows(e.days, e.dates_u, e.codes)
    k = PK.k1_inputs(root, win, e, P, log) if cand.k1 else None
    f = layer.apply(S[cand.base.final], k["g2"]) if cand.k1 else S[cand.base.final]
    if k is not None and not np.array_equal(k["tp"], tcal, equal_nan=True):
        raise SystemExit("отказ: дата цели слоя K1 не равна дате цели календаря")
    return {"e": e, "P": P, "S": S, "k": k, "f": f, "g2": None if k is None else k["g2"], "tcal": tcal, "tcat": e.tcat[e.codes], "tp": e.D["tp"].to_numpy("datetime64[ns]")}
