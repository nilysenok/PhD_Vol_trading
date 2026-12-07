"""Формы `D`, `P`, `P+S`, `D+S` на dev: слой на кадрах базы, K1 заново (h22), оценка М17 (потеря строки — среднее по кадрам зёрен, как у версий)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.lgbm_h5a import score
from models_v2.gl3v.lgbm_nhs import layer, source, spec


def k1(F: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """Слой K1 действующего кода (`lgbm_h22k.layer.apply`): F′ = F + g² в уровнях, строки без поправки — F побитно."""
    from models_v2.gl3v.lgbm_h22k import layer as K
    return K.apply(F, g2)


def slay(base: source.Base, frozen: bool = False) -> tuple:
    """(кадры после S, веса по кадрам): слой на каждом кадре зерна отдельно."""
    frames, ws = [], []
    for f in base.frames:
        F2, w = layer.apply(f["date"], f["tp"], f["rv"], f["F"], f["f"], frozen)
        frames.append(f.assign(F=F2))
        ws.append(w)
    return frames, ws


def with_k1(frames: list, g2: np.ndarray) -> list:
    return [f.assign(F=k1(f["F"].to_numpy(float), g2)) for f in frames]


def variants(h: int, ctx=None) -> dict:
    """{ключ: {форма: (кадры, веса или None)}}; ключи: '1', '5', '22' (без сигнала), '22k' (с сигналом, K1 после S)."""
    D, P = source.dev_base(h, "D", ctx), source.dev_base(h, "P", ctx)
    sd, sp = slay(D), slay(P)
    parts = {"D": (D.frames, None), "P": (P.frames, None), "PS": (sp[0], sp[1]), "DS": (sd[0], sd[1])}
    if h != 22:
        return {str(h): parts}
    g2 = D.g2
    return {"22": parts, "22k": {k: (with_k1(fr, g2), w) for k, (fr, w) in parts.items()}}


def table_of(frames: list) -> pd.DataFrame:
    return score.table(frames, "F")


def per_ticker(L: pd.DataFrame) -> pd.Series:
    return m17.per_ticker(L, ["a"], sorted(set(L["year"])))["a"]


def mean_w_by_year(frames: list, ws: list | None) -> dict:
    """Средний вес по годам: среднее по различным датам года, затем по зёрнам."""
    if ws is None:
        return {y: float("nan") for y in spec.YEARS}
    out = {}
    for y in spec.YEARS:
        v = []
        for f, w in zip(frames, ws):
            d = pd.DataFrame({"d": f["date"].to_numpy(), "w": w})
            v.append(d[d["d"].dt.year == y].groupby("d")["w"].first().mean())
        out[y] = float(np.mean(v))
    return out
