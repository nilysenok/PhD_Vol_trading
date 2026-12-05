"""Счёт версии на dev (t⁺ ≤ 2021-12-31) и на замороженном протоколе теста 2019; запись dev-ряда версии. Обучений нет.

Ряд (date, ticker, rv, tp) + по зёрнам: F_s* — GF175 с КЛ1 PIT, G_s* — версия, w_s* — вес среза. Ключи у всех зёрен одинаковы (кадры отсортированы по (date, ticker)).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5a import frames, layer, read, score, spec


def staged(fr_list: list, frozen: bool = False) -> list:
    """Кадры зёрен со столбцами G, w, npairs."""
    out = []
    for fr in fr_list:
        G, w, n = layer.slice_stage(fr, frozen=frozen)
        out.append(fr.assign(G=G, w=w, npairs=n))
    return out


def run(paths: spec.Paths, log: list) -> dict:
    """dev и тест 2019: кадры, М17 dev версии и базы, тест 2019 заморожен (версия и база)."""
    W = frames.dev_frames(paths, log)
    G = staged(W.frames)
    fz = staged(frames.t19_frames(paths, W.panel, W.anchors, log), frozen=True)
    T = [f[f["part"] == "test"].reset_index(drop=True) for f in fz]
    return {"world": W, "dev": G, "fz": fz, "m17_dev": score.m17_frames(G, "G"), "m17_dev_base": score.m17_frames(G, "F"),
            "t19": score.m17_frames(T, "G"), "t19_base": score.m17_frames(T, "F")}


def series_of(frames_g: list) -> pd.DataFrame:
    """Таблица ряда по зёрнам; ключи зёрен обязаны совпасть."""
    b = frames_g[0]
    out = b[["date", "ticker", "rv", "tp"]].copy()
    for s, f in zip(spec.SEEDS, frames_g):
        if not ((f["date"].to_numpy() == b["date"].to_numpy()).all() and (f["ticker"].to_numpy() == b["ticker"].to_numpy()).all()):
            raise read.Refusal("ключи зёрен различаются")
        out[f"F_s{s}"], out[f"G_s{s}"], out[f"w_s{s}"] = f["F"].to_numpy(float), f["G"].to_numpy(float), f["w"].to_numpy(float)
    return out.reset_index(drop=True)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def frames_of(S: pd.DataFrame) -> list:
    """Кадры зёрен (date, ticker, rv, tp, F, G, w) из таблицы ряда."""
    return [S[["date", "ticker", "rv", "tp"]].assign(F=S[f"F_s{s}"].to_numpy(), G=S[f"G_s{s}"].to_numpy(), w=S[f"w_s{s}"].to_numpy()) for s in spec.SEEDS]


def m17_of_series(S: pd.DataFrame) -> float:
    return score.m17_frames(frames_of(S), "G")


def lnmax(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.log(a) - np.log(b)))) if len(a) else 0.0
