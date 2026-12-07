"""Равновесная смесь членов в логарифмах (зерно к зерну) и слой `S` над смесью. Чистые функции над кадрами, файлов не читают.

Кадр члена после слоёв: date, ticker, rv, tp, G (КЛ1 → срез). Смесь: ln F = среднее ln G по членам; один член — его G побитно (без exp(ln)).
Слой `S` — `lgbm_nhs.layer.apply` (вес по закрытым парам кадра: цель ≤ d; меньше 60 пар — 0); прогноз HAR-J — столбец `hj` (опора строки).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nhs import layer
from models_v2.gl3v.lgbm_nht import chain
from models_v2.gl3v.lgbm_nht5 import spec

KEYS = ["date", "ticker"]


class MixError(RuntimeError):
    """Члены смеси не совпадают по строкам, либо у строки нет опоры для слоя `S`."""


def check_aligned(frames: list) -> None:
    """Все члены — одни и те же строки (дата, бумага, цель, дата цели) в одном порядке."""
    a = frames[0]
    for f in frames[1:]:
        same = len(f) == len(a) and all(np.array_equal(f[c].to_numpy(), a[c].to_numpy()) for c in ("date", "ticker", "tp")) and np.array_equal(f["rv"].to_numpy(float), a["rv"].to_numpy(float), equal_nan=True)
        if not same:
            raise MixError("строки членов смеси не совпадают")


def mix_ln(frames: list, col: str = "G") -> np.ndarray:
    """Равновесная смесь в ln; один член — его столбец без изменений."""
    check_aligned(frames)
    if len(frames) == 1:
        return frames[0][col].to_numpy(float).copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.exp(np.mean([np.log(f[col].to_numpy(float)) for f in frames], axis=0))


def hj_of(m: pd.DataFrame) -> pd.DataFrame:
    """ticker, date, hj — прогноз HAR-J (опора) строк пар; столбец f опоры."""
    return m.loc[m["f"].notna(), ["ticker", "date", "f"]].rename(columns={"f": "hj"})


def add_hj(frame: pd.DataFrame, hj: pd.DataFrame) -> pd.DataFrame:
    out = frame.merge(hj, on=KEYS, how="left", validate="many_to_one")
    if len(out) != len(frame) or not np.isfinite(out["hj"].to_numpy(float)).all():
        raise MixError("у строки смеси нет опоры (hj) для слоя S")
    return out


def candidate_frame(c: spec.Cand, per_member: dict, seed_i: int, hj: pd.DataFrame, frozen: bool = False) -> pd.DataFrame:
    """Кадр кандидата для зерна seed_i: date, ticker, rv, tp, G (смесь или смесь после `S`) и w (0 без `S`). per_member[имя] — список кадров по зёрнам."""
    fr = [per_member[m][seed_i] for m in c.members]
    G = mix_ln(fr)
    base = fr[0][["date", "ticker", "rv", "tp"]].assign(G=G, w=0.0)
    if not c.s:
        return base
    z = add_hj(base, hj)
    Gs, w = layer.apply(z["date"], z["tp"], z["rv"], z["G"], z["hj"], frozen)
    return base.assign(G=Gs, w=w)


def candidate_frames(c: spec.Cand, per_member: dict, hj: pd.DataFrame, frozen: bool = False) -> list:
    return [candidate_frame(c, per_member, i, hj, frozen) for i in range(len(per_member[c.members[0]]))]


def m17(frames: list) -> float:
    """М17 по кадрам зёрен (столбец G): потеря строки — среднее по зёрнам, как у версии (`lgbm_nht.chain.m17`)."""
    return chain.m17(frames, "G")
