"""Известный ответ: тот же код с границей обучения 31.12.2017 обязан воспроизвести круг 3.

(1) Ряд валидации 2018 вида P (`nh/t19e/VAL18_CHLENY.parquet`, G после КЛ1 и среза PIT внутри 2018, `chain.val_frame`) — по зёрнам, допуск 1e-12 по |Δ ln G|.
(2) Строки 2019 года: сырой прогноз f, после КЛ1 `F` и `G` против `T19_P.parquet` (читаются только столбцы seed, date, ticker, f, F, G — цели не читаются), тот же допуск.
Цели 2019 года нигде не используются; потерь 2019 года нет.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nh5 import fit
from models_v2.gl3v.lgbm_nht import chain
from models_v2.gl3v.lgbm_nht6 import data, run, spec


def _cmp(mine: pd.DataFrame, ref: pd.DataFrame, pairs: list) -> dict:
    """Ключи (date, ticker) и max |Δ ln| по парам столбцов (мои, эталон)."""
    m = mine.merge(ref, on=["date", "ticker"], how="outer", suffixes=("", "_r"), indicator=True, validate="one_to_one")
    keys = bool((m["_merge"] == "both").all()) and len(mine) == len(ref)
    if not keys:
        return {"keys_equal": False, "max": float("nan"), "rows": [int(len(mine)), int(len(ref))]}
    mx = {a: float(np.max(np.abs(np.log(m[a].to_numpy(float)) - np.log(m[b].to_numpy(float))))) for a, b in pairs}
    return {"keys_equal": True, "max": max(mx.values()), "by_col": mx, "rows": int(len(m))}


def val18(D: data.Data, mods: dict, design: fit.Design, path: Path | None = None) -> dict:
    """Модель «по 2017» → прогноз 2018 → пул и ряд валидации цепочки (`chain`) → G против VAL18_CHLENY (вид P)."""
    ref = pd.read_parquet(path or spec.VAL18)
    out = {}
    for s in sorted(mods):
        pool = chain.pool_of(run.rows_of_year(D, design, mods[s], spec.VAL_YEAR))
        mine = chain.val_frame(pool, D.anchors)[["date", "ticker", "G"]]
        r = ref[(ref["view"] == spec.VID) & (ref["seed"] == s)][["date", "ticker", "G"]]
        out[s] = _cmp(mine, r.rename(columns={"G": "G_r"}), [("G", "G_r")])
    return out


def t19_rows(frames: list, path: Path | None = None) -> dict:
    """Кадры 2019 года (граница 2017) против T19_P.parquet: f, F (КЛ1), G; без целей."""
    ref = pd.read_parquet(path or spec.FROZEN_PQ, columns=["seed", "date", "ticker", "f", "F", "G"])
    out = {}
    for s, fr in zip(sorted(spec.SEEDS), frames):
        r = ref[ref["seed"] == s].drop(columns="seed").rename(columns={"f": "f_r", "F": "F_r", "G": "G_r"})
        out[s] = _cmp(fr[["date", "ticker", "f", "F_kl1", "G"]], r, [("f", "f_r"), ("F_kl1", "F_r"), ("G", "G_r")])
    return out


def ok(res: dict) -> bool:
    return all(v["keys_equal"] and v["max"] <= spec.TOL for v in res.values())
