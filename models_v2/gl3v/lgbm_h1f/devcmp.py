"""Побитная сверка рядов шагов ≤ 2021 с проверенными dev-рядами листов H1A / H1B (`data/regen/gl3v_lgbm/h1a`, `h1b`), без их правки.

Части: chain («+ признаки», K1p), tr_raw (TR без поправки), tr_es (ES-прогнозы TR), tr_k1p (TR с K1p), ens (ансамбль ½ + ½). Каждая — {зерно: кадр}.
Проход full содержит и строки 2022+: для сверки берутся только строки dev-окна (`dev_keys`: t⁺ ≤ 31.12.2021, RV > 0, год ≥ 2017), ES-прогнозы — шагов ≤ 2021.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.lgbm_h1a import metrics
from models_v2.gl3v.lgbm_h1a import report as rep
from models_v2.gl3v.lgbm_h1b import tables
from models_v2.gl3v.lgbm_h1f import pipe, spec

PARTS = ("chain", "tr_raw", "tr_es", "tr_k1p", "ens")


def saved_dev(c: spec.Cand) -> dict:
    """Записанные dev-ряды кандидата (только чтение): цепочка H1A, TR H1B; K1p и ансамбль — теми же функциями (`calib.final`, `tables.ensemble`)."""
    raw, es = tables.load_tr(c.tr)
    d = {"chain": rep.load(c.chain), "tr_raw": dict(zip(spec.SEEDS, raw)), "tr_es": dict(zip(spec.SEEDS, es))}
    d.update(pipe.combine(d["chain"], d["tr_raw"], d["tr_es"]))
    return d


def dev_keys(pr: pd.DataFrame) -> pd.MultiIndex:
    """Ключи (date, ticker) dev-пар: t⁺ ≤ 31.12.2021, RV > 0, год даты ≥ 2017 (как `common.m17_extra.strict_keys`)."""
    p = pr[(pr["y"] > 0) & (pr["date"].dt.year >= 2017) & (pr["tp"] <= spec.DEV_CUT)]
    return pd.MultiIndex.from_frame(p[["date", "ticker"]])


def _restrict(df: pd.DataFrame, keys: pd.MultiIndex, part: str) -> pd.DataFrame:
    if part == "tr_es":  # ES-блок шага Y — год Y−1 (для 2017 — 2016, вне окна оценки): берутся целиком ES-блоки шагов ≤ 2021
        return df[(df["step"] <= spec.STEPS_DEV[-1]).to_numpy()]
    return df[pd.MultiIndex.from_frame(df[["date", "ticker"]]).isin(keys)]


def diff(mine: dict, saved: dict, keys: pd.MultiIndex | None = None) -> dict:
    """max |Δ ln f| по частям; `keys` — оставить в ряду проверяемого только dev-окно. ok — ключи равны и значения побитно."""
    parts, keys_equal, bitwise = {}, True, True
    for part in PARTS:
        col, sk = ("f_es", ["ticker", "date", "step"]) if part == "tr_es" else ("f", ["ticker", "date"])
        worst = 0.0
        for s in saved[part]:
            a, b = mine[part][s], saved[part][s]
            a = (_restrict(a, keys, part) if keys is not None else a).sort_values(sk).reset_index(drop=True)
            b = b.sort_values(sk).reset_index(drop=True)
            if len(a) != len(b) or not all(np.array_equal(a[k].to_numpy(), b[k].to_numpy()) for k in sk):
                keys_equal = False
                continue
            av, bv = a[col].to_numpy(float), b[col].to_numpy(float)
            worst = max(worst, float(np.abs(np.log(av) - np.log(bv)).max()))
            bitwise &= bool(np.array_equal(av, bv))
        parts[part] = worst
    return {"parts": parts, "max_dln_f": max(parts.values()), "keys_equal": keys_equal, "bitwise": bitwise, "ok": keys_equal and bitwise}


def m17_dev_of(ens: dict) -> float:
    """М17 dev ансамбля (геометрическое среднее зёрен) — функции листа H1A (`metrics.geo`, `metrics.m17`)."""
    L = evalq.align({"c": metrics.geo(ens)})
    return metrics.m17(L, "c")
