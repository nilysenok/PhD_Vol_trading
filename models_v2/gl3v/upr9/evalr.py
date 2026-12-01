"""UPR9: ссылки (текущая простая = победитель UPR8 по (134); точная по (126) = рекомендованная версия клетки), сравнение и правило принятия.

Правило — то же, что в UPR8 (`upr8.evalr`): (42) против текущей простой И против точной; бумаг ≥ 14 из 17 и лет ≥ 4 из 5 с потерей ≤ 1,0 % против текущей простой; кризис 2020-02…04 ≤ 1,0 %;
реальное сокращение ≥ 10 % по одной мере, рост других ≤ 2 %. Отличие от UPR8 — только подписи («база» → «текущая простая») и столбец DM p на dev (значимость различия, справочно, решения не определяет).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from models_v2.gl3v.stat import core
from models_v2.gl3v.t2s4 import sel
from models_v2.gl3v.upr8 import evalr as E8, spec as S8

from . import spec as S

kl_of_cand, meta_complexity, cut_pct, real_cut = E8.kl_of_cand, E8.meta_complexity, E8.cut_pct, E8.real_cut


def upr8_step(cell: str) -> dict:
    """Шаг-победитель UPR8 клетки (текущая простая): запись из `decisions_<CELL>.json` UPR8."""
    d = json.loads((S8.DOCS / f"decisions_{cell}.json").read_text())
    if d["winner"] != S.BASE_ID[cell]:
        raise SystemExit(f"победитель UPR8 {cell} = {d['winner']}, ожидалась {S.BASE_ID[cell]}")
    return next(s for s in d["steps"] if s["id"] == d["winner"])


def refs(cell: str) -> dict:
    """имя -> (файлы dev по зёрнам, файлы full по зёрнам, КЛ, метка). КЛ текущей простой — выбрана на её собственном ряде в UPR8 (37)."""
    st = upr8_step(cell)
    dev = [[p] for p in S.base_series_paths(cell, "dev")]
    full = [[a, b] for a, b in zip(S.base_series_paths(cell, "dev"), S.base_series_paths(cell, "add"))]
    return {"base": (dev, full, st["kl"], S.BASE_ID[cell]), "exact": E8.REFS[cell]["rec"]}


def ref_files(cell: str) -> list:
    return sorted({str(p) for v in refs(cell).values() for part in (v[0], v[1]) for fs in part for p in fs})


def ref_frames(cell: str, name: str, window: str = "dev") -> list:
    dev, full, kl, label = refs(cell)[name]
    h = S.cell_h(cell)
    return sel.final_frames(sel.raw_frames(dev if window == "dev" else full, h), kl, label, h)


def compare(fin: list, ref: list, h: int) -> dict:
    """(42), устойчивость, кризис (`upr8.evalr.compare`) + односторонний DM p на dev (кандидат лучше; справочно)."""
    r = E8.compare(fin, ref, h)
    L = core.pair_losses(fin, ref, h, "dev")
    r["dm_p1"] = float(core.dm_m17([], [], h, "dev", L=L)["p1"])
    return r


NAMES = (("(42) против база", "(42) против текущей простой"), ("(42) против точная", "(42) против точной"))


def verdict(cmp_base: dict, cmp_exact: dict | None, cuts: dict) -> dict:
    v = E8.verdict(cmp_base, cmp_exact, cuts)
    why = []
    for w in v["why"]:
        for a, b in NAMES:
            w = w.replace(a, b)
        why.append(w)
    return {"accepted": v["accepted"], "why": why}


def ref_cx(meta_paths: list, features: float) -> dict:
    """Меры сложности ряда прежнего цикла по его мета (в мета нет числа входов — берётся у базы, вход тот же)."""
    ms = json.loads(Path(meta_paths[0]).read_text())["models"]
    return {"leaves": float(np.mean([m["leaves"] for m in ms])), "trees": float(np.mean([m["trees"] for m in ms])), "features": float(features), "n_models": len(ms),
            "fit_sec": float(np.median([m["fit_sec"] for m in ms])), "pred_sec": float(np.median([m["pred_sec_sber"] for m in ms if "pred_sec_sber" in m]))}
