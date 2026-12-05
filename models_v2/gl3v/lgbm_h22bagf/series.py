"""Среда слоёв окна и финальный ряд версии по членам. Среда, календарь PIT и слой K1 — конвейер `lgbm_h22m.pipeline` версии `.K` (его же код у действующих ворот; dev и full — одна функция);
ряд BAG = ½ ln F3 + ½ ln MON под слоями срез → пол → потолок → календарь (`lgbm_h22bag.score.ensemble`); BAGK1 = слой K1 поверх (`lgbm_h22k.layer.apply`), как в `lgbm_h22bag.outputs.compute`.
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.lgbm_h22bag import define as DF, score as SC
from models_v2.gl3v.lgbm_h22bagf import window as W
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_h22m import pipeline, window as WM


def world(root, win, cand: W.Cand, cal_file, log: list | None = None) -> dict:
    """Результат `pipeline.build` версии `.K` кандидата на окне (dev | full): e (кадр D и среда слоёв), S (база ENS.K), f (ряд `.K`), g2 (K1), tcal, tp."""
    return pipeline.build(root, WM.DEV if win == "dev" else WM.FULL, WM.CANDS[cand.k_name], "pit", log, cal_file=cal_file)


def final(o: dict, mem: dict, k1: bool) -> tuple:
    """(ряд версии, {зерно: ряд зерна}) по членам `mem` (`members.member_dict` или файл членов)."""
    e, g2 = o["e"], o["g2"]

    def one(f3: np.ndarray, mon: np.ndarray) -> np.ndarray:
        f = SC.ensemble(e, f3, mon)
        return layer.apply(f, g2) if k1 else f

    return one(mem["f3"], mem["mon"]), {s: one(mem[f"f3_s{s}"], mem[f"mon_s{s}"]) for s in DF.SEEDS}


def k_refs(o: dict, k1: bool) -> dict:
    """М17 full по годам версий `.K`, посчитанных тем же конвейером (справочно): ENS.K и (для K1) ENSK1.K."""
    D, refs = o["e"].D, {"H22-11.ENS.K": o["S"]["ENS"]}
    if k1:
        refs["H22-18.ENSK1.K"] = o["f"]
    return {n: {str(y): run.m17_of(D, f, (y,)) for y in run.YEARS_FULL} | {"all": run.m17_of(D, f)} for n, f in refs.items()}
