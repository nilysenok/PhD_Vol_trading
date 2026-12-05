"""Счёт H22-96 / H22-97 на dev: ряды ступеней (полный набор строк, A8, одиночные b = 1…8) под слоями `lgbm_h22bag.score`, правило приёма (а)–(ж) — `lgbm_h22s.score` (импорт, не правятся).
Здесь: чтение рядов `lgbm_h22l.store`, справочные строки только к ENS.K (H22-63 в этом листе не нужна), число деревьев против действующих членов. Обе читки (е), порог «плохого» 2020 — из `lgbm_h22r.score`."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB, score as SB, store as BS
from models_v2.gl3v.lgbm_h22l import define as D, store as ST
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22r import score as SR
from models_v2.gl3v.lgbm_h22s import score as SS
from models_v2.gl3v.lgbm_irao import probe as P

e_reads, ens_bad_threshold = SR.e_reads, SR.ens_bad_threshold


class Ctx(SS.Ctx):
    """Чтение рядов `lgbm_h22l.store` (подкласс контекста STAC: меняется только `raw`)."""

    def __init__(self, root, mats: ST.Mats, keys: SB.Keys, out=ST.OUT):
        self.dsha, self.code, self.mats, self.keys, self.out, self.cache = panel.data_sha(root), ST.code_sha(), mats, keys, out, {}

    def raw(self, stage: str, member: str, seed: int, b: int) -> np.ndarray:
        k = (stage, member, seed, b)
        if k not in self.cache:
            msha = self.mats.get(stage)[4]
            self.cache[k] = np.concatenate([P.f_of(ST.load_raw(stage, member, Y, seed, b, self.dsha, msha, self.code, self.out)) for Y in self.keys.years])
        return self.cache[k]


def ref_rows(w: dict, stage: str, labels=(("усреднённая по 8", "A8"), ("полный набор строк", "FULL"))) -> pd.DataFrame:
    """Справочные строки ступени к ENS.K: метрики `SB.met_row`."""
    return pd.DataFrame([{"ступень": stage, "ряд": lab, "база": "ENS.K", **SB.met_row(w["D"], w["S"], "ENS.ALL", f"{stage}.{k}.ALL")} for lab, k in labels])


def trees_table(root, mats: ST.Mats, stages, out=ST.OUT) -> pd.DataFrame:
    """Число деревьев: среднее по (ступень, член, год) у кандидата против действующих (ряды H22-60 b = 1…8 тех же зёрен) — `n_trees` из метаданных."""
    dsha, code, bcode, rows = panel.data_sha(root), ST.code_sha(), BS.code_sha(), []
    for st in stages:
        msha = mats.get(st)[4]
        for m in D.MEMBERS:
            for Y in DB.YEARS:
                cand = [ST.load_meta(st, m, Y, s, b, dsha, msha, code, out)["n_trees"] for s in DB.SEEDS for b in D.BS]
                cur = [json.loads(BS.path_of(m, Y, s, b, BS.key_of(m, Y, s, b, dsha, bcode), "json").read_text())["n_trees"] for s in DB.SEEDS for b in range(1, 9)]
                rows.append({"ступень": st, "член": m, "год": Y, "деревьев_кандидат": float(np.mean(cand)), "деревьев_действующий_H22-60": float(np.mean(cur))})
    return pd.DataFrame(rows)
