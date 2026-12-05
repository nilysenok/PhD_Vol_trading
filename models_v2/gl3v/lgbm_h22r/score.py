"""Счёт H22-90 / H22-91 на dev: ряды ступеней (полный набор строк, A8, одиночные b = 1…8) под слоями `lgbm_h22bag.score`, правило приёма (а)–(ж) — функции `lgbm_h22s.score` (импорт, не правятся);
здесь меняется только чтение рядов (`lgbm_h22r.store`) и добавлены: справочные строки к ENS.K и H22-63, обе читки (е), сравнение числа деревьев с действующими членами. Только dev."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB, score as SB, store as BS
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22r import define as D, store as ST
from models_v2.gl3v.lgbm_h22s import score as SS
from models_v2.gl3v.lgbm_irao import probe as P

R_BAG16 = SS.RANGE_BAG16  # (е): 0,0315 — размах 16 одиночных BAG; размах первых 8 одиночных BAG считается из рядов


class Ctx(SS.Ctx):
    """Чтение рядов `lgbm_h22r.store` (подкласс контекста STAC: меняется только `raw`)."""

    def __init__(self, root, mats: ST.Mats, keys: SB.Keys, out=ST.OUT):
        self.dsha, self.code, self.mats, self.keys, self.out, self.cache = panel.data_sha(root), ST.code_sha(), mats, keys, out, {}

    def raw(self, stage: str, member: str, seed: int, b: int) -> np.ndarray:
        k = (stage, member, seed, b)
        if k not in self.cache:
            msha = self.mats.get(stage)[4]
            self.cache[k] = np.concatenate([P.f_of(ST.load_raw(stage, member, Y, seed, b, self.dsha, msha, self.code, self.out)) for Y in self.keys.years])
        return self.cache[k]


def e_reads(rng_cand: float, rng_bag8: float) -> dict:
    """(е) в обеих читках: размах 8 одиночных ступени строго меньше размаха первых 8 одиночных BAG (0,0103) и меньше 0,0315."""
    return {"е_читка_BAG8": bool(rng_cand < rng_bag8), "е_читка_0315": bool(rng_cand < R_BAG16)}


def ref_rows(w: dict, stage: str, ref63: str, labels=(("усреднённая по 8", "A8"), ("полный набор строк", "FULL"))) -> pd.DataFrame:
    """Справочные строки ступени к ENS.K и к H22-63 (A8): метрики `SB.met_row`; ref63 — имя ряда A8 ступени H22-63 в w['S']."""
    rows = []
    for lab, k in labels:
        for base, name in (("ENS.ALL", "ENS.K"), (ref63, "H22-63 A8")):
            rows.append({"ступень": stage, "ряд": lab, "база": name, **SB.met_row(w["D"], w["S"], base, f"{stage}.{k}.ALL")})
    return pd.DataFrame(rows)


def ref_full(w: dict, stage: str, ref63: str) -> pd.DataFrame:
    """Справочные строки ступени с неопределённой A8: только полный набор строк (если его прогноз конечен)."""
    from models_v2.gl3v.lgbm_h22r.undef import nonfinite
    return ref_rows(w, stage, ref63, (("полный набор строк", "FULL"),)) if nonfinite(w["S"][f"{stage}.FULL.ALL"]) == 0 else pd.DataFrame()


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


def ens_bad_threshold(base_y: dict) -> float:
    """Порог «плохого» режима 2020: М17 года 2020 хуже, чем у ENS.K (`base_y[2020]`), более чем на BAD %."""
    return base_y[2020] * (1 + SB.BAD_YEAR / 100)
