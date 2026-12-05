"""Счёт В21-CLOCK на dev: ряды ступеней листа и устойчивой базы `H22-63` под слоями (`lgbm_h22s.score.stage_block` — полный набор строк, A8, 8 одиночных, правило (а)–(ж) к BAG8; импорт),
контроли C80 / C81 (полный набор строк, 3 зёрна), эффект к `H22-63` и к `H22-80`, проверка «контроль < ½ эффекта». Только dev.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB, score as SB
from models_v2.gl3v.lgbm_h22c import verd as W
from models_v2.gl3v.lgbm_h22k.clock import define as D, store as ST
from models_v2.gl3v.lgbm_h22n import ens
from models_v2.gl3v.lgbm_h22s import score as SC0

REF = "H22-63"  # устойчивая база: только 23 собственных признака (ряды `data/regen/gl3v_lgbm/h22s/`)
SOFT = SC0.RANGE_BAG16  # мягкая читка (е): размах < 0,0315


class Both:
    """Матрицы для таблиц: `H22-63` — из листа В18-STAC (`lgbm_h22s.store.Mats`), остальные — листа."""

    def __init__(self, mine, ref):
        self.mine, self.ref = mine, ref

    def get(self, st: str) -> tuple:
        return self.ref.get(st) if st == REF else self.mine.get(st)


def build(root, mats, mats0, stages: list, controls: list) -> dict:
    """{w, bag1, bag8, blocks (REF и ready), controls, ready, mats, root}: известные базы, блоки ступеней, ряды контролей."""
    w = SB.build_world(root)
    keys, cb = SB.Keys(mats0.get(REF)[0], w["D"]), {}
    bag1 = SB.singles(root, w, keys, cb)
    SB.bag_series(root, w, keys, cb, "BAG8", range(1, 9), True)
    SB.bag_series(root, w, keys, cb, "BAG", range(1, DB.B + 1), True)
    by = {Y: SB.year_m17(w["D"], w["S"]["ENS.ALL"], Y) for Y in SC0.YEARS}
    bag8 = bag1[bag1["b"] <= 8]
    rng8 = float(bag8["M17_dev"].max() - bag8["M17_dev"].min())
    c0, c1 = SC0.Ctx(root, mats0, keys), SC0.Ctx(root, mats, keys, ST.OUT)
    c1.code = ST.code_sha()
    blocks = {REF: SC0.stage_block(w, c0, REF, by, rng8)}
    for st in stages:
        blocks[st] = SC0.stage_block(w, c1, st, by, rng8)
        if all(blocks[st]["rule"].values()):
            blocks[st]["k1"] = SC0.k1_row(w, st)
    for ct in controls:
        SC0.stage_series(w, c1, ct, "FULL", [0], True)
    return {"w": w, "bag1": bag1, "bag8": bag8, "blocks": blocks, "controls": controls, "ready": [REF] + stages, "mats": Both(mats, mats0), "root": root}


def eff(w: dict, base: str, cand: str) -> dict:
    """Эффект ряда cand к ряду base (плюс — cand лучше): R2-метрики и эффект без 2020 года / без 2020-02…04."""
    D_, S, e = w["D"], w["S"], w["e"]
    m, mk = W.met(D_, S, base, cand), ens.masks(D_)
    return {"M17_база": m["m17_base"], "M17_ряд": m["m17_cand"], "эффект_%": m["gain_pct"], "без_2020_%": e.sub_eff(S[cand], S[base], mk["no2020"]), "без_2020-02…04_%": e.sub_eff(S[cand], S[base], mk["no2004"]),
            "лет_лучше": m["years_better"], "худший_год_%": m["worst_year_pct"], "бумаг_лучше": m["tickers_better"], "p_DM": m["dm_nw_p1"], **{f"зерно_{s}_%": g for s, g in zip(DB.SEEDS, m["seed_gains"])}}


def ctrl_ok(effect: float, control: float) -> str:
    """Контроль проходит, если его эффект меньше половины эффекта ступени; эффект ≤ 0 — «не применимо»."""
    return "не применимо (эффект ≤ 0)" if effect <= 0 else ("да" if control < effect / 2 else "нет")


def vs_rows(R: dict) -> pd.DataFrame:
    """Эффект ступеней и контролей к `H22-63` (и к `H22-80`): A8 против A8, полный против полного; контроли — полный против полного; проверка контролей."""
    w, rows, got = R["w"], [], R["blocks"]
    S = w["S"]

    def add(name: str, base: str, cand: str, kind: str) -> dict:
        r = {"ряд": name, "база": base.split(".")[0], "сравнение": kind, **eff(w, base, cand)}
        rows.append(r)
        return r
    full: dict = {}
    for st in R["ready"]:
        if st != REF:
            add(st, f"{REF}.A8.ALL", f"{st}.A8.ALL", "A8 против A8")
            full[st] = add(st, f"{REF}.FULL.ALL", f"{st}.FULL.ALL", "полный против полного")
    ctl = {ct: add(ct, f"{REF}.FULL.ALL", f"{ct}.FULL.ALL", "контроль: полный против полного") for ct in R["controls"] if f"{ct}.FULL.ALL" in S}
    if "H22-80" in got and "H22-81" in got:
        full["81_к_80"] = add("H22-81", "H22-80.FULL.ALL", "H22-81.FULL.ALL", "полный против полного H22-80")
        add("H22-81", "H22-80.A8.ALL", "H22-81.A8.ALL", "A8 против A8 H22-80")
        if "C81" in ctl:
            ctl["C81_к_80"] = add("C81", "H22-80.FULL.ALL", "C81.FULL.ALL", "контроль: полный против полного H22-80")
    for k, st, base in (("C80", "H22-80", "к H22-63"), ("C81", "H22-81", "к H22-63"), ("C81_к_80", "81_к_80", "к H22-80")):
        if k in ctl and st in full:
            rows.append({"ряд": f"проверка {k}", "база": base, "сравнение": "контроль < ½ эффекта", "эффект_%": full[st]["эффект_%"], "M17_ряд": ctl[k]["эффект_%"], "M17_база": ctrl_ok(full[st]["эффект_%"], ctl[k]["эффект_%"])})
    return pd.DataFrame(rows)


def rule_soft(b: dict) -> bool:
    """(е) в мягкой читке: размах 8 одиночных < 0,0315."""
    return bool(b["range"] < SOFT)
