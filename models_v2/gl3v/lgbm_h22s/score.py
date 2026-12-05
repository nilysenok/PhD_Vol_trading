"""Счёт H22-61…63 на dev: ряды ступеней (полный набор строк, усреднённая по 8, одиночные b = 1…8) под слоями `lgbm_h22bag.score` (импорт: среда слоёв, ENS.K, BAG), правило приёма (а)–(ж).

Базы: BAG8 = BAG на общих b = 1…8 (равное с равным, основная), BAG16 = H22-60.BAG (рядом), ENS.K (справочно). Только dev.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import verdict as V
from models_v2.gl3v.lgbm_h22bag import define as DB, score as SB
from models_v2.gl3v.lgbm_h22c import verd as W
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_h22n import ens, panel
from models_v2.gl3v.lgbm_h22s import store as ST
from models_v2.gl3v.lgbm_irao import probe as P

RANGE_BAG16 = 0.0315  # размах 16 одиночных BAG (Л-023); (е) сравнивается с меньшим из него и размаха первых 8 одиночных BAG
SEEDS, YEARS, BAD = DB.SEEDS, DB.YEARS, SB.BAD_YEAR


class Ctx:
    """Ключи рядов: sha панели, кода и матриц ступеней; кэш прочитанных рядов."""

    def __init__(self, root, mats: ST.Mats, keys: SB.Keys, out=ST.OUT):
        self.dsha, self.code, self.mats, self.keys, self.out, self.cache = panel.data_sha(root), ST.code_sha(), mats, keys, out, {}

    def raw(self, stage: str, member: str, seed: int, b: int) -> np.ndarray:
        """f модели (ступень, член, зерно, b) на строках теста всех шагов подряд."""
        k = (stage, member, seed, b)
        if k not in self.cache:
            msha = self.mats.get(stage)[4]
            self.cache[k] = np.concatenate([P.f_of(ST.load_raw(stage, member, Y, seed, b, self.dsha, msha, self.code, self.out)) for Y in self.keys.years])
        return self.cache[k]


def stage_series(w: dict, c: Ctx, stage: str, name: str, bs, seeds_too: bool = False) -> None:
    """S[stage.name.ALL] — ансамбль из членов, усреднённых по bs; при seeds_too — ещё S[stage.name.ALL.s]."""
    S, e, pos = w["S"], w["e"], c.keys.pos
    f, per = {}, {}
    for m in DB.MEMBERS:
        per[m] = {s: ens.geo([c.raw(stage, m, s, b)[pos] for b in bs]) for s in SEEDS}
        f[m] = ens.geo(list(per[m].values()))
    S[f"{stage}.{name}.ALL"] = SB.ensemble(e, f["F3"], f["MON"])
    if seeds_too:
        for s in SEEDS:
            S[f"{stage}.{name}.ALL.{s}"] = SB.ensemble(e, per["F3"][s], per["MON"][s])


def singles(w: dict, names: list, label: str, base_y: dict) -> pd.DataFrame:
    """Строки одиночных реализаций: М17 dev, по годам, эффект к ENS.K, «плохой» режим 2020 (М17 года хуже ENS.K более чем на 10 %). names — [(b, имя ряда)]."""
    D_, S, rows = w["D"], w["S"], []
    for b, nm in names:
        f = S[nm]
        r = {"ступень": label, "b": b, "M17_dev": ens.own_m17(D_, f), "эффект_к_ENSK_%": 100 * (1 - ens.own_m17(D_, f) / ens.own_m17(D_, S["ENS.ALL"]))}
        for Y in YEARS:
            r[f"M17_{Y}"] = SB.year_m17(D_, f, Y)
        r["плохо_2020"] = int(r["M17_2020"] > base_y[2020] * (1 + BAD / 100))
        rows.append(r)
    return pd.DataFrame(rows)


def rule(m: dict, range_cand: float, range_bag8: float, no2020: float) -> dict:
    """Правило приёма Л-023 (а)–(ж): (а)–(д) — `lgbm_h22a.verdict.conditions` к BAG8; (е) размах 8 одиночных ступени строго меньше размаха первых 8 одиночных BAG и 0,0315; (ж) плюс без 2020 года."""
    c = V.conditions(m)
    return {"а": bool(c["а"]), "б": bool(c["б"]), "в": bool(c["в"]), "г": bool(c["г"]), "д": bool(c["д"]), "е": bool(range_cand < min(range_bag8, RANGE_BAG16)), "ж": bool(no2020 > 0)}


def stage_block(w: dict, c: Ctx, stage: str, base_y: dict, rng_bag8: float) -> dict:
    """Все ряды и метрики ступени: полный, A8 (с зёрнами), 8 одиночных; R2 / правило к BAG8, эффект к BAG16 и ENS.K."""
    S, D_, e = w["S"], w["D"], w["e"]
    stage_series(w, c, stage, "FULL", [0], True)
    stage_series(w, c, stage, "A8", range(1, 9), True)
    for b in range(1, 9):
        stage_series(w, c, stage, f"b{b}", [b])
    one = singles(w, [(b, f"{stage}.b{b}.ALL") for b in range(1, 9)], stage, base_y)
    rng = float(one["M17_dev"].max() - one["M17_dev"].min())
    a8, f = f"{stage}.A8.ALL", f"{stage}.FULL.ALL"
    m = W.met(D_, S, "BAG8.ALL", a8)
    no20 = e.sub_eff(S[a8], S["BAG8.ALL"], ens.masks(D_)["no2020"])
    return {"stage": stage, "one": one, "range": rng, "m": m, "rule": rule(m, rng, rng_bag8, no20), "no2020": no20, "bad2020": int(one["плохо_2020"].sum()),
            "to_bag16": W.met(D_, S, "BAG.ALL", a8), "to_ensk": W.met(D_, S, "ENS.ALL", a8), "full_to_ensk": W.met(D_, S, "ENS.ALL", f), "full_to_bag8": W.met(D_, S, "BAG8.ALL", f),
            "no2004": e.sub_eff(S[a8], S["BAG8.ALL"], ens.masks(D_)["no2004"]), "no2020_ensk": e.sub_eff(S[a8], S["ENS.ALL"], ens.masks(D_)["no2020"])}


def k1_row(w: dict, stage: str) -> dict:
    """Строка с сигналом K1 для принятой ступени: A8 + слой K1 к BAG8 + K1 и к BAGK1 (16); без 2020 года."""
    S, D_, e, g2 = w["S"], w["D"], w["e"], w["g2"]
    for nm in (f"{stage}.A8", "BAG8", "BAG"):
        S[f"{nm}K1.ALL"] = layer.apply(S[f"{nm}.ALL"], g2)
        for s in SEEDS:
            S[f"{nm}K1.ALL.{s}"] = layer.apply(S[f"{nm}.ALL.{s}"], g2)
    m = W.met(D_, S, "BAG8K1.ALL", f"{stage}.A8K1.ALL")
    return {"m": m, "m16": W.met(D_, S, "BAGK1.ALL", f"{stage}.A8K1.ALL"), "m_ensk1": W.met(D_, S, "ENSK1.ALL", f"{stage}.A8K1.ALL"),
            "no2020": e.sub_eff(S[f"{stage}.A8K1.ALL"], S["BAG8K1.ALL"], ens.masks(D_)["no2020"]), "m17": ens.own_m17(D_, S[f"{stage}.A8K1.ALL"])}
