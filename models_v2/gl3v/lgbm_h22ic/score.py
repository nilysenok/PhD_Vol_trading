"""Счёт H22-71 / H22-72 на dev: ряды ступеней (полный набор строк, A8, одиночные b = 1…8) под слоями `lgbm_h22bag.score` и правило приёма (а)–(ж) — функции `lgbm_h22s.score` (импорт, не правятся);
здесь меняется только чтение рядов: ключи включают ограничения ступени (`store.cons_of`). Базы: BAG8 (равное с равным, основная), BAG16 (рядом), ENS.K (справочно). Только dev.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB, score as SB
from models_v2.gl3v.lgbm_h22ic import store as ST
from models_v2.gl3v.lgbm_h22n import ens, panel
from models_v2.gl3v.lgbm_h22s import score as SS
from models_v2.gl3v.lgbm_irao import probe as P


class Ctx(SS.Ctx):
    """Чтение рядов `lgbm_h22ic.store` (подкласс контекста STAC: меняется только `raw`)."""

    def __init__(self, root, mats: ST.Mats, keys: SB.Keys, out=ST.OUT):
        self.dsha, self.code, self.mats, self.keys, self.out, self.cache = panel.data_sha(root), ST.code_sha(), mats, keys, out, {}

    def raw(self, stage: str, member: str, seed: int, b: int) -> np.ndarray:
        k = (stage, member, seed, b)
        if k not in self.cache:
            _, _, _, cols, msha = self.mats.get(stage)
            cons = ST.cons_of(stage, member, cols)
            self.cache[k] = np.concatenate([P.f_of(ST.load_raw(stage, member, Y, seed, b, self.dsha, msha, self.code, cons, self.out)) for Y in self.keys.years])
        return self.cache[k]


def member_m17(w: dict, c: Ctx, stage: str, member: str, b: int) -> float:
    """М17 dev сырого ряда члена (среднее ln по трём зёрнам, без слоёв) — для контролей уровня члена."""
    f = ens.geo([c.raw(stage, member, s, b)[c.keys.pos] for s in DB.SEEDS])
    return ens.own_m17(w["D"], f)


def plain_m17(root, w: dict, keys: SB.Keys, member: str, b: int, cache: dict) -> float:
    """То же для действующего члена без ограничений-кандидатов: ряды H22-60."""
    f = ens.geo([SB.raw_all(root, keys, cache, member, s, b)[keys.pos] for s in DB.SEEDS])
    return ens.own_m17(w["D"], f)


def control_rows(root, w: dict, c: Ctx, mats: ST.Mats) -> pd.DataFrame:
    """Контроли уровня члена (b = 1, три зерна, без слоёв): H22-71 — F3-IC против F3 и против F3-IC со сдвинутым внешним блоком; H22-72 — MON14 против MON и против MON с «случайными 7»."""
    cache, rows = {}, []
    for stage, ctl, member, name in (("H22-71", "H22-71K", "F3", "F3-IC / внешний блок на 252 сессии раньше"), ("H22-72", "H22-72K", "MON", "MON14 / MON + 7 случайных внешних")):
        base = plain_m17(root, w, c.keys, member, 1, cache)
        cand, ctrl = member_m17(w, c, stage, member, 1), member_m17(w, c, ctl, member, 1)
        eff, eff_c = 100 * (1 - cand / base), 100 * (1 - ctrl / base)
        rows.append({"ступень": stage, "контроль": name, "член": member, "M17_без_ограничения_b1": base, "M17_кандидат_b1": cand, "M17_контроль_b1": ctrl, "эффект_кандидата_%": eff,
                     "эффект_контроля_%": eff_c, "контроль_меньше_половины_эффекта": ("да" if eff_c < eff / 2 else "нет") if eff > 0 else "эффект не плюс — не определено"})
    return pd.DataFrame(rows)
