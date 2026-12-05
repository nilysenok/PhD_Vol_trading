"""Оценка на уровне ансамбля: подмена прогнозов шага 2020 (все три зерна F3 и MON) пробными обучениями, остальные годы — сохранённые ряды ENS.K; слои — действующий код (`lgbm_h22n.ens.layered`).

Это не новая версия, а измерение: «что стало бы с ENS.K на dev, если бы обучающая выборка шага 2020 была другой» (исключение IRAO, случайные 23 строки и т. д.).
Известный ответ: подмена своими обучениями варианта A (все строки) воспроизводит ENS.K побитно. Только dev.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import verdict as V
from models_v2.gl3v.lgbm_h22n import ens
from models_v2.gl3v.lgbm_h22t import mir_t
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.lgbm_irao import runs

SEEDS = (42, 43, 44)
YEAR = 2020


class Env2020:
    """Среда слоёв ENS.K (код ворот, импорт) и подмена шага 2020."""

    def __init__(self, root, pr: pd.DataFrame, test: np.ndarray):
        self.e, _, self.S = mir_t.build_env(root)
        self.D = self.e.D
        self.base = self.S["ENS.ALL"]
        self.pos = np.where((self.D["date"].dt.year == YEAR).to_numpy())[0]
        keys = pd.MultiIndex.from_frame(pr.loc[test, ["date", "ticker"]].reset_index(drop=True))
        self.keys = keys
        self.idx = keys.get_indexer(pd.MultiIndex.from_frame(self.D.iloc[self.pos][["date", "ticker"]]))
        if (self.idx < 0).any():
            raise SystemExit("отказ: строки 2020 кадра dev не найдены среди теста шага 2020")

    def member(self, col: str, raw_by_seed: dict | None) -> np.ndarray:
        """Ряд члена на кадре dev: сохранённые зёрна, а на 2020 — пробные (raw_by_seed {seed: сырой ln-прогноз теста}); None — как сохранено. Возвращает геометрическое среднее зёрен."""
        arrs = []
        for s in SEEDS:
            a = self.D[f"{col}{s}"].to_numpy().copy()
            if raw_by_seed is not None:
                a[self.pos] = P.f_of(raw_by_seed[s])[self.idx]
            arrs.append(a)
        return ens.geo(arrs)

    def effect(self, f3_raw: dict | None, mon_raw: dict | None) -> dict:
        f3, mon = self.member("n", f3_raw), self.member("m", mon_raw)
        pre = ens.ens3(f3, mon, mon, 0.0)
        S = {"base": self.base, "cand": ens.layered(self.e, pre)}
        m = V.metrics(self.D, S, "base", "cand", ())
        mk = ens.masks(self.D)
        return {"gain": m["gain_pct"], "years": [round(g, 2) for g in m["year_gain_pct"]], "m17": m["m17_cand"], "no2004": self.e.sub_eff(S["cand"], S["base"], mk["no2004"]),
                "f3_m17_2020": year_m17(self.D, f3), "mon_m17_2020": year_m17(self.D, mon), "ens_m17_2020": year_m17(self.D, S["cand"])}


def year_m17(D: pd.DataFrame, f: np.ndarray, year: int = YEAR) -> float:
    m = (D["date"].dt.year == year).to_numpy()
    q = pd.Series(P.ql(D["rv"].to_numpy()[m], f[m])).groupby(D["ticker"].to_numpy()[m]).mean()
    return float(q.mean())


def load_raw(variant: str, seeds=SEEDS, Y: int = YEAR) -> dict | None:
    """Сырые прогнозы шага из файлов `runs`; нет хотя бы одного зерна — None."""
    if not all(runs.have(variant, s, Y) for s in seeds):
        return None
    return {s: np.load(runs.OUT / (runs.stem(variant, s, Y) + ".npy")) for s in seeds}
