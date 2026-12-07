"""Ряды версий на новых сырых прогнозах членов: слои и K1 — действующим кодом (`lgbm_h22bag.score`, `lgbm_h22m`, `lgbm_h22k`, импорт); члены — из кэша `store`.

Среда слоёв `e` строится на кадре dev с сохранёнными рядами (слои от рядов членов не зависят: слой берёт массив `pre`); новые члены подставляются массивами.
Версия без сигнала — `BS.ensemble` (½ ln F3 + ½ ln MON под слоями); с сигналом — слой K1 поверх (`layer.apply`, обучений не добавляет).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22g import run as RG
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_h22n import ens, known as K, panel
from models_v2.gl3v.lgbm_h22bag import score as BS
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.lgbm_nh22 import spec as S, store as ST


class Ctx:
    """Среда dev: кадр, слои, K1-входы, позиции строк теста шагов; провайдер сырых прогнозов членов."""

    def __init__(self, root, pr: pd.DataFrame, log: list | None = None, out=S.RAW, opora=S.OPORA):
        self.root, self.pr, self.out = root, pr, out
        self.w = BS.build_world(root, log)
        self.e, self.D, self.g2 = self.w["e"], self.w["D"], self.w["g2"]
        self.keys = BS.Keys(pr, self.D)
        self.dsha, self.code, self.osha = panel.data_sha(root), ST.code_sha(), ST.file_sha(opora)
        self._c: dict = {}

    def raw(self, vid: str, member: str, seed: int, b: int) -> np.ndarray:
        """f модели на строках теста всех шагов подряд (по порядку лет), по позициям кадра dev."""
        k = (vid, member, seed, b)
        if k not in self._c:
            self._c[k] = np.concatenate([P.f_of(ST.load_raw(vid, member, Y, seed, b, self.dsha, self.code, self.osha, self.out)) for Y in S.YEARS])[self.keys.pos]
        return self._c[k]

    def member(self, vid: str, member: str, bs, seeds=S.SEEDS) -> tuple:
        """(ряд члена: геометрическое среднее по b и зёрнам; {зерно: ряд зерна})."""
        per = {s: ens.geo([self.raw(vid, member, s, b) for b in bs]) for s in seeds}
        return ens.geo(list(per.values())), per

    def version(self, vid: str, bs=(0,), seeds_too: bool = False) -> dict:
        """{'ENS': ряд без сигнала, 'ENSK1': с сигналом[, 'ENS.s', 'ENSK1.s' по зёрнам]}."""
        f3, f3s = self.member(vid, "F3", bs)
        mon, mons = self.member(vid, "MON", bs)
        out = {"ENS": BS.ensemble(self.e, f3, mon)}
        out["ENSK1"] = layer.apply(out["ENS"], self.g2)
        if seeds_too:
            for s in S.SEEDS:
                out[f"ENS.{s}"] = BS.ensemble(self.e, f3s[s], mons[s])
                out[f"ENSK1.{s}"] = layer.apply(out[f"ENS.{s}"], self.g2)
        return out

    def m17(self, f: np.ndarray, years=RG.YEARS_DEV) -> float:
        return RG.m17_of(self.D, f, years)


def member_frame(ctx: Ctx, vid: str, member: str, seed: int, b: int = 0) -> pd.DataFrame:
    """Ряд зерна члена по строкам теста шагов (date, ticker, rv, f) — для сверки с сохранёнными рядами."""
    fr = pd.concat([ctx.pr.loc[t, ["date", "ticker"]].assign(rv=ctx.pr.loc[t, "y"].to_numpy()) for t in ctx.keys.test.values()], ignore_index=True)
    f = np.concatenate([P.f_of(ST.load_raw(vid, member, Y, seed, b, ctx.dsha, ctx.code, ctx.osha, ctx.out)) for Y in S.YEARS])
    return fr.assign(f=f)


def known_answer(ctx: Ctx) -> dict:
    """Вид base (без опоры): члены против сохранённых NOES / M22 по зёрнам, слои против сохранённых dev-рядов обеих версий. {имя: (max |Δ ln F|, побитно)}."""
    res = {}
    for s in S.SEEDS:
        for member, rel in (("F3", f"T3c3.NOES.h22.s{s}.parquet"), ("MON", f"T3c11.M22.h22.s{s}.parquet")):
            d, ok, bit = K.diff(member_frame(ctx, S.BASE, member, s), load.read_series(ctx.root, load.T3 + rel))
            res[f"{member} s{s}"] = (d if ok else float("inf"), bit)
    v = ctx.version(S.BASE)
    for key, (name, rel, _) in S.ACTING.items():
        ref = pd.read_parquet(S.REPO / "data/regen/gl3v_lgbm" / rel)
        res[name] = RG.dev_diff(ctx.D, v[key], ref, same_keys=True)[:2]
    return res


def check_acting(ctx: Ctx) -> dict:
    """М17 dev действующих версий из сохранённых рядов (для строки сравнения)."""
    return {name: ctx.m17(pd.read_parquet(S.REPO / "data/regen/gl3v_lgbm" / rel).set_index(["date", "ticker"])["f"].reindex(pd.MultiIndex.from_frame(ctx.D[["date", "ticker"]])).to_numpy())
            for name, rel, _ in S.ACTING.values()}
