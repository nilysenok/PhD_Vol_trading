"""В18-PROV-BAG: среда слоёв проверяющего. Кадр dev, мой календарь «на день d» (усечён до 2021-12-31), слои срез → пол → потолок → календарь (мой `km_own.Ctx` ← `h22c_own` / `h22a_own`),
сборка рядов членов из моих сырых прогнозов, К1 (слой `h22k_own.layer`; g2 — из `lgbm_h22m`, п. 5 задания). Только dev."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_lib as L  # noqa: E402

import km_cal as KC  # noqa: E402
import km_own as Q  # noqa: E402

O, C, K = Q.O, Q.C, Q.K
FACTS = L.REPO / "docs/plany/lgbm/kalendar/kalendar_fakty.csv"
KC.LIM = L.LIM  # календарь строится до 2021-12-31 включительно


def _read_facts():
    _, rows = L.csv_dev(FACTS, 0)
    return [dict(date=pd.Timestamp(r[0]), trading=(r[1] == "да"), typ=r[2], kf=pd.Timestamp(r[3])) for r in rows]


def _read_proj():
    _, rows = L.csv_dev(L.R / "data/calendar/torgovye_dni_moex.csv", 0)
    return {pd.Timestamp(r[0]) for r in rows}


def _read_panel_dates():
    t = L.read_dev(L.R / "moex_volatility/data/features/features_all.parquet", "date", ["date"])
    return pd.DatetimeIndex(sorted(t["date"].unique()))


KC.read_facts, KC.read_proj, KC.read_panel_dates = _read_facts, _read_proj, _read_panel_dates


def read_exp() -> pd.DataFrame:
    head, rows = L.csv_dev(L.R / "data/calendar/expirations.csv", 0)
    e = pd.DataFrame(rows, columns=head)
    for c in ("date", "known_from", "known_to"):
        e[c] = pd.to_datetime(e[c].replace("", None))
    return e[["date", "known_from", "known_to"]]


def read_panel() -> pd.DataFrame:
    t = L.read_dev(L.R / "moex_volatility/data/features/features_all.parquet", "date", ["date", "ticker", "rv"])
    return t[t["ticker"].isin(L.TICK)].sort_values(["ticker", "date"]).reset_index(drop=True)


def read_saved(rel: str) -> pd.DataFrame:
    """Сохранённый проектом dev-ряд (`T3c3.NOES` / `T3c11.M22`): только для известного ответа."""
    p = L.R / "data/regen/gl3v/T3" / rel
    L.check_path(p)
    d = pd.read_parquet(p)
    d["date"] = pd.to_datetime(d["date"])
    return L.guard(d, "date", rel)


class World:
    """Кадр D (21 097 строк теста пяти шагов), слои и порядок строк сырых прогнозов."""

    def __init__(self, pr: pd.DataFrame):
        rows = []
        self.test = {}
        for Y in L.YEARS:
            _, te = L.split(pr, Y)
            self.test[Y] = te
            rows.append(pr.iloc[te][["date", "ticker"]].assign(rv=pr["y"].to_numpy()[te], f=1.0))
        F0 = pd.concat(rows, ignore_index=True)
        self.P, self.exp = read_panel(), read_exp()
        self.cal = KC.default_cal(True)[0]
        self.ctx = Q.Ctx(self.P, F0, self.cal, self.exp)
        self.D = self.ctx.D
        self.pos = pd.MultiIndex.from_frame(F0[["date", "ticker"]]).get_indexer(pd.MultiIndex.from_frame(self.D[["date", "ticker"]]))
        if (self.pos < 0).any() or len(F0) != len(self.D) or not np.allclose(F0["rv"].to_numpy()[self.pos], self.D["rv"].to_numpy(), rtol=1e-12):
            raise SystemExit("отказ: строки теста шагов не совпали с кадром D")
        self.cache: dict = {}

    def raw_all(self, tag: str, member: str, seed: int, b: int, years=L.YEARS) -> np.ndarray:
        k = (tag, member, seed, b, tuple(years))
        if k not in self.cache:
            self.cache[k] = np.concatenate([np.load(L.path_of(tag, member, Y, seed, b)) for Y in years])
        return self.cache[k]

    def lnf(self, spec: list, member: str) -> np.ndarray:
        """ln-прогноз члена на кадре D: среднее ln f по моделям spec = [(tag, seed, b[, year_override])] (сначала по b внутри зерна, затем по зёрнам — равные веса, как у членов проекта)."""
        per = {}
        for s in L.SEEDS:
            items = [np.log(L.f_of(self.raw_all(tag, member, s, b)[self.pos])) for (tag, ss, b) in spec if ss == s]
            if items:
                per[s] = np.mean(items, axis=0)
        return np.mean(list(per.values()), axis=0)

    def lnf_steps(self, member: str, seed: int, steps: dict) -> np.ndarray:
        """ln-прогноз члена одного зерна на кадре D, где шаг Y берётся из (tag, b) = steps[Y] (по умолчанию — полный набор b = 0): для замены одного шага возмущённой моделью."""
        raw = np.concatenate([np.load(L.path_of(*steps.get(Y, ("full", 0))[:1], member, Y, seed, steps.get(Y, ("full", 0))[1])) for Y in L.YEARS])
        return np.log(L.f_of(raw[self.pos]))

    def stages(self, ln3: np.ndarray, lnm: np.ndarray) -> dict:
        """Ступени ансамбля ½ ln F3 + ½ ln MON → срез → пол → потолок → календарь (вход — ln-прогнозы членов)."""
        return self.ctx.stages(np.exp(ln3), np.exp(lnm))

    def m17(self, f: np.ndarray, mask=None) -> float:
        return L.m17(self.D, f, mask)

    def by_year(self, f: np.ndarray) -> dict:
        return {Y: L.m17_year(self.D, f, Y) for Y in L.YEARS}

    def saved_seed(self, stem: str, s: int) -> np.ndarray:
        """ln F сохранённого проектом ряда зерна s на кадре D (известный ответ)."""
        d = read_saved(f"{stem}.h22.s{s}.parquet").set_index(["date", "ticker"])["f"]
        v = np.log(d.reindex(pd.MultiIndex.from_frame(self.D[["date", "ticker"]])).to_numpy())
        assert np.isfinite(v).all()
        return v

    def saved_member(self, stem: str) -> np.ndarray:
        """ln F среднего по трём зёрнам сохранённого ряда проекта на кадре D (известный ответ)."""
        return np.mean([self.saved_seed(stem, s) for s in L.SEEDS], axis=0)

    def g2_k1(self) -> np.ndarray:
        """Вход слоя K1 (поправка g2 по дивидендным событиям) из `lgbm_h22m` (п. 5 задания: импорт разрешён только для слоя K1); выровнен на кадр D; дата цели календаря проверяется моим календарём."""
        sys.path.insert(0, str(L.REPO))
        from models_v2.gl3v.lgbm_h22m import pipeline, window as WM
        o = pipeline.build(L.R, WM.DEV, WM.CANDS["H22-18.ENSK1.K"], "pit", [])
        pos = pd.MultiIndex.from_frame(o["e"].D[["date", "ticker"]]).get_indexer(pd.MultiIndex.from_frame(self.D[["date", "ticker"]]))
        if (pos < 0).any():
            raise SystemExit("отказ: ключи кадра h22m не совпали")
        tc, mine = np.asarray(o["tcal"])[pos], self.ctx.tp_cal
        if not bool(((tc == mine) | (pd.isna(tc) & pd.isna(mine))).all()):
            raise SystemExit("отказ: дата цели K1 ≠ моя дата цели календаря")
        self.f_ensk1_project = np.asarray(o["f"], float)[pos]
        return np.asarray(o["g2"], float)[pos]
