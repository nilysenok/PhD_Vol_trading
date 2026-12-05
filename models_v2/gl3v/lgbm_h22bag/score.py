"""Счёт H22-60 на dev: среда слоёв и базы (ENS.K, ENSK1.K — код `lgbm_h22m`, импорт), сборка рядов членов по готовым обучениям, одиночные реализации, BAG, половины, строка K1, правило приёма П10.

Слои — `lgbm_h22n.ens.layered` (срез → пол → потолок → календарь, PIT), метрики R2 — `lgbm_h22c.verd.met`. Календарь `kalendar_pit`, как база ENS.K. Только dev.
Функции принимают панель и словарь шагов, поэтому шаги 2022–2025 считаются теми же функциями (другой лист).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load, verdict as V
from models_v2.gl3v.lgbm_h22bag import define as DF, store
from models_v2.gl3v.lgbm_h22c import verd as W
from models_v2.gl3v.lgbm_h22c.env import _ql
from models_v2.gl3v.lgbm_h22g import run as RG
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_h22m import pipeline, window as WM
from models_v2.gl3v.lgbm_h22n import ens, panel
from models_v2.gl3v.lgbm_irao import probe as P

M17_ENSK, M17_ENSK1, TOL = 0.434424, 0.417082, 5e-7
SEEDS, YEARS = DF.SEEDS, DF.YEARS
BAD_YEAR = 10.0  # плохой режим шага: М17 года хуже ENS.K более чем на 10 % (PORYADOK.md)


def build_world(root, log: list | None = None) -> dict:
    """{e, D, S (ENS.pre, ENS.ALL, ENS.ALL.s, ENSK1.ALL, ENSK1.ALL.s), g2, o}: среда кандидата `H22-18.ENSK1.K` (ENS.K — её база) и ряды баз тем же кодом слоёв."""
    o = pipeline.build(root, WM.DEV, WM.CANDS["H22-18.ENSK1.K"], "pit", log)
    e = o["e"]
    D, S = e.D, {}
    for s in SEEDS:
        D[f"n{s}"] = load.geo(root, [load.T3 + f"T3c3.NOES.h22.s{s}.parquet"], D, log)
    ens.add_series(e, S, "ENS", D["mon"].to_numpy(), {s: D[f"m{s}"].to_numpy() for s in SEEDS}, 0.0)
    S["ENSK1.ALL"] = o["f"]
    for s in SEEDS:
        S[f"ENSK1.ALL.{s}"] = layer.apply(S[f"ENS.ALL.{s}"], o["g2"])
    return {"e": e, "D": D, "S": S, "g2": o["g2"], "o": o}


def base_line(w: dict) -> dict:
    """Известный ответ: М17 dev ENS.K и ENSK1.K, max |Δ ln F| слоёв этого листа к финальным рядам конвейера (ENS.K и ENSK1.K)."""
    D, S, o = w["D"], w["S"], w["o"]
    return {"m17_ensk": RG.m17_of(D, o["S"]["ENS"], RG.YEARS_DEV), "m17_ensk1": RG.m17_of(D, o["f"], RG.YEARS_DEV),
            "dlnf_ens": float(np.abs(np.log(S["ENS.ALL"]) - np.log(o["S"]["ENS"])).max()), "dlnf_k1": float(np.abs(np.log(layer.apply(S["ENS.ALL"], w["g2"])) - np.log(o["f"])).max())}


class Keys:
    """Строки теста всех шагов (date, ticker, rv) и их позиции в кадре dev: сборка рядов члена из сырых прогнозов шагов."""

    def __init__(self, pr: pd.DataFrame, D: pd.DataFrame, years=YEARS):
        self.pr, self.years = pr, years
        self.test = {Y: P.split(pr, Y)[2] for Y in years}
        fr = pd.concat([pr.loc[t, ["date", "ticker"]].assign(rv=pr.loc[t, "y"].to_numpy()) for t in self.test.values()], ignore_index=True)
        pos = pd.MultiIndex.from_frame(fr[["date", "ticker"]]).get_indexer(pd.MultiIndex.from_frame(D[["date", "ticker"]]))
        if (pos < 0).any() or len(fr) != len(D) or not np.allclose(fr["rv"].to_numpy()[pos], D["rv"].to_numpy(), rtol=1e-12):
            raise SystemExit("отказ: строки теста шагов не совпали с кадром dev (ключи или факт RV)")
        self.pos = pos


def raw_all(root, keys: Keys, cache: dict, member: str, seed: int, b: int, out=store.OUT) -> np.ndarray:
    """f модели (член, зерно, b) на строках теста всех шагов подряд (по порядку лет); кэш по ключу."""
    k = (member, seed, b)
    if k not in cache:
        dsha, code = panel.data_sha(root), store.code_sha()
        cache[k] = np.concatenate([P.f_of(store.load_raw(member, Y, seed, b, dsha, code, out)) for Y in keys.years])
    return cache[k]


def member_series(root, keys: Keys, cache: dict, member: str, bs, seeds=SEEDS) -> tuple:
    """(ряд члена на кадре dev — геометрическое среднее по b и по зёрнам; {зерно: ряд зерна})."""
    per = {s: ens.geo([raw_all(root, keys, cache, member, s, b)[keys.pos] for b in bs]) for s in seeds}
    return ens.geo(list(per.values())), per


def ensemble(e, f3: np.ndarray, mon: np.ndarray) -> np.ndarray:
    """½ ln F3 + ½ ln MON под слоями (тот же код, что у ENS.K)."""
    return ens.layered(e, ens.ens3(f3, mon, mon, 0.0))


def year_m17(D: pd.DataFrame, f: np.ndarray, year: int) -> float:
    m = (D["date"].dt.year == year).to_numpy()
    return float(pd.Series(_ql(D["rv"].to_numpy()[m], f[m])).groupby(D["ticker"].to_numpy()[m]).mean().mean())


def bag_series(root, w: dict, keys: Keys, cache: dict, name: str, bs, seeds_too: bool = False) -> None:
    """S[name.ALL] — ансамбль из членов, усреднённых по bs; при seeds_too — ещё S[name.ALL.s] (зерно s: члены зерна s, усреднённые по bs); S[nameK1.ALL…] — слой K1 поверх."""
    S, e = w["S"], w["e"]
    f3, f3s = member_series(root, keys, cache, "F3", bs)
    mon, mons = member_series(root, keys, cache, "MON", bs)
    S[f"{name}.ALL"] = ensemble(e, f3, mon)
    if seeds_too:
        for s in SEEDS:
            S[f"{name}.ALL.{s}"] = ensemble(e, f3s[s], mons[s])


def singles(root, w: dict, keys: Keys, cache: dict) -> pd.DataFrame:
    """Одиночные реализации b = 1…16: М17 dev, по годам, эффект к ENS.K, без 2020 года, «плохой» режим шага (М17 года хуже ENS.K > 10 %)."""
    D, S, e = w["D"], w["S"], w["e"]
    base_y = {Y: year_m17(D, S["ENS.ALL"], Y) for Y in YEARS}
    rows = []
    for b in range(1, DF.B + 1):
        bag_series(root, w, keys, cache, f"B{b:02d}", [b])
        f = S[f"B{b:02d}.ALL"]
        r = {"b": b, "M17_dev": ens.own_m17(D, f), "эффект_к_ENSK_%": 100 * (1 - ens.own_m17(D, f) / ens.own_m17(D, S["ENS.ALL"])),
             "без_2020_%": e.sub_eff(f, S["ENS.ALL"], ens.masks(D)["no2020"])}
        for Y in YEARS:
            r[f"M17_{Y}"] = year_m17(D, f, Y)
            r[f"плохо_{Y}"] = int(r[f"M17_{Y}"] > base_y[Y] * (1 + BAD_YEAR / 100))
        rows.append(r)
    return pd.DataFrame(rows)


def p10(m17_bag: float, medi: float, h1: float, h2: float, no2020: float) -> dict:
    """Правило приёма П10 (условие (4) — тест мутанта-утечки, в таблице не считается): (1) BAG не хуже медианы; (2) |половины| ≤ 1 % М17; (3) без 2020 не хуже ENS.K более чем на 1 %."""
    dh = 100 * (h1 - h2) / m17_bag
    return {"1_не_хуже_медианы": bool(m17_bag <= medi), "2_половины_≤1%": bool(abs(dh) <= 1.0), "3_без_2020_≥-1%": bool(no2020 >= -1.0), "разность_половин_%": float(dh)}


def tickers_table(D: pd.DataFrame, f_ens: np.ndarray, f_bag: np.ndarray) -> pd.DataFrame:
    q = pd.DataFrame({"t": D["ticker"].to_numpy(), "ENS.K": _ql(D["rv"], f_ens), "BAG": _ql(D["rv"], f_bag)}).groupby("t").mean()
    q["эффект_%"] = 100 * (1 - q["BAG"] / q["ENS.K"])
    return q.reset_index().rename(columns={"t": "бумага"})


def met_row(D: pd.DataFrame, S: dict, base: str, cand: str) -> dict:
    m = W.met(D, S, base, cand)
    return {"M17_база": m["m17_base"], "M17_кандидат": m["m17_cand"], "эффект_%": m["gain_pct"], **{f"эфф_{y}_%": g for y, g in zip(V.YEARS, m["year_gain_pct"])}, "лет_лучше": m["years_better"],
            "худший_год_%": m["worst_year_pct"], "бумаг_лучше": m["tickers_better"], "p_DM": m["dm_nw_p1"], **{f"зерно_{s}_%": g for s, g in zip(SEEDS, m["seed_gains"])}, "условия_R2": W.cond_str(m)}
