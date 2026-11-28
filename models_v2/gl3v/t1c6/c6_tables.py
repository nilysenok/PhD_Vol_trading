"""T1 цикл 6: счёт dev (3 варианта + контроли CL и CS), правило принятия, full выбранного (карточка `T1/C6/C6_CARD.md`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.kal import calc, evalu
from . import c6_calc as C, c6_spec as S

_CACHE: dict = {}
P_PERM_MAX = 0.10
TIE = evalu.TIE


def inputs(window: str) -> tuple:
    """(кадр ряда HAR-J FINAL h22 с датой ≤ конца окна, MRV по датам ≤ конца окна); данные ≥ 2022 в dev не входят."""
    end = S.DEV_END if window == "dev" else S.FULL_END
    if "raw" not in _CACHE:
        fr = calc.load_frames(S.SERIES_KEY, S.H)
        if len(fr) != 1:
            raise ValueError(f"{S.SERIES_KEY}: ожидался один кадр, получено {len(fr)}")
        _CACHE["raw"] = fr[0]
        _CACHE["panel"] = data.load("full")[["date", "ticker", "rv"]]
    raw, p = _CACHE["raw"], _CACHE["panel"]
    return raw[raw["date"] <= end].reset_index(drop=True), C.market_mrv(p[p["date"] <= end])


def m17_window(raw: pd.DataFrame, alt: pd.DataFrame, w: str) -> float:
    L = evalu.window(evalu.pair_L([raw], [alt]), S.H, w)
    return float(m17.m17(m17.per_ticker(L, ["a"], WINDOWS[w]))["a"])


def variants(raw: pd.DataFrame, mrv: pd.Series) -> dict:
    """Калиброванные кадры: R3, R1, R2 и контроль CL (одна общая c)."""
    out = {v: C.calibrate(raw, C.regime(mrv, C.WIN[v]), C.NG[v]) for v in C.VARIANTS}
    c = C.common_c(raw)
    return out | {"CL": raw.assign(f=raw["f"].to_numpy(float) * c, c=c)}


def draws(raw: pd.DataFrame, mrv: pd.Series) -> pd.DataFrame:
    """Контроль CS: М17 dev при режиме, сдвинутом на лаг (20 реализаций на вариант; сетка — даты ≤ 31.12.2021)."""
    lg, rows = C.lags(len(mrv)), []
    for v in C.VARIANTS:
        z = C.regime(mrv, C.WIN[v])
        rows += [{"variant": v, "draw": j, "lag": int(lag), "M17": m17_window(raw, C.calibrate(raw, C.shifted(z, lag), C.NG[v]), "dev")} for j, lag in enumerate(lg)]
    return pd.DataFrame(rows)


def decide_rows(rows: list, dr: pd.DataFrame) -> list:
    """Три условия карточки (разд. 5) и выбор; `rows` — строки вариантов с результатом `evalu.check`, `dr` — реализации CS."""
    cl = next(r for r in rows if r["variant"] == "CL")["M17"]
    for r in (r for r in rows if r["variant"] != "CL"):
        x = dr[dr["variant"] == r["variant"]]["M17"].to_numpy()
        k = int((x <= r["M17"]).sum())
        r |= {"M17_CL": cl, "ctrl_min": x.min(), "ctrl_median": float(np.median(x)), "ctrl_max": x.max(), "k_le": k, "p_perm": (1 + k) / (len(x) + 1)}
        r |= {"ok24": evalu.accepted(r), "beats_CL": r["M17"] < cl, "perm_ok": r["p_perm"] < P_PERM_MAX}
        r["accepted"] = bool(r["ok24"] and r["beats_CL"] and r["perm_ok"])
    ok = {r["variant"]: r for r in rows if r.get("accepted")}
    best = min((r["M17"] for r in ok.values()), default=None)
    pick = next((v for v in C.VARIANTS if v in ok and ok[v]["M17"] <= best * (1 + TIE / 100)), None)
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows


def _tabs(raw: pd.DataFrame, alts: dict, w: str, names: tuple) -> tuple:
    """(строки check, М17 по годам, QLIKE по бумагам, средний множитель по годам) для рядов `names` против КЛ0."""
    rows, yrs, tick, cs = [], [], [], []
    for v in names:
        L = evalu.pair_L([raw], [alts[v]])
        rows.append({"variant": v, "groups": C.NG.get(v, 1)} | evalu.check(L, S.H, w))
        Lw = evalu.window(L, S.H, w)
        yr, _ = m17.m17_by_year(Lw, ["a", "b"], WINDOWS[w])
        yrs += [{"variant": v, "year": int(y), "M17": yr.loc[y, "a"], "M17_KL0": yr.loc[y, "b"]} for y in yr.index]
        T = m17.per_ticker(Lw, ["a", "b"], WINDOWS[w])
        tick += [{"variant": v, "ticker": t, "qlike": T.loc[t, "a"], "qlike_KL0": T.loc[t, "b"]} for t in T.index]
        g = alts[v].assign(year=alts[v]["date"].dt.year).groupby("year")["c"]
        cs += [{"variant": v, "year": int(y), "c_mean": g.mean()[y], "share_c1": float((a == 1.0).mean())} for y, a in g]
    return rows, yrs, tick, cs


def build_dev() -> tuple:
    """(таблицы {имя: DataFrame}, ряды {вариант: кадр}, решение)."""
    raw, mrv = inputs("dev")
    alts = variants(raw, mrv)
    rows, yrs, tick, cs = _tabs(raw, alts, "dev", (*C.VARIANTS, "CL"))
    dr = draws(raw, mrv)
    rows = decide_rows(rows, dr)
    sel = next((r["variant"] for r in rows if r.get("selected")), None)
    T = {"dev_variants.csv": pd.DataFrame(rows), "dev_draws.csv": dr, "dev_years.csv": pd.DataFrame(yrs),
         "dev_tick.csv": pd.DataFrame(tick), "dev_c.csv": pd.DataFrame(cs)}
    dec = {"selected": sel, "accepted": [r["variant"] for r in rows if r.get("accepted")], "n_dates_grid": int(len(mrv)), "seed": C.SEED}
    return T, alts, dec


def build_full(sel: str) -> tuple:
    """(таблицы, ряды) full выбранного варианта и контроля CL."""
    raw, mrv = inputs("full")
    alts = {sel: C.calibrate(raw, C.regime(mrv, C.WIN[sel]), C.NG[sel])}
    c = C.common_c(raw)
    alts["CL"] = raw.assign(f=raw["f"].to_numpy(float) * c, c=c)
    rows, yrs, tick, cs = _tabs(raw, alts, "full", (sel, "CL"))
    T = {"full_variants.csv": pd.DataFrame(rows), "full_years.csv": pd.DataFrame(yrs), "full_tick.csv": pd.DataFrame(tick), "full_c.csv": pd.DataFrame(cs)}
    return T, alts
