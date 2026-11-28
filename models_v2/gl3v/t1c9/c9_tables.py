"""T1 цикл 9 (h = 22): счёт dev (I1, I2, контроли CL, CM, CU), решение; full принятых (карточка `T1/C9/C9_CARD.md`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c8.c8_tables import _tabs, m17_dev
from models_v2.gl3v.t1s import s_calc

from . import c9_decide as D, c9_iter as I, c9_spec as S, c9_vars as V


def b0_frame(scope: str) -> tuple:
    """(кадр B0 = FINAL h22, КЛ0, шаги 2017…LAST_YEAR; сырой кадр)."""
    fr = engine.base_forecast(I.CFG, S.H, scope)
    fr = fr[fr["date"].dt.year <= S.LAST_YEAR].reset_index(drop=True)
    return s_calc.frame(fr), fr


def variants(base: pd.DataFrame, i1: pd.DataFrame, names=S.VARIANTS) -> dict:
    return {v: (i1 if v == "I1" else V.mix(base, i1)) for v in names}


def draws(p: pd.DataFrame, base: pd.DataFrame, vs: dict) -> pd.DataFrame:
    """Контроль CU: М17 dev при разрушенной привязке ко времени, S.N_DRAWS лагов на вариант."""
    lg, rows = V.lags(int(p["date"].nunique())), []
    for v, var in vs.items():
        for j, lag in enumerate(lg):
            rows.append({"variant": v, "draw": j, "lag": int(lag), "M17": m17_dev(base, V.cu(base, var, int(lag)))})
    return pd.DataFrame(rows)


def _err(base: pd.DataFrame, vs: dict) -> tuple:
    """(связь ошибок e = ln(y/F) каждого варианта и B0 на строгом dev; средние e и δ по годам даты)."""
    ok = (base["tp"] <= S.DEV_END) & (base["rv"] > 0)
    eb = np.log(base["rv"] / base["f"])
    cor, yrs = [], []
    for v, var in vs.items():
        e, d = np.log(base["rv"] / var["f"]), V.delta(base, var)
        cor.append({"variant": v, "n": int(ok.sum()), "corr_e": float(np.corrcoef(e[ok], eb[ok])[0, 1]), "mean_e_B0": float(eb[ok].mean()),
                    "mean_e": float(e[ok].mean()), "mean_delta": float(d[ok.to_numpy()].mean())})
        g = pd.DataFrame({"year": base["date"].dt.year[ok], "e": e[ok], "eb": eb[ok], "d": d[ok.to_numpy()]}).groupby("year")
        yrs += [{"variant": v, "year": int(y), "mean_delta": float(x["d"].mean()), "mean_e": float(x["e"].mean()), "mean_e_B0": float(x["eb"].mean())} for y, x in g]
    return pd.DataFrame(cor), pd.DataFrame(yrs)


def build_dev() -> tuple:
    """(таблицы {имя: DataFrame}, ряды {вариант: кадр}, решение)."""
    p = s_calc.panel("dev")
    base, _ = b0_frame("dev")
    fr1 = I.base_forecast(p, "dev")
    i1 = s_calc.frame(fr1)
    vs = variants(base, i1)
    alts = dict(vs) | {"CL": V.cl(base)} | {f"CM-{v}": V.cm(base, var) for v, var in vs.items()}
    rows, yrs, tick = _tabs(base, alts, "dev")
    dr = draws(p, base, vs)
    rows = D.decide_rows(rows, dr)
    cor, dy = _err(base, vs)
    T = {"dev_variants.csv": pd.DataFrame(rows), "dev_draws.csv": dr, "dev_years.csv": pd.DataFrame(yrs), "dev_tick.csv": pd.DataFrame(tick),
         "dev_coef.csv": pd.DataFrame(fr1.attrs["coef"]), "dev_corr.csv": cor, "dev_delta.csv": dy}
    dec = {"selected": next((r["variant"] for r in rows if r.get("selected")), None), "accepted": [r["variant"] for r in rows if r.get("accepted")],
           "n_dates_grid": int(p["date"].nunique()), "seed": S.SEED}
    return T, alts | {"B0": base}, dec


def build_full(sels: list) -> tuple:
    """(таблицы, ряды) full принятых вариантов и контроля CL; шаги до LAST_YEAR включительно."""
    p = s_calc.panel("full")
    base, _ = b0_frame("full")
    fr1 = I.base_forecast(p, "full")
    vs = variants(base, s_calc.frame(fr1), sels)
    alts = dict(vs) | {"CL": V.cl(base)}
    rows, yrs, tick = _tabs(base, alts, "full")
    T = {"full_variants.csv": pd.DataFrame(rows), "full_years.csv": pd.DataFrame(yrs), "full_tick.csv": pd.DataFrame(tick), "full_coef.csv": pd.DataFrame(fr1.attrs["coef"])}
    return T, alts | {"B0": base}
