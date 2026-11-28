"""Р5-T4C5R: слой уровня Λ отдельно от архитектуры — применение Λ1/Λ2c/Λ2s к ряду G (B0 или F) и выбор по правилу (24) (`kal.evalu`: ≥ 0,5 %, ≥ 3 из 5 лет, DM p < 0,10; из принятых — простейший,
если его М17 не хуже лучшего более чем на 0,5 %; порядок простоты Λ1, Λ2c). Строка R1 рядом — справочно. Λ2c, кроме (24), обязан быть лучше своего контроля Λ2s (R1 (е): не хуже по М17 и DM p < 0,10) —
толкование карточки C5_CARD_h1.md разд. 4 («контроль проверяет, что условная дисперсия своей бумаги информативна»).
Λ применяется последним, по ошибкам того ряда, к которому применяется (G); Λ1 не применяется к ряду с КЛ (h5). Выбор — только dev; full повторяет выбранное.
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t4 import c1_data as D
from models_v2.gl3v.t4c2 import rule as R
from models_v2.gl3v.t4c5 import lam, ladder as LD, run_in as RI

ORDER = ("L1", "L2c")


def layer(ctx: dict, kind: str, lf) -> np.ndarray:
    df = RI.frame(ctx["key"], lf)
    if kind == "L1":
        return lam.lam1(df, ctx["calibrated"])
    return {"L2c": lam.lam2c, "L2s": lam.lam2s}[kind](df)


def check24(ctx: dict, g, alt) -> dict:
    """Показатели правила (24) пары (ряд G, ряд со слоем) на строгом dev (`kal.evalu.check`)."""
    key = ctx["key"]
    return evalu.check(evalu.pair_L([D.series(key, g)], [D.series(key, alt)]), ctx["h"], "dev")


def choose(ok: dict, m17: dict) -> str | None:
    """Из принятых — простейший в пределах TIE от лучшего М17; нет принятых — None (Λ0: ряд без слоя)."""
    good = [k for k in ORDER if ok.get(k)]
    if not good:
        return None
    best = min(m17[k] for k in good)
    return next(k for k in good if m17[k] <= best * (1.0 + evalu.TIE / 100.0))


def select(ctx: dict, g, strict: bool = True, check=check24) -> dict:
    """-> dict(series {слой: ln F}, rows (R1 + (24) по слою, role cand / control), pick)."""
    if ctx["scope"] != "dev":
        raise ValueError("выбор слоя — только dev (толкование (70))")
    h, key, kinds = ctx["h"], ctx["key"], LD.LAYERS[ctx["h"]]
    ser = {k: layer(ctx, k, g) for k in (*kinds, LD.LAM_CTRL)}
    rows, ok, m17 = [], {}, {}
    for k in (*kinds, LD.LAM_CTRL):
        ctl = {LD.LAM_CTRL: ser[LD.LAM_CTRL]} if k == "L2c" else {}
        x = R.r1(key, h, g, ser[k], g, ser[k], ctl, strict)
        c = check(ctx, g, ser[k])
        x.update(layer=k, role="control" if k == LD.LAM_CTRL else "cand", h=h, rule24=bool(evalu.accepted(c)), rel_pct=float(c["rel_pct"]), years24=int(c["years_better"]), p24=float(c["dm_p1"]),
                 ctl_ok=bool(x["f_ctl"]), selected=False)
        ok[k], m17[k] = x["role"] == "cand" and x["rule24"] and x["ctl_ok"], x["m17_alt"]
        rows.append(x)
    pick = choose(ok, m17)
    for x in rows:
        x["selected"] = x["layer"] == pick
    return dict(series=ser, rows=rows, pick=pick)
