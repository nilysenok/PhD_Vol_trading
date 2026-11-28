"""Р5-T4C5R: лестница цикла 5 (R1 по М17 dev, p = 0,10), цепочка, контроль к2 и абляции — над готовыми ступенями `h1_steps`, `h22_core`, `h22_mkt`.

`apply` — одна ступень или контроль над входным рядом lf (ln F базы слота); `chain_run` — цепочка принятых ступеней над B0 с нуля (seed — перестановка входов для к2, drop — абляция).
Ступени и контроли слота считаются над одной базой слота; контроль, побитно равный ступени, отличной от базы, — ступень не принимается, флаг `ctl_identical` («контроль сохраняет механизм», класс № 218 (е)).
Треки geo и s42 у B0 совпадают (`run_in.load`), поэтому R1 получает один ряд дважды. Принимается только ступень слота, прошедшая R1 вместе со своими контролями; контроль в цепочку не входит.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c2 import final as FN, rule as R
from models_v2.gl3v.t4c5 import h1_core as H1C, h1_steps as H1S, h22_core as H22, h22_mkt as MK, ladder as LD, run_in as RI

N_PERM = 19


def score(ctx: dict, lf, strict: bool = True) -> dict:
    """М17 и D1 ряда на окне контекста: dev — `final.scores`; full — таблицы окна full (`t4c4.tabs`, единое определение М17)."""
    if ctx["scope"] == "dev":
        return FN.scores(ctx["key"], lf, strict)
    from models_v2.gl3v.t4c4 import tabs

    t = tabs.tables(ctx["key"], {"s": np.asarray(lf, float)}, "full")
    return {"m17": float(t["m17"]["s"]), "d1": float(t["d1"]["s"])}


def mhat_of(ctx: dict) -> np.ndarray:
    if "mhat" not in ctx:
        ctx["mhat"] = MK.mhat_walk(ctx["key"], ctx["steps"])[0]
    return ctx["mhat"]


def perm_mhat(ctx: dict, seed: int) -> np.ndarray:
    """к2 для Z2: ln M̂ — одно значение на дату — блоками по 22 даты общего календаря (без np.roll); привязка ко времени разрушена."""
    d = ctx["key"]["date"].to_numpy("datetime64[ns]")
    v = pd.Series(mhat_of(ctx)).groupby(d).first()
    return H1C.perm_blocks(v, seed).reindex(d).to_numpy(float)


def z1_perm(ctx: dict, lf: np.ndarray, seed: int) -> np.ndarray:
    """к2 для Z1 и Z1t(seed): якорь тот же, отклонение блоками по 22 строки внутри бумаги (seed 1…19)."""
    key = ctx["key"]
    a = H22.anchor_pit(key, lf)
    dp = H22.perm_dev(key, lf - a, seed=seed)
    return H22.shrink_walk(key, ctx["steps"], np.where(np.isfinite(dp), a + dp, lf), a, dp)[0]


def apply(ctx: dict, name: str, lf: np.ndarray, seed: int | None = None) -> np.ndarray:
    h, key, steps = ctx["h"], ctx["key"], ctx["steps"]
    if h in (1, 5):
        return H1S.run_step(name, RI.frame(key, lf), ctx["err"], seed=seed)[0]
    if name in ("Z1", "Z1t") and seed is not None:
        return z1_perm(ctx, lf, seed)
    if name in ("Z2", "Z2t") and seed is not None:
        return MK.z2_walk(key, steps, lf, perm_mhat(ctx, seed), lf)[0]
    fn = {"Z1": lambda: H22.z1_walk(key, steps, lf), "Z1t": lambda: H22.z1t_walk(key, steps, lf), "Z1c": lambda: H22.z1c_walk(key, steps, lf),
          "Z2": lambda: MK.z2_walk(key, steps, lf, mhat_of(ctx), lf), "Z2t": lambda: MK.z2t_walk(key, steps, lf, mhat_of(ctx), lf)}
    if name not in fn:
        raise KeyError(f"неизвестная ступень {name!r}")
    return fn[name]()[0]


def chain_run(ctx: dict, chain: list, drop: str | None = None, seed: int | None = None) -> np.ndarray:
    lf = ctx["b0"]
    for nm in chain:
        if nm != drop:
            lf = apply(ctx, nm, lf, seed)
    return lf


def slot_rows(ctx: dict, slot: str, name: str, ctls: tuple, pre: np.ndarray, strict: bool) -> tuple:
    """R1 ступени `name` против базы слота `pre` с её контролями и строки контролей (справочно); -> (записи, ряды)."""
    h, key = ctx["h"], ctx["key"]
    alt = apply(ctx, name, pre)
    cs = {c: apply(ctx, c, pre) for c in ctls}
    recs = {name: R.r1(key, h, pre, alt, pre, alt, cs, strict), **{c: R.r1(key, h, pre, v, pre, v, {}, strict) for c, v in cs.items()}}
    for nm, x in recs.items():
        x.update(slot=slot, name=nm, role="cand" if nm == name else "control", h=h, scale="O", accepted=False, reason=R.reasons(x))
    # контроль, побитно равный ступени, которая отличается от базы, — контроль сохраняет механизм (или β = 0 у обоих): ступень не принимается, флаг — в отчёт
    recs[name]["ctl_identical"] = [c for c, v in cs.items() if np.array_equal(v, alt) and not np.array_equal(alt, pre)]
    if recs[name]["ctl_identical"]:
        recs[name]["pass"] = False
    return recs, {name: alt, **cs}


def ladder(ctx: dict, strict: bool = True) -> dict:
    chain, rows, res = [], [], {}
    for slot, (name, _, ctls) in zip(("S1", "S2"), LD.SLOTS[ctx["h"]]):
        pre = chain_run(ctx, chain)
        recs, ser = slot_rows(ctx, slot, name, ctls, pre, strict)
        if recs[name]["pass"]:
            chain.append(name)
            recs[name]["accepted"] = True
        for x in recs.values():
            x["chain_after"] = "+".join(chain) or "B0"
        rows += list(recs.values())
        res.update(ser)
    return dict(chain=chain, rows=rows, res=res, final=chain_run(ctx, chain))


def c2k(ctx: dict, chain: list, f_score: dict, strict: bool = True, n_perm: int = N_PERM) -> dict:
    """n_perm прогонов цепочки на перестановленных входах (z — блоки 22 даты; отклонение — блоки 22 строки внутри бумаги; M̂ — блоки 22 даты); p = (1 + #{М17_перест ≤ М17_F})/(n + 1)."""
    m, d = [], []
    for sd in range(1, n_perm + 1):
        s = score(ctx, chain_run(ctx, chain, seed=sd), strict)
        m.append(s["m17"])
        d.append(s["d1"])
    n_m, n_d = int(sum(x <= f_score["m17"] for x in m)), int(sum(x <= f_score["d1"] for x in d))
    return dict(m17_perm=m, d1_perm=d, n_le=n_m, n_le_d1=n_d, p=(1 + n_m) / (n_perm + 1), p_d1=(1 + n_d) / (n_perm + 1))


def ablations(ctx: dict, chain: list, f_score: dict, strict: bool = True) -> list:
    rows = []
    for nm in chain[: len(LD.steps(ctx["h"]))]:
        s = score(ctx, chain_run(ctx, chain, drop=nm), strict)
        rows.append(dict(dropped=nm, m17=s["m17"], d1=s["d1"], delta_pct=100 * (s["m17"] / f_score["m17"] - 1), delta_pct_d1=100 * (s["d1"] / f_score["d1"] - 1)))
    return rows
