"""Р5-T4C6R: лестница цикла 6 (R1 по М17 dev, p = 0,10), цепочка, контроль к2, абляции — над готовыми ступенями (`run_steps`).

Слот: ступень, её простая версия (RBlin, AG0, ZYpool; допустимый контроль) и контроли (плацебо; CL) считаются над одной базой слота. R1 ступени идёт против простой версии и контролей слота,
R1 простой версии — против контролей слота. Принимается ступень, если прошла R1; иначе простая версия, если прошла она («проще», карточки «Условие принятия»; в отчёт — «вклад ML не показан»).
Контроль, побитно равный ступени, отличной от базы, — ступень не принимается, флаг `ctl_identical` («контроль сохраняет механизм», класс № 218 (е)). Контроль в цепочку не входит.
"""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.t4c2 import rule as R
from models_v2.gl3v.t4c5 import run_chain as RC5
from models_v2.gl3v.t4c6 import ladder as LD, run_steps as ST

N_PERM = 19
score = RC5.score


def chain_run(ctx: dict, chain: list, drop: str | None = None, seed: int | None = None, base=None, swap: dict | None = None) -> np.ndarray:
    """Цепочка принятых ступеней над B0 (или `base`) с нуля; drop — абляция; swap — замена имени ступени (справочные абляции признаков RB)."""
    lf = ctx["b0"] if base is None else base
    for nm in chain:
        if nm != drop:
            lf = ST.apply(ctx, (swap or {}).get(nm, nm), lf, seed)
    return lf


def _row(ctx: dict, slot: str, name: str, role: str, pre, ser: dict, ctls: list, strict: bool) -> dict:
    h = ctx["h"]
    x = R.r1(ctx["key"], h, pre, ser[name], pre, ser[name], {c: ser[c] for c in ctls}, strict)
    x.update(slot=slot, name=name, role=role, h=h, scale="O", accepted=False, reason=R.reasons(x))
    x["ctl_identical"] = [c for c in ctls if np.array_equal(ser[c], ser[name]) and not np.array_equal(ser[name], pre)]
    if x["ctl_identical"]:
        x["pass"] = False
    return x


def slot_rows(ctx: dict, k: int, pre: np.ndarray, strict: bool) -> tuple:
    """-> (записи слота, ряды слота, принятое имя или None)."""
    h = ctx["h"]
    names = LD.slot_names(h, k)
    ser = {n: ST.apply(ctx, n, pre) for n in names}
    cand, simple = names[0], LD.simple_of(h, names[0])
    rows = {cand: _row(ctx, f"S{k + 1}", cand, "cand", pre, ser, LD.ctls_of(h, cand), strict)}
    if simple:
        rows[simple] = _row(ctx, f"S{k + 1}", simple, "simple", pre, ser, LD.ctls_of(h, simple), strict)
    for c in LD.plac_of(h, cand):
        rows[c] = _row(ctx, f"S{k + 1}", c, "control", pre, ser, [], strict)
    acc = cand if rows[cand]["pass"] else (simple if simple and rows[simple]["pass"] else None)
    if acc:
        rows[acc]["accepted"] = True
    return list(rows.values()), ser, acc


def ladder(ctx: dict, strict: bool = True) -> dict:
    chain, rows, res, cur = [], [], {}, ctx["b0"]
    for k in range(len(LD.SLOTS[ctx["h"]])):
        recs, ser, acc = slot_rows(ctx, k, cur, strict)
        if acc:
            chain.append(acc)
            cur = ser[acc]
        for x in recs:
            x["chain_after"] = "+".join(chain) or "B0"
        rows += recs
        res.update(ser)
    return dict(chain=chain, rows=rows, res=res, final=cur)


def c2k(ctx: dict, chain: list, f_score: dict, strict: bool = True, n_perm: int = N_PERM) -> dict | None:
    """n_perm прогонов цепочки на перестановленных входах (seed 1…19); p = (1 + #{М17_перест ≤ М17_F})/(n + 1). Нет переставляемой ступени (только ZY, ZYpool) — None."""
    if not any(ST.permutable(n) for n in chain):
        return None
    m, d = [], []
    for sd in range(1, n_perm + 1):
        s = score(ctx, chain_run(ctx, chain, seed=sd), strict)
        m.append(s["m17"])
        d.append(s["d1"])
    n_m, n_d = int(sum(x <= f_score["m17"] for x in m)), int(sum(x <= f_score["d1"] for x in d))
    return dict(m17_perm=m, d1_perm=d, n_le=n_m, n_le_d1=n_d, p=(1 + n_m) / (n_perm + 1), p_d1=(1 + n_d) / (n_perm + 1))


def ablations(ctx: dict, chain: list, f_score: dict, strict: bool = True) -> list:
    rows = []
    for nm in chain[: len(LD.SLOTS[ctx["h"]])]:
        s = score(ctx, chain_run(ctx, chain, drop=nm), strict)
        rows.append(dict(dropped=nm, m17=s["m17"], d1=s["d1"], delta_pct=100 * (s["m17"] / f_score["m17"] - 1), delta_pct_d1=100 * (s["d1"] / f_score["d1"] - 1)))
    return rows


def diag_series(ctx: dict, chain: list) -> dict:
    """Справочные абляции (`ladder.DIAG`): h1 — цепочка над L вместо B0; h5 при принятой RB — RB без признаков 6–7 и без признака 3. Не влияют на выбор."""
    h, out = ctx["h"], {}
    if h == 1 and chain:
        out["F.ablD1"] = chain_run(ctx, chain, base=ctx["comp"]["L"])
    if h == 5 and "RB" in chain:
        out["F.ablRB67"] = chain_run(ctx, chain, swap={"RB": "RB:no67"})
        out["F.ablRB3"] = chain_run(ctx, chain, swap={"RB": "RB:no3"})
    return out
