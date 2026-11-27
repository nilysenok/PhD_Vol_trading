"""Цикл 1 гибрида: контекст (кадр, шаги, каналы двух треков — геометрическое среднее зёрен и зерно 42), сборка ступеней, лестница с R1.

Шкала О: ступени P1, P1e, P1h, L1, L2. Шкала С (ворота П-1 провалены): все ступени; каналы пересчитаны по цели С множителем уровня
по закрытым парам (L1, ≥ 126 сессий) — одна и та же процедура для всех рядов шкалы.
Порядок слотов: B0 → P → X → L → W → U → D → G; база следующего слота — принятая ступень (или B0).
Контроль, не доказанный лучшим, принимается вместо ступени, если сам проходит R1 против базы (W1p — плацебо, не принимается).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_data as D, c1_m10 as M, c1_r1 as R, c1_stage as S

SLOTS = [("P", ["P1", "P1h"]), ("X", ["X1"]), ("L", ["L1", "L2"]), ("W", ["W1"]), ("U", ["U1"]), ("D", ["D1"]), ("G", ["G1"])]
CTRL = {"P1": ["P1e"], "P1h": ["P1e"], "X1": ["X1n"], "W1": ["W1s", "W1p"], "D1": ["D1r"]}
VALID_CTRL = {"P1e", "X1n", "W1s", "D1r"}
DIAG = {"W": ["W1n"], "U": ["U1o"]}
COMPLEX = {"P1": 2, "P1h": 3, "P1e": 1, "X1": 3, "X1n": 2, "L1": 1, "L2": 2, "W1": 4, "W1s": 3, "U1": 4, "D1": 4, "D1r": 3, "G1": 5}
FEATS = ["e", "xW", "xWs", "xWp", "z1", "z2", "z3", "xD", "xDr"]
ORDER = [n for _, c in SLOTS for n in c]
STATE_COLS = ["e", "xW", "xWs", "xWp", "z1", "z2", "z3", "xD", "xDr"]


def make_frame(h: int, scale: str, m10: pd.DataFrame | None) -> pd.DataFrame:
    fr = D.frame(h)
    if m10 is None:  # шкала О без ступеней M10
        return fr
    if scale == "C":
        fr = D.to_scale_c(fr, M.rvc_map(m10))
    fr = fr.merge(m10[["date", "ticker", "e", "xW", "xWs", "xWp", "z2", "z3", "xD", "xDr", "rvc"]], on=["date", "ticker"], how="left")
    fr["e"] = fr["e"].fillna(0).astype(int)
    h1 = D.h1_by_target()
    z1 = np.full(len(fr), np.nan)
    for t, g in fr.groupby("ticker"):
        z1[g.index] = np.log(g["rvc"].to_numpy(float)) - h1[t].reindex(pd.DatetimeIndex(g["date"])).to_numpy(float)
    fr["z1"] = z1
    pan = data.load("dev")[["date", "ticker", "rv_d0", "rv_w0", "rv_m0"]]
    fr = fr.merge(pan, on=["date", "ticker"], how="left")
    for c in ("rv_d0", "rv_w0", "rv_m0"):
        fr["ln_" + c[3:5]] = np.log(fr[c])
    return fr


def make_channels(fr: pd.DataFrame, steps: list, scale: str) -> dict:
    out = {}
    for v, names in (("geo", ("lh", "lx", "ll")), ("s42", ("lh", "lx42", "ll42"))):
        arr = [fr[k].to_numpy(float) for k in names]
        if scale == "C":
            arr = [S.level(fr, steps, a, "l1", S.MIN_POOL)[0] for a in arr]
        out[v] = dict(zip("HXL", arr))
    return out


def build(name: str, fr, steps, ch: dict, lfB, top=None, lf_d=None):
    """Ступень `name` на базе lfB (ln прогноза) с каналами ch (H, X, L). -> (ln F, журнал)."""
    g = lambda c: fr[c].to_numpy(float)  # noqa: E731
    L3, lml = np.c_[ch["H"], ch["X"], ch["L"]], 0.5 * (ch["X"] + ch["L"])
    if name in ("P1", "P1e", "P1h"):
        return S.pool(fr, steps, L3, {"P1": "fit", "P1e": "equal", "P1h": "hier"}[name])
    if name in ("X1", "X1n"):
        return S.xmix(fr, steps, ch["H"], lml, fr["e"].to_numpy(int), name == "X1")
    if name in ("L1", "L2"):
        return S.level(fr, steps, lfB, name.lower())
    if name in ("W1", "W1n", "W1s", "W1p"):
        col = {"W1": "xW", "W1n": "xW", "W1s": "xWs", "W1p": "xWp"}[name]
        return S.ridge(fr, steps, lfB, g(col)[:, None], use_s=name != "W1n")
    if name in ("U1", "U1o"):
        X = np.c_[g("xW"), g("z1"), g("z2"), g("z3")]
        H = np.c_[g("ln_d0"), g("ln_w0"), g("ln_m0")] if name == "U1o" else None
        return S.ridge(fr, steps, lfB, X, squares=(1, 2, 3), ortho=(1, H) if name == "U1o" else None)
    if name in ("D1", "D1r"):
        return S.ridge(fr, steps, lfB, g("xD" if name == "D1" else "xDr")[:, None])
    if name == "G1":
        return np.where(top, lf_d, lfB), []
    raise KeyError(name)


def chain_run(fr, steps, ch: dict, b0: str, chain: list, top=None, drop: str | None = None) -> np.ndarray:
    """Цепочка принятых ступеней с нуля (абляции, контроль C2): ln F. drop — исключённая ступень."""
    base, pre_d = ch[b0], None
    for nm in chain:
        if nm == drop:
            continue
        if nm == "D1":
            pre_d = base
        if nm == "G1":  # G1 = D1 в верхнем терциле, иначе база до D1
            if pre_d is not None:
                base = np.where(top, base, pre_d)
            else:
                base = np.where(top, build("D1", fr, steps, ch, base)[0], base)
            continue
        base = build(nm, fr, steps, ch, base)[0]
    return base


def ladder(fr, steps, ch: dict, h: int, scale: str, top=None, slots: tuple = ("P", "X", "L", "W", "U", "D", "G")) -> dict:
    """Лестница с R1. slots — активные слоты (шкала О при провале ворот: только P и L). -> dict(b0, chain, res, rows, logs, final)."""
    d1 = {k: D.d1_of(fr, ch["geo"][k]) for k in "HXL"}
    b0 = min(d1, key=d1.get)
    base = {v: ch[v][b0] for v in ch}
    res = {v: {} for v in ch}
    chain, rows, logs, pre_d = [], [], {}, None
    d1_b0 = d1[b0]
    for slot, cands in SLOTS:
        if slot not in slots:
            continue
        pre = dict(base)
        if slot == "D":
            pre_d = pre
        names = list(cands) + [k for c in cands for k in CTRL.get(c, [])] + DIAG.get(slot, [])
        for nm in dict.fromkeys(names):
            for v in ch:
                if nm == "G1":  # D1 всегда считан слотом D; вне верхнего терциля — база до D1
                    res[v][nm], lg = build(nm, fr, steps, ch[v], pre_d[v], top, res[v]["D1"])
                else:
                    res[v][nm], lg = build(nm, fr, steps, ch[v], pre[v])
                if v == "geo":
                    logs[nm] = lg
        elig, recs = {}, {}
        for nm in dict.fromkeys(names):
            ctl = {k: res["geo"][k] for k in CTRL.get(nm, [])}
            r = R.r1(fr, h, pre["geo"], res["geo"][nm], pre["s42"], res["s42"][nm], ctl)
            role = "cand" if nm in cands else ("control" if nm in VALID_CTRL or nm == "W1p" else "diag")
            r.update(slot=slot, name=nm, role=role, h=h, scale=scale, accepted=False, reason=R.reasons(r),
                     solo_adv_b0=float(1 - r["d1_alt"] / d1_b0))
            recs[nm] = r
            rows.append(r)
        for nm in cands:
            if recs[nm]["pass"]:
                elig[nm] = recs[nm]
            elif recs[nm]["base_pass"]:  # выигрыш у контроля не доказан: принимается контроль, если сам проходит R1 против базы
                for k in CTRL[nm]:
                    if k in VALID_CTRL and recs[k]["base_pass"]:
                        elig.setdefault(k, recs[k])
        win = R.pick(elig, COMPLEX)
        if win:
            chain.append(win)
            base = {v: res[v][win] for v in ch}
            recs[win]["accepted"] = True
        for r in recs.values():
            r["chain_after"] = "+".join(chain) or "B0"
    return dict(b0=b0, chain=chain, res=res, rows=rows, logs=logs, final=base, d1_ch=d1, pre_d=pre_d)


def to_ladder_series(fr, lf) -> pd.DataFrame:
    return D.series(fr, lf)
