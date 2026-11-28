"""Р4-T4C3: лестница цикла 3 (карточка C3, шкала О) с правилом R1 по М17 dev (`t4c2.rule.r1`, пороги и p = 0,10 прежние).

Слоты по порядку: A (A1 и A2 — оба против B0; победитель по `pick`) → A3 (A3a, A3b против базы слота; контроль A3c — постоянный вес той же формы) → A4 (медиана) →
A5 (только при принятой A4) → A6 (режим). База следующего слота — принятая ступень (или B0). Контроль, не доказанный лучшим, принимается вместо ступени, если сам проходит R1
против базы и входит в `VALID_CTRL` (A1e, A2e); A4s, A5n, A6p, A3c — не принимаются. Два трека: `geo` (решающий) и `s42` (условие (д)).
Возврат — dict(b0, chain, res, rows, logs, final, pre, m17_ch, d1_ch, b0_d1_differs).
"""
from __future__ import annotations

from models_v2.gl3v.t4c2 import ladder as LD1, rule as R
from models_v2.gl3v.t4c3 import chain as C

SLOTS = [("A", ["A1", "A2"]), ("A3", ["A3a", "A3b"]), ("A4", ["A4"]), ("A5", ["A5"]), ("A6", ["A6"])]
CTRL = {"A1": ["A1e"], "A2": ["A2e"], "A3a": ["A3c"], "A3b": ["A3c"], "A4": ["A4s"], "A5": ["A5n"], "A6": ["A6p"]}
VALID_CTRL = {"A1e", "A2e"}


def series_of(fr, steps, comp: dict, b0: str, chain: list, nm: str, r):
    """ln F ступени/контроля `nm` поверх цепочки `chain`; A3c — фиксированный w той формы, что у последней смеси цепочки."""
    if nm == "A3c":
        nm = "A1" if C.form_of(chain) == "arith" else "A2"
    return C.chain_run(fr, steps, comp, b0, chain + [nm], r)


def _role(nm: str, cands: list) -> str:
    return "cand" if nm in cands else ("control" if nm in VALID_CTRL or nm in ("A4s", "A5n", "A6p") else "diag")


def ladder(fr, steps, ch: dict, h: int, r, strict: bool = True) -> dict:
    """ch = {'geo': {H, X, L}, 's42': {H, X, L}} (ln прогнозов шкалы О)."""
    b0, m17_ch, d1_ch = LD1.b0_of(fr, ch["geo"], strict)
    res, chain, rows, logs, pre = {v: {} for v in ch}, [], [], {}, None
    for slot, cands in SLOTS:
        if slot == "A5" and "A4" not in chain:
            continue
        pre = {v: C.chain_run(fr, steps, ch[v], b0, chain, r) for v in ch}
        names = list(dict.fromkeys(cands + [k for c in cands for k in CTRL[c]]))
        for nm in names:
            for v in ch:
                res[v][nm] = series_of(fr, steps, ch[v], b0, chain, nm, r)
        recs = {}
        for nm in names:
            ctl = {k: res["geo"][k] for k in CTRL.get(nm, [])}
            x = R.r1(fr, h, pre["geo"], res["geo"][nm], pre["s42"], res["s42"][nm], ctl, strict)
            x.update(slot=slot, name=nm, role=_role(nm, cands), h=h, scale="O", accepted=False, reason=R.reasons(x))
            recs[nm] = x
            rows.append(x)
        elig = {}
        for nm in cands:
            if recs[nm]["pass"]:
                elig[nm] = recs[nm]
            elif recs[nm]["base_pass"]:  # выигрыш у контроля не доказан: принимается допустимый контроль, если сам проходит R1 против базы
                for k in CTRL[nm]:
                    if k in VALID_CTRL and recs[k]["base_pass"]:
                        elig.setdefault(k, recs[k])
        win = R.pick(elig, C.COMPLEX)
        if win:
            chain.append(win)
            recs[win]["accepted"] = True
        for x in recs.values():
            x["chain_after"] = "+".join(chain) or "B0"
    final = {v: C.chain_run(fr, steps, ch[v], b0, chain, r) for v in ch}
    return dict(b0=b0, chain=chain, res=res, rows=rows, logs=logs, final=final, pre=pre, m17_ch=m17_ch, d1_ch=d1_ch,
                b0_d1_differs=bool(min(d1_ch, key=d1_ch.get) != b0))
