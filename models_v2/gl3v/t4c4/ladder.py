"""Р4-T4C4: лестница цикла 4 (карточка C4, шкала О) с правилом R1 по М17 dev (`t4c2.rule.r1`; пороги и p = 0,10 прежние).

Слоты по порядку: S1 (E1 и E2 — альтернативы против базы, победитель по `pick`) → S3 (E3 против базы слота; контроль E3s) → S4 (E4; контроль E4p) → S5 (E5; контроль E5p) →
S6 (E6 над принятой E3; иначе слот не исполняется; контроль E6p). База слота — цепочка принятых ступеней (h1 — с принятой в C2 D1) над B0 = канал с минимальным М17 dev.
Контроли E3s, E4p, E5p, E6p в цепочку не принимаются. Два трека: `geo` (решающий) и `s42` (условие (д)).
Возврат — dict(b0, chain, res, rows, final, pre, m17_ch, d1_ch, b0_d1_differs).
"""
from __future__ import annotations

from models_v2.gl3v.t4c2 import ladder as LD1, rule as R
from models_v2.gl3v.t4c4 import chain as C

SLOTS = [("S1", ["E1", "E2"]), ("S3", ["E3"]), ("S4", ["E4"]), ("S5", ["E5"]), ("S6", ["E6"])]
CTRL = {"E3": ["E3s"], "E4": ["E4p"], "E5": ["E5p"], "E6": ["E6p"]}
BASE_CHAIN = {1: ["D1"], 5: [], 22: []}


def runs(slot: str, chain: list) -> bool:
    """Слот S6 (E6) исполняется только над принятой E3."""
    return not (slot == "S6" and "E3" not in chain)


def eligible(recs: dict, cands: list) -> dict:
    """Кандидаты на принятие — только ступени слота, прошедшие R1; контроли (E3s, E4p, E5p, E6p) не принимаются."""
    return {nm: recs[nm] for nm in cands if recs[nm]["pass"]}


def ladder(fr, steps, ch: dict, h: int, aux: dict, strict: bool = True) -> dict:
    """ch = {'geo': {H, X, L}, 's42': {H, X, L}} (ln прогнозов шкалы О); aux — входы ступеней (`frame.aux_of`)."""
    b0, m17_ch, d1_ch = LD1.b0_of(fr, ch["geo"], strict)
    chain, res, rows, pre = list(BASE_CHAIN[h]), {v: {} for v in ch}, [], None
    run = lambda v, c: C.chain_run(fr, steps, ch[v], b0, c, aux)  # noqa: E731
    for slot, cands in SLOTS:
        if not runs(slot, chain):
            continue
        pre = {v: run(v, chain) for v in ch}
        names = list(dict.fromkeys(cands + [k for c in cands for k in CTRL.get(c, [])]))
        for nm in names:
            for v in ch:
                res[v][nm] = run(v, chain + [nm])
        recs = {}
        for nm in names:
            ctl = {k: res["geo"][k] for k in CTRL.get(nm, [])}
            x = R.r1(fr, h, pre["geo"], res["geo"][nm], pre["s42"], res["s42"][nm], ctl, strict)
            x.update(slot=slot, name=nm, role="cand" if nm in cands else "control", h=h, scale="O", accepted=False, reason=R.reasons(x))
            recs[nm] = x
            rows.append(x)
        win = R.pick(eligible(recs, cands), C.COMPLEX)
        if win:
            chain.append(win)
            recs[win]["accepted"] = True
        for x in recs.values():
            x["chain_after"] = "+".join(chain) or "B0"
    final = {v: run(v, chain) for v in ch}
    return dict(b0=b0, chain=chain, res=res, rows=rows, final=final, pre=pre, m17_ch=m17_ch, d1_ch=d1_ch, b0_d1_differs=bool(min(d1_ch, key=d1_ch.get) != b0))
