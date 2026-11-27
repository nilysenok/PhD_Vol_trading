"""Цикл 2 гибрида: лестница h5 с правилом R1 по М17 dev (↺ 1) — слоты P → X → R → W → N → D → G (`chain.SLOTS`), база следующего слота — принятая ступень (или B0).

B0 — канал (H, X, L) с минимальным М17 dev (↺ 1: карточка называла D1; D1 печатается рядом, расхождение выбора — флаг `b0_d1_differs`).
Два трека: `geo` (геометрическое среднее зёрен) — решающий; `s42` (зерно 42) — условие (д). Контроль, не доказанный лучшим, принимается вместо ступени,
если сам проходит R1 против базы и входит в `VALID_CTRL`. Слот N — только над принятой R (иначе пропуск), при принятой W — пропуск.
Возврат — dict(b0, chain, res, rows, logs, final, pre_r, pre_d, m17_ch, d1_ch).
"""
from __future__ import annotations

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t4 import c1_data as D
from models_v2.gl3v.t4c2 import chain as C, rule as R

ALL_SLOTS = tuple(s for s, _ in C.SLOTS)


def b0_of(fr, chg: dict, strict: bool = True) -> tuple:
    """-> (имя канала, М17 dev по каналам, D1 dev по каналам). Выбор — минимум М17 dev."""
    L = evalq.align({k: D.series(fr, chg[k]) for k in "HXL"})
    mm, d1 = R.m17_dev(L, list("HXL"), strict), evalq.d1(L, list("HXL"), D.DEV_YEARS)
    return str(mm.idxmin()), {k: float(mm[k]) for k in "HXL"}, {k: float(d1[k]) for k in "HXL"}


def _skip(slot: str, chain: list) -> bool:
    if slot == "N":
        return "W1" in chain or "W1s" in chain or not any(x in C.R_NAMES for x in chain)
    return False


def ladder(fr, steps, ch: dict, h: int, scale: str, top=None, slots: tuple = ALL_SLOTS, strict: bool = True) -> dict:
    """ch = {'geo': {H, X, L}, 's42': {H, X, L}} (ln прогнозов шкалы `scale`)."""
    b0, m17_ch, d1_ch = b0_of(fr, ch["geo"], strict)
    base = {v: ch[v][b0] for v in ch}
    res, chain, rows, logs = {v: {} for v in ch}, [], [], {}
    pre_r, pre_d = None, None
    for slot, cands in C.SLOTS:
        if slot not in slots or _skip(slot, chain):
            continue
        pre = dict(base)
        over = next((x for x in chain if x in C.R_NAMES), "R1")
        if slot == "R":
            pre_r = pre
        if slot == "D":
            pre_d = pre
        names = list(dict.fromkeys(list(cands) + [k for c in cands for k in C.CTRL.get(c, [])]))
        for nm in names:
            for v in ch:
                if nm == "G1":  # D1 всегда считан слотом D; вне верхнего терциля — база до D1
                    res[v][nm], lg = C.build(nm, fr, steps, ch[v], pre_d[v], top, res[v]["D1"])
                else:
                    src_base = pre_r if nm in ("N1", "N1n") else pre
                    res[v][nm], lg = C.build(nm, fr, steps, ch[v], src_base[v], over=over)
                if v == "geo":
                    logs[nm] = lg
        recs = {}
        for nm in names:
            ctl = {k: res["geo"][k] for k in C.CTRL.get(nm, [])}
            r = R.r1(fr, h, pre["geo"], res["geo"][nm], pre["s42"], res["s42"][nm], ctl, strict)
            role = "cand" if nm in cands else ("control" if nm in C.VALID_CTRL or nm in ("W1p", "R1s", "N1n") else "diag")
            r.update(slot=slot, name=nm, role=role, h=h, scale=scale, accepted=False, reason=R.reasons(r),
                     over=over if nm in ("N1", "N1n") else "")
            recs[nm] = r
            rows.append(r)
        elig = {}
        for nm in cands:
            if recs[nm]["pass"]:
                elig[nm] = recs[nm]
            elif recs[nm]["base_pass"]:  # выигрыш у контроля не доказан: принимается контроль, если он допустим и сам проходит R1
                for k in C.CTRL.get(nm, []):
                    if k in C.VALID_CTRL and recs[k]["base_pass"]:
                        elig.setdefault(k, recs[k])
        win = R.pick(elig, C.COMPLEX)
        if win:
            chain.append(win)
            base = {v: res[v][win] for v in ch}
            recs[win]["accepted"] = True
        for r in recs.values():
            r["chain_after"] = "+".join(chain) or "B0"
    return dict(b0=b0, chain=chain, res=res, rows=rows, logs=logs, final=base, pre_r=pre_r, pre_d=pre_d, m17_ch=m17_ch, d1_ch=d1_ch,
                b0_d1_differs=bool(min(d1_ch, key=d1_ch.get) != b0))
