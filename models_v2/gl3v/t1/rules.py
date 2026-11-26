"""T1: правило выбора на dev (карточка разд. 4). Δ = (1 − Q_A/Q_B)·100; Q — D1 по 2017–2021."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.t1 import spec


def losses(frames: dict) -> pd.DataFrame:
    return evalq.align({k: v for k, v in frames.items()})


def metrics(L: pd.DataFrame, base: str, alt: str, h: int) -> dict:
    """Δ_dev, устойчивость по годам и бумагам, односторонний DM (A лучше B), по одной паре."""
    qa, qb = float(evalq.d1(L, [alt]).iloc[0]), float(evalq.d1(L, [base]).iloc[0])
    ya, yb = evalq.by_year(L, [alt])[alt], evalq.by_year(L, [base])[base]
    tk = evalq.by_ticker(L, [base, alt])
    d = stats.dm(L, base, alt, h)
    return {"Qa": qa, "Qb": qb, "delta": evalq.rel_adv(qa, qb), "better_years": int((ya < yb).sum()),
            "worst_pct": float(((ya / yb - 1) * 100).max()), "ticker_better": int((tk[alt] < tk[base]).sum()),
            "t_nw": d["nw"]["t"], "p1": d["nw"]["p1"], "p1_rev": 1.0 - d["nw"]["p1"],
            "year_delta": {int(y): float(evalq.rel_adv(ya[y], yb[y])) for y in ya.index}}


def conditions(m: dict, p_holm: float, ctrl_delta: float | None, neigh: float | None) -> dict:
    """Условия 1–6 и путь устойчивости для одного варианта."""
    path1 = m["better_years"] >= 3 and m["worst_pct"] <= 5.0
    path2 = m["delta"] >= 2.0 and p_holm <= 0.05 and m["worst_pct"] <= 15.0
    c = {"c1_size": m["delta"] >= 0.5, "c2_years": bool(path1 or path2), "path": 1 if path1 else (2 if path2 else 0),
         "c3_tickers": m["ticker_better"] >= 11, "c4_dm": p_holm <= 0.10,
         "c5_plateau": True if neigh is None else neigh >= 0.5 * m["delta"] and np.sign(neigh) == np.sign(m["delta"]),
         "c6_control": True if ctrl_delta is None else not (m["delta"] > 0 and ctrl_delta >= 0.5 * m["delta"])}
    c["accepted"] = all(c[k] for k in ("c1_size", "c2_years", "c3_tickers", "c4_dm", "c5_plateau", "c6_control"))
    return c


def stage_table(stage: str, L: pd.DataFrame, base: str, names: list, h: int, ctrl: dict) -> pd.DataFrame:
    """Таблица ступени: метрики, Холм по числу вариантов, условия; ctrl — {имя: Δ контроля (или None)}."""
    ms = {n: metrics(L, base, n, h) for n in names}
    p = np.array([ms[n]["p1"] for n in names])
    ph = stats.holm(p) if len(names) > 1 else p
    rows = []
    for n, pa in zip(names, ph):
        neigh = None
        if n in spec.AXES:
            cand = [ms[x]["delta"] for x in spec.AXES[n] if x in ms]
            neigh = max(cand) if cand else None
        c = conditions(ms[n], float(pa), ctrl.get(n), neigh)
        rows.append({"stage": stage, "variant": n, "h": h, "base": base, **{k: v for k, v in ms[n].items() if k != "year_delta"},
                     "p_holm": float(pa), "ctrl_delta": ctrl.get(n), "neigh_delta": neigh, **c})
    return pd.DataFrame(rows)


def pick(tab: pd.DataFrame, stage: str):
    """Из прошедших — самый простой в пределах 0,5 п.п. от лучшего Δ (порядок простоты карточки). None — не принята."""
    ok = tab[tab["accepted"]]
    if ok.empty:
        return None
    lim = ok["delta"].max() - 0.5
    cand = set(ok[ok["delta"] >= lim]["variant"])
    return next(v for v in spec.SIMPLE[stage] if v in cand)


def chain_keep(stage: str, m: dict, c: dict) -> tuple:
    """Фаза Б: ступень остаётся, если условия 1, 2, 3, 6 и односторонний DM p ≤ 0,10 без Холма; К2 — исключается,
    только если хуже на ≥ 0,5 % и обратный DM p ≤ 0,10 (К1 безусловно). Возвращает (оставить, причина)."""
    if stage == "K1":
        return True, "безусловно [В]"
    if stage == "K2":
        bad = m["delta"] <= -0.5 and m["p1_rev"] <= 0.10
        return (not bad), ("хуже на ≥0,5 % и обратный DM p≤0,10" if bad else "не вредит")
    fails = [k for k in ("c1_size", "c2_years", "c3_tickers", "c6_control") if not c[k]]
    if m["p1"] > 0.10:
        fails.append("dm_p>0,10")
    return (not fails), ("; ".join(fails) if fails else "условия 1,2,3,6 и DM")
