"""Р7-K11A, K11A-3/4: счёт dev цикла 11А h1 (шкала О) — ряды ступеней, правило принятия карточки (разд. 5), итог F, механизмы, к2. Реестра и диска здесь нет; вызывается из `run11a` после сторожа регистрации.

Правило (объявлено до счёта; B0 = HG):
1. HGN принимается, если R1 (а)–(д) против B0 и (е): по точке лучше HGNp (`stat10.r1_row`, R1 — `t4c9.stat9.r1` без изменений: DM по STAT_CARD, p = 0,10, зерно 42).
2. A3N принимается вместо HGN, только если сама проходит R1 (а)–(е) против B0 (контроль A3Np) И лучше HGN по DM с p < 0,10 (односторонний, STAT_CARD); если HGN не принята — при R1 (а)–(е) против B0.
3. Иначе F ≡ B0. Строки механизма (`ladder11a.MECH`: A3 к HH½, INL к LIN, ступени к абляциям и т. д.) печатаются всегда, в решение не входят.
к2 — 19 блочных перестановок входов корректора (`t4c10.perm10`: целые строки матрицы X, блок 22 сессии внутри бумаги, seed 1…19), цепочка пересчитывается целиком под R; считается отдельной командой для HGN и A3N
(в решение не входит; рядом с ступенью). Параллелизма нет (LightGBM после fork небезопасен)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c10 import perm10 as PM, stat10 as S
from models_v2.gl3v.t4c11a import ladder11a as LD, ser11a as SE
from models_v2.gl3v.t4c2 import final as FN


def snaps_table(sn: list) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in s.items() if k != "G"} | {"g_mean": {k: float(np.mean(v)) if v else float("nan") for k, v in s["G"].items()}.__repr__()} for s in sn])


def decide(rows: dict, p_a3n_hgn: float) -> str | None:
    """Правило карточки разд. 5 по готовым R1-строкам: -> "HGN" | "A3N" | None (F ≡ B0)."""
    hg, a3 = rows["HGN"]["pass"], rows["A3N"]["pass"]
    if hg and a3:
        return "A3N" if p_a3n_hgn < S.P_MAX else "HGN"
    return "HGN" if hg else ("A3N" if a3 else None)


def chain_lnf(fr: dict, chain: str, perm_seed: int | None = None) -> np.ndarray:
    """ln F цепочки `chain` (HGN | A3N) на переставленных входах корректора, если задан seed к2."""
    X = fr["X"] if perm_seed is None else PM.perm_rows(fr["X"], fr["tk"], perm_seed)
    return SE.h1_series(fr, X, want=(chain,))[0][chain]


def c2k(fr: dict, chain: str, f_score: dict, strict: bool = True, n: int = LD.N_PERM) -> dict:
    return PM.c2k(lambda sd: FN.scores(fr["key"], chain_lnf(fr, chain, sd), strict), f_score, n) | dict(chain=chain, m17_f=f_score["m17"], d1_f=f_score["d1"])


def compute(fr: dict, strict: bool = True, log=print) -> dict:
    ser, sn = SE.h1_series(fr)
    ser["C1k"] = fr["c1k"]
    rows = {s: S.r1_row(fr, ser, s, LD.CTLS[s][0], LD.CTLS[s][1], strict, "S1" if s == "HGN" else "S2") for s in LD.ORDER}
    dm = S.compare(fr["key"], 1, ser["HGN"], ser["A3N"])
    acc = decide(rows, dm["p_dm"])
    for nm in rows:
        rows[nm]["accepted"] = nm == acc
    ser["F"] = ser[acc or "B0"]
    sc = {k: FN.scores(fr["key"], v, strict) for k, v in ser.items()}
    mech = {f"{a}|{b}": S.compare(fr["key"], 1, ser[b], ser[a]) for a, b in LD.MECH}
    log(f"F = {acc or 'B0'}; " + ", ".join(f"{k} {v['m17']:.5f}" for k, v in sc.items() if k in ("B0", "HH", "HGN", "A3N", "F")))
    col = {"hh": fr["hh"], "b0c8": fr["b0c8"], "lin": fr["lin"], "hg": fr["hg"], "lk": fr["lk"], "X": np.asarray(fr["X"], float)}
    return dict(h=1, scale="O", b0="B0", f_name=acc or "B0", accepted=acc is not None, s1=acc, rows=rows, mech=mech, dm_a3n_hgn=dm, series=ser, scores=sc, f_score=sc["F"],
                snaps={k: snaps_table(v) for k, v in sn.items()}, col=col, cols=list(fr["cols"]), n_rows=len(fr["key"]), n_in=fr["n_in"], key=pd.DataFrame(fr["key"][["date", "ticker", "y", "tp"]]).copy())


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 dev посчитанных пар; G — диагностика без числа, C2k — отдельно (`c2_value`)."""
    return {k: v["d1"] for k, v in u["scores"].items() if k in LD.IDS}


def c2_value(c2s: dict, f_name: str) -> float:
    """D1 к2 для реестра: среднее D1 перестановок принятой цепочки; ничего не принято — цепочка основного кандидата HGN."""
    return float(np.mean(c2s[f_name if f_name in c2s else "HGN"]["d1_perm"]))
