"""Р7-K9, K9-4: счёт dev одного h цикла 9 — ступени, правила принятия карточек (разд. 3), итог F, к2. Реестра и диска здесь нет; вызывается из `run9` после сторожа регистрации.

Правила (карточки C9): h1 — HG1 принят при R1 (а)–(д) против B0 = HH½ и (е) по точке лучше HG1p; h5 — F5c против B0 = P5½ ((е): лучше F5cp и F5cL); при принятом F5c условная ступень F5cs против F5c ((е): лучше F5csp),
при принятии — проверка упрощения (42) F5cs → F5c (простая версия — F5c, точная по (92) — F5cs; итог F = F5cs); h22 — HS22 против M22 ((е): лучше HS22p и HS22L). Ничего не принято — F ≡ B0.
Пометки: «время доказано» — DM против контроля «тот же уровень» p < 0,10; «внутренняя M10-поправка h1 работает в h5» — DM F5c против A1 p < 0,10 (печатаются всегда, в решение не входят).
к2 — перестановки источника блоками по 22 (`perm9`): 99 для цепочки без R, 19 с F5cs; только если F ≠ B0."""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c9 import ladder9 as LD, perm9 as PM, procr9 as PR, stat9 as S, stupeni as ST

S1 = {1: "HG1", 5: "F5c", 22: "HS22"}
_CTX: dict = {}


def with_state(fr: dict) -> dict:
    """Кадр h5 с PIT-состоянием σ (`stupeni.pit_state_sigma`)."""
    if "state" in fr:
        return fr
    st, _ = ST.pit_state_sigma(fr["tk"], fr["d"], fr["tp"], fr["y"])
    return {**fr, "state": st}


def chain_lnf(fr: dict, f: str) -> np.ndarray:
    """ln F принятой цепочки `f` на кадре (в том числе переставленном для к2)."""
    if f == "HG1":
        return ST.hg1(fr)
    if f == "F5cs":
        return PR.walk(fr, fr["hh"], fr["state"])[0]
    if f == "F5c":
        return ST.f5c(fr["b0"], fr["hh"])
    if f == "HS22":
        return ST.hs22(fr)
    raise ValueError(f"цепочка {f!r} не определена")


def _perm_score(args) -> dict:
    sd, f, strict = args
    fr = _CTX["fr"]
    return FN.scores(fr["key"], chain_lnf(PM.permuted_frame(fr, sd), f), strict)


def c2k(fr: dict, f: str, f_score: dict, strict: bool = True, procs: int = 1, n: int | None = None) -> dict:
    n = (PM.N_PERM["R"] if f == "F5cs" else PM.N_PERM["plain"]) if n is None else n
    _CTX["fr"] = fr
    if procs > 1:
        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(_perm_score, [(sd, f, strict) for sd in range(1, n + 1)])
    else:
        res = [_perm_score((sd, f, strict)) for sd in range(1, n + 1)]
    it = iter(res)
    out = PM.c2k(lambda sd: next(it), f_score, n)
    _CTX.clear()
    return out


def r1_row(fr: dict, ser: dict, name: str, base: str, ctls: tuple, strict: bool, slot: str) -> dict:
    x = S.r1(fr["key"], fr["h"], ser[base], ser[name], {k: ser[k] for k in ctls}, strict)
    x.update(slot=slot, name=name, base=base, h=fr["h"], ctls=list(ctls), accepted=False)
    return x


def compute(fr: dict, strict: bool = True, with_c2: bool = True, procs: int = 1, log=print) -> dict:
    h = fr["h"]
    ser = {"B0": fr["b0"], "C1k": fr["c1k"], **ST.ladder_series(fr)}
    s1 = S1[h]
    base, ctls = LD.CTLS[h][s1]
    rows, snaps, simp = {}, {}, None
    rows[s1] = r1_row(fr, ser, s1, base, ctls, strict, "S1")
    acc = s1 if rows[s1]["pass"] else None
    rows[s1]["accepted"] = acc is not None
    f, s2 = (acc or "B0"), None
    if h == 5 and acc:
        fr = with_state(fr)
        ser["F5cs"], sn = PR.f5cs(fr)
        snaps["F5cs"] = PR.snaps_table(sn)
        ser["F5csp"], sn = PR.f5csp(fr)
        snaps["F5csp"] = PR.snaps_table(sn)
        base2, ctls2 = LD.CTLS[5]["F5cs"]
        rows["F5cs"] = r1_row(fr, ser, "F5cs", base2, ctls2, strict, "S2")
        rows["F5cs"]["accepted"] = bool(rows["F5cs"]["pass"])
        if rows["F5cs"]["pass"]:
            f, s2 = "F5cs", "F5cs"
            simp = dict(name="F5c", exact="F5cs", **S.simplify(fr["key"], h, ser["F5cs"], ser["F5c"]))
    ser["F"] = ser[f]
    sc = {k: FN.scores(fr["key"], v, strict) for k, v in ser.items()}
    c2 = None
    if with_c2 and f != "B0":
        log(f"h{h}: F = {f}, к2: {PM.N_PERM['R'] if f == 'F5cs' else PM.N_PERM['plain']} перестановок")
        c2 = c2k(fr, f, sc["F"], strict, procs)
    notes = marks(fr, ser, rows)
    col = {k: np.asarray(fr[k], float) for k in ("b0", "hh", "p1", "p5") if k in fr} | ({"cls": np.asarray(fr["cls"], float)} if "cls" in fr else {})
    return dict(h=h, scale="O", b0="B0", f_name=f, accepted=f != "B0", s1=acc, s2=s2, rows=rows, simplify=simp, series=ser, scores=sc, f_score=sc["F"], c2=c2, snaps=snaps, marks=notes, col=col,
                n_rows=len(fr["key"]), n_in=fr["n_in"], key=pd.DataFrame(fr["key"][["date", "ticker", "y", "tp"]]).copy())


def marks(fr: dict, ser: dict, rows: dict) -> dict:
    """Пометки механизма (печатаются всегда): время (против «тот же уровень») и вклад M10 (h5: F5c против A1)."""
    h, out = fr["h"], {}
    r = rows[S1[h]]
    lvl = {1: None, 5: "F5cL", 22: "HS22L"}[h]
    if lvl:
        c = r["ctl"][lvl]
        out["time"] = dict(p=c["p"], proven=c["p"] < S.P_MAX, adv=c["adv"])
    if h == 5:
        cm = S.compare(fr["key"], h, ser["A1"], ser["F5c"])
        out["m10"] = dict(p=cm["p_dm"], works=cm["p_dm"] < S.P_MAX, adv=cm["adv"])
    return out


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 dev посчитанных пар; к2 — среднее D1 перестановок; не посчитанные условные пары отсутствуют; G — диагностика без числа."""
    out = {k: v["d1"] for k, v in u["scores"].items()}
    if u["c2"] is not None:
        out["C2k"] = float(np.mean(u["c2"]["d1_perm"]))
    return out
