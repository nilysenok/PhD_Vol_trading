"""Р8d-K1S: счёт ступени K1s (строгая замена K1, (133)) — те же слой, контроли, перестановки и справочные «модель + K1s», что у K1 (`t4k1.calc`, `t4k1.layer`, `t4k1.ctl`), но события — `t4k1s.events` (дата доступности — утверждение собранием).
Реестра и диска здесь нет; вызывается из `run` после сторожа регистрации. Варианты: K1 (= K1s), K1m1, K1p1, K1p (контроли (е)); K1v не повторяется."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1 import calc as C0, ctl as C, inp, layer as L
from models_v2.gl3v.t4k1s import events as E, ladder as LD

VARIANTS = ("K1", "K1m1", "K1p1", "K1p")
SpecMismatch = C0.SpecMismatch


def scope_inputs(scope: str, approval: bool = True) -> dict:
    """События строгого набора с датой доступности по утверждению и датами гэпа по календарю scope, календари, закрытия. `approval=False` — прежний K1 (только мутант теста)."""
    cal = inp.calendar(scope)
    return dict(cal=cal, cal_t=inp.cal_by_ticker(scope), strict=EV.with_gap(E.load(True, approval), cal), close=inp.closes(scope))


def g2_variants(key: pd.DataFrame, X: dict) -> dict:
    kk, cl = key[["date", "ticker", "tp"]].reset_index(drop=True), X["close"]
    return {"K1": EV.g2_rows(kk, X["strict"], cl), "K1m1": EV.g2_rows(kk, C.shift_gap(X["strict"], X["cal"], -1), cl),
            "K1p1": EV.g2_rows(kk, C.shift_gap(X["strict"], X["cal"], +1), cl), "K1p": EV.g2_rows(kk, C.placebo(X["strict"], X["cal_t"]), cl)}


def compute_full(h: int, name: str, log=print) -> dict:
    """Full принятого h: ряд K1s над базой main и справочный «модель + K1s» для сильнейшей точной `name` (выбрана на dev); календарь, события и закрытия — full."""
    inp.pin_check(tuple(f for b, f, _ in inp.BASES[h]))
    main = inp.base_ids(h, "main")[0]
    key = inp.base_key(h, main, "full")
    X = scope_inputs("full")
    g2 = EV.g2_rows(key[["date", "ticker", "tp"]].reset_index(drop=True), X["strict"], X["close"])
    lb0 = key["lb0"].to_numpy(float)
    C0.embedding_ok(lb0)
    u = dict(h=h, scope="full", base=main, key=key, g2=g2, lnf=L.apply(lb0, g2), n_rows=L.n_rows(g2), n_events=len(X["strict"]),
             ref=C0.ref_model(h, name, key, g2, "full", tuple(range(2017, 2026))), name=name)
    log(f"h{h} full K1s: база {main}, строк t⁺ = гэп {u['n_rows']}, справочно {name}")
    return u


def compute(h: int, scope: str = "dev", strict: bool = True, with_perm: bool = True, with_refs: bool = True, log=print, approval: bool = True) -> dict:
    """Единица h dev: ряды K1s и контроли над базой main, слой над простой, перестановки, справочные модели. Читает входы (PIN), ничего не пишет."""
    if scope != "dev":
        raise ValueError("compute — dev; full — compute_full")
    inp.pin_check(tuple(f for b, f, _ in inp.BASES[h]))
    main = inp.base_ids(h, "main")[0]
    key = inp.base_key(h, main, scope)
    inp.check_expected(h, main, key)
    X = scope_inputs(scope, approval)
    g2 = g2_variants(key, X)
    lb0 = key["lb0"].to_numpy(float)
    emb = C0.embedding_ok(lb0)
    ser = C0.series_of(lb0, g2)
    years = inp.D1.DEV_YEARS
    sc = {"B0": FN.scores(key, lb0, strict)} | {k: FN.scores(key, v, strict) for k, v in ser.items()}
    n_rows = {k: L.n_rows(v) for k, v in g2.items()}
    u = dict(h=h, scope=scope, base=main, key=key, g2=g2, ser=ser, scores=sc, n_rows=n_rows, n_events={"strict": len(X["strict"])}, emb=emb, years=list(years),
             executed=n_rows["K1"] >= LD.MIN_ROWS, simple=None, refs={}, perm={}, strongest=None)
    log(f"h{h} {scope}: база {main} М17 {sc['B0']['m17']:.5f}; строк t⁺ = гэп (K1s) {n_rows['K1']}, K1s {sc['K1']['m17']:.5f}; исполняется: {u['executed']}")
    if with_perm:
        for kind in ("C2k", "CTk"):
            u["perm"][kind] = C0.perm_control(key, lb0, X, kind, sc["K1"]["m17"], strict=strict)
            log(f"h{h} {scope}: {kind} p = {u['perm'][kind]['p']:.3f} (n = {LD.N_PERM})")
    for sid in inp.base_ids(h, "simple"):
        ks = inp.base_key(h, sid, scope)
        if not ks[["date", "ticker", "tp", "y"]].equals(key[["date", "ticker", "tp", "y"]]):
            raise SpecMismatch(f"h{h}: ключ простой версии {sid} ≠ ключу {main}")
        lbs = ks["lb0"].to_numpy(float)
        u["simple"] = dict(base=sid, lb0=lbs, lnf=L.apply(lbs, g2["K1"]), scores={"B0": FN.scores(key, lbs, strict), "K1": FN.scores(key, L.apply(lbs, g2["K1"]), strict)})
    if with_refs:
        u["refs"] = {n: C0.ref_model(h, n, key, g2["K1"], scope, years) for n in inp.MODELS_OF[h]}
        u["strongest"] = C0.strongest(u["refs"])
        log(f"h{h} {scope}: сильнейшая точная — {u['strongest']} ({u['refs'][u['strongest']]['m17_base']:.5f}), с K1s {u['refs'][u['strongest']]['m17']:.5f}")
    return u


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 посчитанной пары (для реестра); перестановки — среднее D1; `Ks` и X.* — собственный D1."""
    out = {k: u["scores"][k]["d1"] for k in VARIANTS}
    out.update({k: float(np.mean(v["d1_perm"])) for k, v in u["perm"].items()})
    if u["simple"]:
        out[LD.SIMPLE] = u["simple"]["scores"]["K1"]["d1"]
    out.update({f"X.{n}": r["d1"] for n, r in u["refs"].items()})
    return out
