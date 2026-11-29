"""Р6-K8D, K8-4: счёт dev одного h цикла 8 (шкала О) — ступени, правила принятия карточек C8 (разд. 3), итог F, к2. Реестра и диска здесь нет.

`compute(ctx)` вызывается из `run` после сторожа регистрации. ctx: h, key (date, ticker, y, tp), tk (коды бумаг), d, tp, y, col (ln-ряды кадра), c1k (ln, ряд единицы).
Правила (карточки): h1 — HH принят при R1 (а)–(е) против B0 и контролях HH½, HHk, HHp; иначе HH½ (контроли HHk½, HH½p); HHi — над принятым, R1 против его выхода;
h5 — улучшение: ANC-L, ANC-Ly, P5½ против B0 = ANC с плацебо, F — наименьший М17 среди прошедших; иначе упрощение (42) по цепочке ANC -> ANC-L -> ANC-Ly -> P5½ до первого
непрошедшего (потеря М17 ≤ 0,5 %, верхняя граница 90 % ≤ 1,0 %; граница — блочный бутстрап `stats.boot_ci`, ↺ уточняется в K8-5), F — наименьший М17 среди ANC и прошедших;
h22 — P22 (контроли M22, P22p), иначе M22 (M22p); HK22 над принятым (HK22p). Ворот замены нет (вход слота = B0). Ничего не принято — F ≡ B0.
к2 — 19 перестановок блоками по 22 сессии бумаги (`run_perm`), только если F ≠ B0."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import stats
from models_v2.gl3v.t4c2 import final as FN, rule as R
from models_v2.gl3v.t4c8 import run_perm as RP, run_steps as ST

LOSS_MAX, UPPER_MAX = 0.5, 1.0                  # правило (42), проценты
SIMPLIFY_H5 = ("ANC-L", "ANC-Ly", "P5½")


def r1_row(ctx: dict, ser: dict, name: str, base: str, ctls: tuple, strict: bool, slot: str) -> dict:
    x = R.r1(ctx["key"], ctx["h"], ser[base], ser[name], ser[base], ser[name], {k: ser[k] for k in ctls}, strict)
    x.update(slot=slot, name=name, base=base, h=ctx["h"], scale="O", ctls=list(ctls), reason=R.reasons(x), accepted=False)
    return x


def run_steps(steps: dict, ser: dict, rfit: dict, cores: dict) -> None:
    for name, fn in steps.items():
        ser[name], rf, core = fn()
        if rf is not None:
            rfit[name] = rf
        if core is not None:
            cores[name] = core


def simplify(ctx: dict, ser: dict, name: str, strict: bool) -> dict:
    """Правило (42): потеря М17 к базе и верхняя граница 90 % (процентов), по блочному бутстрапу пула."""
    sc = FN.scores(ctx["key"], ser[name], strict)["m17"], FN.scores(ctx["key"], ser["B0"], strict)["m17"]
    L = R._L(ctx["key"], {"B": ser["B0"], "X": ser[name]})
    up = -stats.boot_ci(L, "X", "B", ctx["h"])["rel_lo90"]
    loss = 100 * (sc[0] / sc[1] - 1)
    return dict(name=name, loss_pct=float(loss), upper90_pct=float(up), **{"pass": bool(loss <= LOSS_MAX and up <= UPPER_MAX)})


def decide(ctx: dict, ser: dict, sc: dict, strict: bool) -> tuple:
    """-> (строки R1, принятая ступень S1 | None, строки (42)). h5 возвращает улучшение или None."""
    h, rows, acc = ctx["h"], [], None
    order = {1: ("HH", "HH½"), 5: ("ANC-L", "ANC-Ly", "P5½"), 22: ("P22", "M22")}[h]
    for nm in order:
        r = r1_row(ctx, ser, nm, "B0", ST.CTLS[h][nm], strict, "S1")
        rows.append(r)
        if h != 5 and acc is None and r["pass"]:
            acc = nm
    if h == 5:
        ok = [r["name"] for r in rows if r["pass"]]
        acc = min(ok, key=lambda n: sc[n]["m17"]) if ok else None
    for r in rows:
        r["accepted"] = r["name"] == acc
    simp = []
    if h == 5 and acc is None:
        for nm in SIMPLIFY_H5:
            s = simplify(ctx, ser, nm, strict)
            simp.append(s)
            if not s["pass"]:
                break
    return rows, acc, simp


def final_name(ctx: dict, ser: dict, sc: dict, acc, simp: list, strict: bool, rows: list) -> tuple:
    """-> (F: имя ряда, ступень S2 принята?). Условная ступень S2 (HHi, HK22) проверяется над принятым S1."""
    h = ctx["h"]
    if h == 5:
        pool_ = ["B0"] + [s["name"] for s in simp if s["pass"]]
        return (acc or min(pool_, key=lambda n: sc[n]["m17"])), False
    if acc is None:
        return "B0", False
    s2 = {1: "HHi", 22: "HK22"}[h]
    if s2 not in ser:
        return acc, False
    r = r1_row(ctx, ser, s2, acc, ST.CTLS[h][s2], strict, "S2")
    rows.append(r)
    r["accepted"] = bool(r["pass"])
    return (s2 if r["pass"] else acc), bool(r["pass"])


def chain_of(ctx: dict, col: dict, acc, f: str) -> dict:
    """Ступени, пересчитываемые к2 для итога F: S1 (и S2 поверх), на переданных столбцах `col`."""
    h, ser, rfit, cores = ctx["h"], {}, {}, {}
    run_steps({k: v for k, v in ST.S1[h](ctx, col).items() if k == acc}, ser, rfit, cores)
    if f != acc:
        run_steps({k: v for k, v in ST.S2[h](ctx, col, ser, acc).items() if k == f}, ser, rfit, cores)
    return ser


def compute(ctx: dict, strict: bool = True, with_c2: bool = True, log=print) -> dict:
    h, col = ctx["h"], ctx["col"]
    ser, rfit, cores = {"B0": col["lb0"], "C1k": ctx["c1k"]}, {}, {}
    run_steps(ST.S1[h](ctx, col), ser, rfit, cores)
    sc = {k: FN.scores(ctx["key"], v, strict) for k, v in ser.items()}
    rows, acc, simp = decide(ctx, ser, sc, strict)
    if h != 5 and acc is not None and h in ST.S2:
        run_steps(ST.S2[h](ctx, col, ser, acc), ser, rfit, cores)
    f, s2 = final_name(ctx, ser, sc, acc, simp, strict, rows)
    ser["F"] = ser[f]
    if h in ST.DIAG:
        run_steps(ST.DIAG[h](ctx, col), ser, rfit, cores)
    sc = {k: FN.scores(ctx["key"], v, strict) for k, v in ser.items()}
    c2 = None
    if with_c2 and f != "B0":
        log(f"h{h}: F = {f}, к2: 19 перестановок")
        c2 = RP.c2k(ctx, col, f if h == 5 else acc, f, sc["F"], strict, chain_of)
    return dict(h=h, scale="O", b0="B0", f_name=f, accepted=f != "B0", s1=acc, s2=s2, rows=rows, simplify=simp, series=ser, scores=sc, f_score=sc["F"],
                c2=c2, rfit=rfit, cores=cores, col={k: np.asarray(v, float) for k, v in col.items()}, n_rows=len(ctx["key"]), key=pd.DataFrame(ctx["key"][["date", "ticker", "y", "tp"]]).copy())


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 dev посчитанных пар; к2 — среднее D1 перестановок; условные (не посчитанные) отсутствуют; G — диагностика без числа."""
    out = {k: v["d1"] for k, v in u["scores"].items()}
    if u["c2"] is not None:
        out["C2k"] = float(np.mean(u["c2"]["d1_perm"]))
    return out
