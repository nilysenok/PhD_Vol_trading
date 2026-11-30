"""Р7-C12, K12-4: счёт dev одного h цикла 12 — ряды, правила принятия и упрощения (карточка `C12_CARD.md`, разд. 4, правила 1–9), механизмы, к2. Реестра и диска здесь нет; вызывается из `run12` после сторожа регистрации.

h1: правило 1 — HGT принят, если R1 (а)–(д) против HG и (е) по точке лучше HGTp и HGTL (`stat10.r1_row`, `t4c9.stat9.r1` без изменений); 2 — принят: HGTMb против HGT по (42): прошёл — простая = HGTMb, точная = HGT, иначе обе HGT;
3 — не принят: HGMb против HG по (42): прошёл — простая = HGMb, точная = HG, иначе обе HG; 4 — F h1 = точная; 5 — строки механизма (`ladder12.MECH`) печатаются всегда, в решение не входят. К2 (19 перестановок ℓ5) считается всегда
(в (а)–(е) не входит). Вложение 1: ряд HGr (деревья только на 13 признаках HG) = B0 = HG C10 побитно, иначе отказ (`SpecMismatch`).
h5: правило 6 — F5s против F5c по (42): прошёл — простая = F5s; точная — наименьший М17 dev среди F5c и F5s (92). h22: правило 7 — HS22s против HS22 по (42): прошёл — принята процедурой (42); точная = HS22s, если её М17 меньше;
8 — HS22ss против точной после шага 7, только если F5s прошёл (флаг `f5s_pass` h5 передаёт бегун); 9 — цепочка дальше не идёт. Параллелизма нет (LightGBM после fork небезопасен): к2 считается последовательно."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c12 import kadr12 as K, ladder12 as LD, ser12 as SE, stat12 as S
from models_v2.gl3v.t4c2 import final as FN
from models_v2.gl3v.t4c9 import perm9 as P9


class SpecMismatch(Exception):
    """Вложение или тождество не выполнены: счёт отказан."""


def snaps_table(sn: list) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in s.items() if k != "G"} | {"g_mean": {k: float(np.mean(v)) if v else float("nan") for k, v in s["G"].items()}.__repr__()} for s in sn])


def scores_of(fr: dict, ser: dict, strict: bool) -> dict:
    return {k: FN.scores(fr["key"], v, strict) for k, v in ser.items()}


def c2k(fr: dict, f_score: dict, strict: bool = True, n: int | None = None) -> dict:
    """к2: n (по умолчанию `ladder12.N_PERM` = 19) перестановок ℓ5 (seed 1…n); цепочка HGT пересчитывается целиком под R; p = (1 + #{М17 перест ≤ М17 HGT})/(n + 1)."""
    n = LD.N_PERM if n is None else n
    return P9.c2k(lambda sd: FN.scores(fr["key"], SE.hgt(fr, SE.perm_l5(fr, sd))[0], strict), f_score, n)


def _mech(fr: dict, ser: dict, h: int) -> dict:
    return {f"{a}|{b}": S.compare(fr["key"], h, ser[b], ser[a]) for a, b in LD.MECH[h]}


def compute_h1(fr: dict, strict: bool = True, with_c2: bool = True, log=print) -> dict:
    ser, sn = SE.h1_series(fr)
    d = float(np.abs(ser["HGr"] - ser["B0"]).max())
    if not np.array_equal(np.ascontiguousarray(ser["HGr"]).view(np.int64), np.ascontiguousarray(ser["B0"]).view(np.int64)):
        raise SpecMismatch(f"вложение 1: ряд HGr (13 входов) ≠ HG C10 побитно, max |Δ ln F| {d:.3e}")
    key, k1 = fr["key"], {"key": fr["key"], "h": 1}
    base, ctls = LD.R1_CTLS[1]["HGT"]
    rows = {"HGT": S.r1_row(k1, ser, "HGT", base, ctls, strict, "S1")}
    acc = rows["HGT"]["pass"]
    rows["HGT"]["accepted"] = acc
    simp = {"HGTMb": S.simp(key, 1, ser["HGT"], ser["HGTMb"]), "HGMb": S.simp(key, 1, ser["B0"], ser["HGMb"])}
    exact, step = ("HGT", "HGTMb") if acc else ("B0", "HGMb")
    simple = step if simp[step]["pass"] else exact
    ser["F"] = ser[exact]
    sc = scores_of(fr, ser, strict)
    log(f"h1: HGT {'принят' if acc else 'не принят'} (R1); точная {exact}, простая {simple}; к2: {LD.N_PERM if with_c2 else 0} перестановок ℓ5")
    c2 = c2k(fr, sc["HGT"], strict) if with_c2 else None
    col = {"b0": fr["b0"], "hg": fr["hg"], "x13": fr["x13"], "l5": fr["l5"], "f2f": fr["f2f"]}
    return dict(h=1, scale="O", b0="B0", f_name=exact, accepted=acc, exact=exact, simple=simple, rows=rows, simp=simp, mech=_mech(fr, ser, 1), series=ser, scores=sc, f_score=sc["F"], c2=c2,
                snaps={k: snaps_table(v) for k, v in sn.items()}, col=col, cols=list(fr["cols"]), n_rows=len(key), n_in=fr["n_in"], n_fill=fr["n_fill"], emb=d, key=key[["date", "ticker", "y", "tp"]].copy(), flags={})


def _simple_unit(fr: dict, ser: dict, h: int, strict: bool, col: dict, **kw) -> dict:
    sc = scores_of(fr, ser, strict)
    return dict(h=h, scale="O", b0="B0", series=ser, scores=sc, col=col, snaps={}, c2=None, cols=[], n_rows=len(fr["key"]), n_in=fr["n_in"], key=fr["key"][["date", "ticker", "y", "tp"]].copy(), **kw)


def compute_h5(fr: dict, strict: bool = True, with_c2: bool = False, log=print) -> dict:
    ser = SE.h5_series(fr)
    d = float(np.abs(ser["F5r"] - ser["B0"]).max())
    if d > 1e-12:
        raise SpecMismatch(f"вложение 4: F5s при L = R2 ≠ F5c, max |Δ| {d:.3e}")
    s = S.simp(fr["key"], 5, ser["B0"], ser["F5s"])
    sc_m = {k: FN.scores(fr["key"], ser[k], strict)["m17"] for k in ("B0", "F5s")}
    exact = "F5s" if s["pass"] and sc_m["F5s"] < sc_m["B0"] else "B0"
    simple = "F5s" if s["pass"] else "B0"
    ser["F"] = ser[exact]
    log(f"h5: F5s (42) {'прошёл' if s['pass'] else 'не прошёл'}: потеря {s['loss_pct']:+.3f} %, граница {s['upper90_pct']:+.3f} %; точная {exact}, простая {simple}")
    u = _simple_unit(fr, ser, 5, strict, {"b0": fr["b0"], "p5": fr["p5"], "hh": fr["hh"], "f0": fr["f0"], "lr2": fr["lr2"], "l4": fr["l4"]}, f_name=exact, accepted=s["pass"], exact=exact, simple=simple,
                     rows={}, simp={"F5s": s}, mech=_mech(fr, ser, 5), emb=d, flags={"f5s_pass": bool(s["pass"])})
    u["f_score"] = u["scores"]["F"]
    return u


def compute_h22(fr: dict, f5s_pass: bool | None, strict: bool = True, with_c2: bool = False, log=print) -> dict:
    if f5s_pass is None:
        raise SpecMismatch("h22: условие правила 8 (F5s прошёл) неизвестно: сначала считается h5")
    ser = SE.h22_series(fr)
    d = float(np.abs(ser["HS22r"] - ser["B0"]).max())
    if d > 1e-12:
        raise SpecMismatch(f"вложение 5: HS22s при X = K3 ≠ HS22, max |Δ| {d:.3e}")
    m = {k: FN.scores(fr["key"], ser[k], strict)["m17"] for k in ("B0", "HS22s", "HS22ss")}
    s7 = S.simp(fr["key"], 22, ser["B0"], ser["HS22s"])
    exact = "HS22s" if s7["pass"] and m["HS22s"] < m["B0"] else "B0"
    s8 = S.simp(fr["key"], 22, ser[exact], ser["HS22ss"])
    simple = "HS22ss" if (f5s_pass and s8["pass"]) else ("HS22s" if s7["pass"] else "B0")
    ser["F"] = ser[exact]
    log(f"h22: HS22s (42) {'прошла' if s7['pass'] else 'не прошла'}; HS22ss {'проверялась' if f5s_pass else 'не проверялась (F5s не прошёл)'}; точная {exact}, простая {simple}")
    u = _simple_unit(fr, ser, 22, strict, {"b0": fr["b0"], "m22": fr["m22"], "p5": fr["p5"], "p5s": fr["p5s"], "xkc": fr["xkc"], "xk3": fr["xk3"], "lf3": fr["lf3"]}, f_name=exact, accepted=s7["pass"], exact=exact,
                     simple=simple, rows={}, simp={"HS22s": s7, "HS22ss": s8}, mech=_mech(fr, ser, 22), emb=d, flags={"f5s_pass": bool(f5s_pass), "step8_applied": bool(f5s_pass)})
    u["f_score"] = u["scores"]["F"]
    return u


def compute(fr: dict, strict: bool = True, with_c2: bool = True, log=print, f5s_pass: bool | None = None) -> dict:
    h = fr["h"]
    if h == 1:
        return compute_h1(fr, strict, with_c2, log)
    return compute_h5(fr, strict, False, log) if h == 5 else compute_h22(fr, f5s_pass, strict, False, log)


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 dev посчитанных пар; к2 — среднее D1 перестановок; G — диагностика без числа."""
    out = {k: v["d1"] for k, v in u["scores"].items() if k in LD.IDS[u["h"]]}
    if u["c2"] is not None:
        out["C2k"] = float(np.mean(u["c2"]["d1_perm"]))
    return out
