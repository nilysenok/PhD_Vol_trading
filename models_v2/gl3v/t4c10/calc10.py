"""Р7-K10, K10-4: счёт dev одного h цикла 10 — ряды ступеней, правила принятия карточек (разд. 3), итог F, механизмы, к2. Реестра и диска здесь нет; вызывается из `run10` после сторожа регистрации.

Правило h1: ступени проверяются по порядку F1 → HG → INT; принята первая, прошедшая R1 (а)–(д) против B0 = HH½ и (е) «лучше контролей по точке» (F1: F1p, F1l; HG: HGp; INT: INTp, INTl). Ничего не принято — F ≡ B0.
h22: HD22 против B0 = HS22 ((е): лучше HD22L, HD22p); DIR22 ступенью не принимается. Строки механизма (`ladder10.MECH`: INT к K, INT к INTl, INT к INTn, INT к INTg, INT+ к INT; HD22 к HD22L, HD22 к M22, DIR22 к K,
HD22 к DIR22) печатаются всегда, в решение не входят. к2 — только если F ≠ B0 (`perm10`). Параллелизма нет (LightGBM после fork небезопасен): к2 считается последовательно."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c10 import hd22 as HD, ladder10 as LD, perm10 as PM, ser10 as SE, stat10 as S
from models_v2.gl3v.t4c2 import final as FN


def snaps_table(sn: list) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in s.items() if k != "G"} | {"g_mean": {k: float(np.mean(v)) if v else float("nan") for k, v in s["G"].items()}.__repr__()} for s in sn])


def _chain_lnf(fr: dict, f: str, perm_seed: int | None = None) -> np.ndarray:
    """ln F цепочки `f` (на переставленном источнике, если задан seed к2)."""
    if fr["h"] == 22:
        dirv = fr["dir"] if perm_seed is None else PM.perm_diff(fr["dir"], fr["b0"], fr["tk"], perm_seed)
        return SE.h22_series(fr, dirv, with_c1k=False)[f]
    X = fr["X"] if perm_seed is None else PM.perm_rows(fr["X"], fr["tk"], perm_seed)
    return SE.h1_series(fr, X, want=(f,))[0][f]


def c2k(fr: dict, f: str, f_score: dict, strict: bool = True, n: int | None = None) -> dict:
    n = PM.n_perm(fr["h"], f) if n is None else n
    return PM.c2k(lambda sd: FN.scores(fr["key"], _chain_lnf(fr, f, sd), strict), f_score, n)


def compute(fr: dict, strict: bool = True, with_c2: bool = True, log=print) -> dict:
    h = fr["h"]
    if h == 1:
        ser, sn = SE.h1_series(fr)
        ser["C1k"] = fr["c1k"]
    else:
        ser, sn = SE.h22_series(fr), {}
        ser.setdefault("C1k", ser["B0"])
    rows, acc = {}, None
    for s1 in LD.ORDER[h]:
        base, ctls = LD.CTLS[h][s1]
        rows[s1] = S.r1_row(fr, ser, s1, base, ctls, strict, "S1")
        if acc is None and rows[s1]["pass"]:
            acc = s1
    for nm in rows:
        rows[nm]["accepted"] = nm == acc
    f = acc or "B0"
    ser["F"] = ser[f]
    sc = {k: FN.scores(fr["key"], v, strict) for k, v in ser.items()}
    mech = {f"{a}|{b}": S.compare(fr["key"], h, ser[b], ser[a]) for a, b in LD.MECH[h]}
    c2 = None
    if with_c2 and f != "B0":
        log(f"h{h}: F = {f}, к2: {PM.n_perm(h, f)} перестановок")
        c2 = c2k(fr, f, sc["F"], strict)
    col = {"b0": fr["b0"], "lk": fr["lk"]} | ({"X": np.asarray(fr["X"], float)} if h == 1 else {"m22": fr["m22"], "dir": fr["dir"]})
    return dict(h=h, scale="O", b0="B0", f_name=f, accepted=acc is not None, s1=acc, rows=rows, mech=mech, series=ser, scores=sc, f_score=sc["F"], c2=c2,
                snaps={k: snaps_table(v) for k, v in sn.items()}, col=col, cols=list(fr.get("cols", [])), n_rows=len(fr["key"]), n_in=fr["n_in"],
                key=pd.DataFrame(fr["key"][["date", "ticker", "y", "tp"]]).copy())


def smoke() -> int:
    """Только чтение: счёт dev h1 и h22 без записи; к2 — 2 перестановки принятой (или INT / HD22) цепочки; печать М17."""
    from models_v2.gl3v.t4c10 import kadr10 as K
    for h in (1, 22):
        fr = K.frame(h, "dev")
        u = compute(fr, True, False)
        print(f"h{h}: F = {u['f_name']}; " + ", ".join(f"{k} {v['m17']:.5f}" for k, v in u["scores"].items()))
        for nm, r in u["rows"].items():
            print(f"  {nm} к {r['base']}: {100 * r['adv']:+.2f} %, p DM {r['p_dm']:.3f}, прошла {r['pass']} ({r['reason']})")
        f = u["f_name"] if u["f_name"] != "B0" else ("INT" if h == 1 else "HD22")
        k2 = c2k(fr, f, u["scores"][f], True, n=2)
        print(f"  к2 ({f}) 2 перестановки: М17 {[round(x, 5) for x in k2['m17_perm']]}, p {k2['p']:.3f}")
    print("smoke: ок")
    return 0


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 dev посчитанных пар; к2 — среднее D1 перестановок (нет, если F ≡ B0); G — диагностика без числа."""
    out = {k: v["d1"] for k, v in u["scores"].items()}
    if u["c2"] is not None:
        out["C2k"] = float(np.mean(u["c2"]["d1_perm"]))
    return out


if __name__ == "__main__":
    import sys
    if sys.argv[1:] != ["--smoke"]:
        raise SystemExit("нужен --smoke: отказ без записи")
    raise SystemExit(smoke())
