"""Р7-K11V, K11V1-3: счёт dev угла В1 h22 — ряды ступеней и контролей, правило принятия карточки (разд. 3), итог F, пометки механизма, к2. Реестра и диска здесь нет; вызывается из `run11` после сторожа регистрации.

Правило (объявлено до счёта): 1) ASY принимается, если R1 (а)–(д) против HS22 и (е): по точке лучше ASYL и ASYp; пометка: DM ASY против ASYs p < 0,10 ⇒ «асимметрия доказана», иначе «асимметрия и вес раздельно не доказаны»;
DM против ASYL печатается. 2) Иначе DN — если R1 (а)–(д) против HS22 и (е): по точке лучше DNp и DN0; пометка: DM DN против DN0 p < 0,10 ⇒ «очистка цели доказана». 3) Иначе F ≡ HS22.
4) Уровень (ASYL) ступенью не принимается. R1 — `t4c9.stat9.r1` без изменений (STAT_CARD: HLN, Бартлетт, одностороннее «ступень лучше»; (д) ≡ М17 ступени ≤ М17 базы, зёрен нет).
к2 — только для цепочки принятой ступени; если принято F ≡ B0 — для S1 (ASY) как справочная строка (карточка разд. 4: «печатается, в (а)–(е) не входит»)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c10 import stat10 as S
from models_v2.gl3v.t4c11v import form11 as FO, ladder11 as LD, perm11 as PM
from models_v2.gl3v.t4c2 import final as FN

P_MARK = 0.10


def c2k(fr: dict, name: str, f_score: dict, strict: bool = True, n: int | None = None) -> dict:
    n = PM.n_perm(name) if n is None else n
    return PM.c2k(lambda sd: FN.scores(fr["key"], FO.chain(fr, name, PM.perm_l5(fr["l5"], fr["tk"], sd)), strict), f_score, n)


def marks(key, ser: dict, acc: str | None) -> dict:
    """Пометки механизма (печатаются всегда; в решение не входят)."""
    a_s = S.compare(key, 22, ser["ASYs"], ser["ASY"])
    d_0 = S.compare(key, 22, ser["DN0"], ser["DN"])
    a_l = S.compare(key, 22, ser["ASYL"], ser["ASY"])
    return {"asy_vs_asys": dict(p=a_s["p_dm"], adv=a_s["adv"], proven=bool(a_s["p_dm"] < P_MARK)),
            "asy_vs_asyl": dict(p=a_l["p_dm"], adv=a_l["adv"]),
            "dn_vs_dn0": dict(p=d_0["p_dm"], adv=d_0["adv"], proven=bool(d_0["p_dm"] < P_MARK))}


def compute(fr: dict, strict: bool = True, with_c2: bool = True, log=print) -> dict:
    ser, sn = FO.series(fr)
    rows, acc = {}, None
    for s1 in LD.ORDER:
        base, ctls = LD.CTLS[s1]
        rows[s1] = S.r1_row(fr, ser, s1, base, ctls, strict, LD.SLOT[s1])
        if acc is None and rows[s1]["pass"]:
            acc = s1
    for nm in rows:
        rows[nm]["accepted"] = nm == acc
    f = acc or "B0"
    ser["F"] = ser[f]
    sc = {k: FN.scores(fr["key"], v, strict) for k, v in ser.items()}
    mech = {f"{a}|{b}": S.compare(fr["key"], 22, ser[b], ser[a]) for a, b in LD.MECH}
    c2, c2_of = None, None
    if with_c2:
        c2_of = acc or "ASY"
        log(f"h22: F = {f}, к2 ({c2_of}{'' if acc else ', справочно'}): {PM.n_perm(c2_of)} перестановок")
        c2 = c2k(fr, c2_of, sc[c2_of], strict)
    col = {"b0": fr["b0"], "m22": fr["m22"], "p5": fr["p5"], "yb": fr["yb"], "close": dt_to_days(fr["close"])}
    return dict(h=22, scale="O", b0="B0", f_name=f, accepted=acc is not None, s1=acc, rows=rows, mech=mech, marks=marks(fr["key"], ser, acc), series=ser, scores=sc, f_score=sc["F"], c2=c2, c2_of=c2_of,
                snaps=sn, col=col, n_rows=len(fr["key"]), n_in=fr["n_in"], key=pd.DataFrame(fr["key"][["date", "ticker", "y", "tp"]]).copy())


def dt_to_days(a) -> np.ndarray:
    """datetime64 -> дни от эпохи (float; NaT -> NaN): точно представимо, годится для digest."""
    a = np.asarray(a, "datetime64[ns]")
    out = a.astype("datetime64[D]").astype("int64").astype(float)
    out[np.isnat(a)] = np.nan
    return out


def days_to_dt(f) -> np.ndarray:
    f = np.asarray(f, float)
    out = np.full(len(f), np.datetime64("NaT"), "datetime64[ns]")
    ok = np.isfinite(f)
    out[ok] = f[ok].astype("int64").astype("datetime64[D]").astype("datetime64[ns]")
    return out


def record_values(u: dict) -> dict:
    """id (без префикса) -> D1 dev посчитанных пар; к2 — среднее D1 перестановок (всегда, если считался); M22 и G — не пары (M22 справочный, G — диагностика без числа)."""
    out = {k: v["d1"] for k, v in u["scores"].items() if k in LD.IDS}
    if u["c2"] is not None:
        out["C2k"] = float(np.mean(u["c2"]["d1_perm"]))
    return out


def smoke() -> int:
    """Только чтение: счёт dev без записи; к2 — 2 перестановки; печать М17."""
    from models_v2.gl3v.t4c11v import kadr11 as K
    fr = K.frame("dev")
    u = compute(fr, True, False)
    print(f"F = {u['f_name']}; " + ", ".join(f"{k} {v['m17']:.5f}" for k, v in u["scores"].items()))
    for nm, r in u["rows"].items():
        print(f"  {nm} к {r['base']}: {100 * r['adv']:+.3f} %, p DM {r['p_dm']:.3f}, прошла {r['pass']} ({r['reason']})")
    k2 = c2k(fr, "ASY", u["scores"]["ASY"], True, n=2)
    print(f"  к2 (ASY) 2 перестановки: М17 {[round(x, 5) for x in k2['m17_perm']]}, p {k2['p']:.3f}")
    print("smoke: ок")
    return 0


if __name__ == "__main__":
    import sys
    if sys.argv[1:] != ["--smoke"]:
        raise SystemExit("нужен --smoke: отказ без записи")
    raise SystemExit(smoke())
