"""Проверяющий, лист С: сбор рядов и расчёт ключевых таблиц своим кодом (vlib). Пишет V_*.csv рядом с VERIFY_SPEC.md.

Запуск: OMP_NUM_THREADS=2 python3 -W ignore docs/plany/xgb/proverki/scripts_spec/v_core.py
`--selftest` — известный ответ на синтетике (v_selftest.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlib as V  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
W2225 = (2022, 2023, 2024, 2025)

# источники выбраны по манифестам FIX_h{1,5,22}.json (роль exact/simple, КЛ из манифеста)
CUR = {1: ("UPR8/UPR8.XG1.I120", "KL1"), 5: ("LEST/XG5/LEST.XG5.XL6", "KL1"), 22: ("UPR8/UPR8.XG22.L6", "KL0")}
I5 = ("UPR8/UPR8.XG5.I5", "KL1")
HAR_EXACT = {1: ("KAL/KAL.HARJ.KL1.full.h1.parquet", "f_s0"), 5: ("T1/T1c10.E1.KL1.full.h5.parquet", "f"),
             22: ("UPR8/UPR8.HJ22.N1_full.parquet", "f")}
HAR_SIMPLE = {1: ("UPR11/UPR11.HJ1.R9.full.parquet", "f"), 5: ("UPR11/UPR11.HJ5.S1.full.parquet", "f")}


def seeds_frames(stem: str, tp: pd.DataFrame, kl: str) -> list:
    out = []
    for s in SEEDS:
        fr = pd.concat([V.frame(V.RG / f"{stem}_{w}_s{s}.parquet", "F", "y") for w in ("dev", "add")], ignore_index=True)
        assert not fr.duplicated(["date", "ticker"]).any()
        out.append(V.kl1(fr, tp) if kl == "KL1" else fr)
    return out


def build(h: int) -> dict:
    o = V.frame(V.PRINT / f"xgboost_h{h}_annual.parquet", "rv_pred", "rv_actual")
    tick = sorted(o["ticker"].unique())
    assert len(tick) == 17
    tp = V.tp_panel(h, tick)
    stem, kl = CUR[h]
    ser = {"orig": [o], "cur": seeds_frames(stem, tp, kl)}
    if h == 5:
        ser["i5"] = seeds_frames(I5[0], tp, I5[1])
    base = {"exact": [V.frame(V.RG / HAR_EXACT[h][0], HAR_EXACT[h][1], "rv")],
            "print": [V.frame(V.PRINT / f"har_h{h}_annual.parquet", "rv_pred", "rv_actual")]}
    if h in HAR_SIMPLE:
        base["simple"] = [V.frame(V.RG / HAR_SIMPLE[h][0], HAR_SIMPLE[h][1], "rv")]
    return {"tp": tp, "ser": ser, "base": base}


def main() -> int:
    itog, gody, bum, dmr, para = [], [], [], [], []
    for h in (1, 5, 22):
        B = build(h)
        tp, ser = B["tp"], B["ser"]
        L = V.make_L(ser, tp)
        assert len(L) == 39488, len(L)
        Ls = V.strict(L)
        L19 = L[L["year"] == 2019]
        for nm in ser:
            itog.append(dict(h=h, ser=nm, n=len(L), n_own=min(int((fr["rv"] > 0).sum()) for fr in ser[nm]), D1=V.d1(L, nm), M17=V.m17(L, nm), n_strict=len(Ls), D1_strict=V.d1(Ls, nm),
                             M17_strict=V.m17(Ls, nm), pool19=float(L19[nm].mean()), M17_19=V.m17(L19, nm, (2019,)),
                             M17_2225=V.m17(L, nm, W2225),
                             M17_dev=V.m17(L[L["tp"].notna() & (L["tp"] <= pd.Timestamp("2021-12-31"))], nm, range(2017, 2022))))
            py, my = V.pool_year(L, nm), V.m17_year(L, nm)
            for y in V.YEARS:
                gody.append(dict(h=h, ser=nm, year=y, n=int((L["year"] == y).sum()), pool=py[y], m17_year=my[y]))
            for t, v in V.per_ticker(L, nm).items():
                bum.append(dict(h=h, ser=nm, ticker=t, n=int(((L["ticker"] == t)).sum()), q=v))
        for bn, bf in B["base"].items():  # DM: каждая пара — на своих общих ключах
            for nm in ser:
                Lp = V.make_L({"a": ser[nm], "b": bf}, tp)
                for w, yrs in (("full", V.YEARS), ("2022-2025", W2225), ("2019", (2019,))):
                    Lw = Lp[Lp["year"].isin(yrs)]
                    dmr.append(dict(h=h, ser=nm, base=bn, window=w, n=len(Lw), **V.dm(Lw, "a", "b", h)))
        for nm in [k for k in ser if k != "orig"]:  # исходная против текущей, общие строки
            Lp = V.make_L({"a": ser[nm], "b": ser["orig"]}, tp)
            for w, yrs in (("full", V.YEARS), ("2022-2025", W2225), ("2019", (2019,))):
                Lw = Lp[Lp["year"].isin(yrs)]
                para.append(dict(h=h, cur=nm, window=w, n=len(Lw), d1_a=V.d1(Lw, "a", yrs), d1_b=V.d1(Lw, "b", yrs),
                                 **V.dm(Lw, "a", "b", h)))
    pd.DataFrame(itog).to_csv(OUT / "V_ITOG.csv", index=False)
    pd.DataFrame(gody).to_csv(OUT / "V_GODY.csv", index=False)
    pd.DataFrame(bum).to_csv(OUT / "V_BUMAGI.csv", index=False)
    D = pd.DataFrame(dmr)
    D["p_holm"] = float("nan")
    idx = D.index[(D["window"] == "full") & (D["base"] == "exact") & D["ser"].isin(["orig", "cur"])]
    assert len(idx) == 6
    for i, p in zip(idx, V.holm([float(D.loc[i, "p1"]) for i in idx])):  # Холм m = 6 по односторонним p
        D.loc[i, "p_holm"] = p
    D.to_csv(OUT / "V_DM.csv", index=False)
    pd.DataFrame(para).to_csv(OUT / "V_PARA.csv", index=False)
    print("готово: V_ITOG, V_GODY, V_BUMAGI, V_DM, V_PARA")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        import v_selftest
        sys.exit(v_selftest.main())
    sys.exit(main())
