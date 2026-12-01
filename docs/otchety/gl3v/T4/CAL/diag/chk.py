"""Р8c-CAL: проверки гейтов `GATES_CAL.md` (только чтение; печатает `G<n> ok …` или `G<n> FAIL …`, код возврата 1 при FAIL).
Запуск: python3 -W ignore docs/otchety/gl3v/T4/CAL/diag/chk.py G1 [G2 …]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import callib as C  # noqa: E402
import mechs as MX  # noqa: E402

OUT = C.OUT
FAIL = []


def fail(g, msg):
    FAIL.append(g)
    print(f"{g} FAIL {msg}")


def g1():
    inv = pd.read_csv(OUT / "INV_CAL.csv", keep_default_na=False)
    need = [f"data/calendar/{p.name}" for p in sorted(C.CAL.glob("*.csv"))]
    miss = [n for n in need if n not in set(inv["source"])]
    tips = set(C.events()["tip"]) - {"forts_expiraciya"}
    miss += [t for t in tips if t not in set(inv["kind"])]
    if "forts_expiraciya" not in set(inv["kind"]):
        miss.append("forts_expiraciya")
    for w in ("рабочие субботы", "перерыв ≥ 4", "сокращённая", "отчётность эмитентов"):
        if not inv["what"].str.contains(w, regex=False).any():
            miss.append(w)
    empty = inv[(inv["pit"].astype(str).str.strip() == "") | (inv["coverage"].astype(str).str.strip() == "")]
    meta = json.loads((OUT / "INV_CAL.json").read_text(encoding="utf-8"))
    late = pd.Timestamp(meta["max_date_read"]) >= C.READ_END
    if miss or len(empty) or late:
        return fail("G1", f"нет {miss}; пустые pit/coverage {len(empty)}; max_date_read {meta['max_date_read']}")
    print(f"G1 ok строк {len(inv)}, файлов calendar {len(need)}, max_date_read {meta['max_date_read']}")


def g2():
    got = []
    for h in C.HS:
        b = C.base(h)
        m = C.m17(b, b["lnf"].to_numpy(float))
        got.append(m)
        if abs(m - C.EXPECT_K1[h]) > 5e-5 or b["tp"].max() > C.DEV_END:
            return fail("G2", f"h{h} М17 {m:.5f} против {C.EXPECT_K1[h]}, max t⁺ {b['tp'].max().date()}")
    print("G2 ok " + " ".join(f"{x:.5f}" for x in got))


def g3():
    mc = pd.read_csv(OUT / "MECH_CAL.csv")
    cols = ["share_m17_pct", "mean_lnu_ev", "orc_pct", "pit_pct", "p_dm", "mde50_pct", "mde80_pct"]
    bad = []
    for h in C.HS:
        for mid in MX.MECHS:
            r = mc[(mc["h"] == h) & (mc["mech"] == mid)]
            if len(r) != 1:
                bad.append(f"{h}/{mid}: строк {len(r)}")
                continue
            r = r.iloc[0]
            if r["n"] == 0:
                if not r["n_nopit"] > 0:
                    bad.append(f"{h}/{mid}: n = 0 и без PIT тоже 0")
                continue
            nonfin = [c for c in cols if not np.isfinite(r[c])]
            if nonfin and not (r.get("n_pit_active", 1) == 0 and set(nonfin) <= {"mde50_pct", "mde80_pct"}):
                bad.append(f"{h}/{mid}: не конечны {nonfin}")
    if bad:
        return fail("G3", "; ".join(bad))
    n0 = mc[(mc["n"] == 0) & mc["mech"].isin(list(MX.MECHS))][["h", "mech"]].astype(str).agg("/".join, axis=1).tolist()
    print(f"G3 ok строк {len(mc)}; n = 0 при PIT (событие не известно на d): {n0}")


def g4():
    worst = 0.0
    for h in C.HS:
        fr = C.base(h)
        lnf = fr["lnf"].to_numpy(float)
        pool = fr["g2"].to_numpy(float) <= 0
        tp = fr["tp"].to_numpy("datetime64[ns]")
        e = MX.pit_shift(fr, lnf, np.zeros(len(fr), bool), "l", pool)
        worst = max(worst, float(np.abs(e - lnf).max()))
        if not np.array_equal(e, lnf):
            return fail("G4", f"h{h}: пустой класс меняет ln F")
        allm = np.zeros(len(fr), bool)
        la = lnf.copy()
        for mid, (_, _, f) in MX.MECHS.items():
            m = f(fr, tp) & pool
            allm |= m
            la = MX.pit_shift(fr, la, m, "l", pool)
        k1 = ~pool
        if not (np.array_equal(la[k1], lnf[k1]) and np.array_equal(la[~allm], lnf[~allm])):
            return fail("G4", f"h{h}: слой тронул строки K1 или строки без события")
    print(f"G4 ok max |Δ ln F| пустой класс {worst}; строки K1 и без события — побитно, все h")


def g5():
    cols = C.D.feature_cols()
    kw = ("weekday", "dow", "dayofweek", "holiday", "expir", "rebal", "calendar", "break", "month_end", "saturday")
    hit = [c for c in cols if any(k in c.lower() for k in kw)]
    c9 = (C.ROOT / "docs/otchety/gl3v/T4/C9/C9_DEV.md").read_text(encoding="utf-8")
    c10 = (C.ROOT / "docs/otchety/gl3v/T4/C10/C10_CARD_h1.md").read_text(encoding="utf-8")
    ok9 = "ступень лестницы не принята" in c9 and "HG1" in c9
    ok10 = "HG — 13 (G4 + G5 + G2)" in c10
    mc = pd.read_csv(OUT / "MECH_CAL.csv")
    okh = set(mc[mc["mech"] == "HG1"]["h"]) == set(C.HS)
    if hit or not (ok9 and ok10 and okh):
        return fail("G5", f"календарные признаки {hit}; C9 HG1 не принят {ok9}; HG 13 входов без календаря {ok10}; строки HG1 {okh}")
    print(f"G5 ok календарных признаков среди {len(cols)}: 0; HG1 (C9) не принят; HG/HGT — 13 (+ℓ5) входов без календаря; HG1 над гибридом + K1 посчитан на 3 h")


def g6():
    w = pd.read_csv(OUT / "WIN_CAL.csv")
    js = {5: (0, 1, 2, 3, 4, 5), 22: (0, 1, 2, 3, 4, 5, 10, 21)}
    miss = [(h, m, j) for h in js for m in MX.WIN_MECHS for j in js[h] if not ((w["h"] == h) & (w["mech"] == m) & (w["j"] == j)).any()]
    if miss:
        return fail("G6", f"нет {miss[:5]} … ({len(miss)})")
    print(f"G6 ok строк {len(w)}")


def num(s: str) -> float:
    return float(s.strip().replace("−", "-").replace(",", ".").replace("+", ""))


def g7():
    card = (OUT / "CAL_CARD.md").read_text(encoding="utf-8")
    mc = pd.read_csv(OUT / "MECH_CAL.csv")
    rows = [ln for ln in card.splitlines() if re.match(r"^\| (" + "|".join(list(MX.MECHS) + ["HG1", "ALL"]) + r") \| (1|5|22) \|", ln)]
    bad, n = [], 0
    for ln in rows:
        c = [x.strip() for x in ln.strip("|").split("|")]
        mid, h, dec = c[0], int(c[1]), c[-1]
        r = mc[(mc["h"] == h) & (mc["mech"] == mid)].iloc[0]
        pit = r["pit_pct"] if np.isfinite(r["pit_pct"]) else 0.0
        yb = r["years_better"] if np.isfinite(r["years_better"]) else 0
        wy = r["worst_year_pct"] if np.isfinite(r["worst_year_pct"]) else 0.0
        want = "ступень" if pit >= r["mde50_card"] and r["n"] > 0 and yb >= 3 and wy >= -5 else "потолок"
        if not dec.startswith(want):
            bad.append(f"{mid} h{h}: в карточке «{dec}», по таблице «{want}» (PIT {pit:.2f}, MDE {r['mde50_card']})")
        n += 1
    need = len(MX.MECHS) * 3 + 6
    if bad or n != need:
        return fail("G7", f"строк решений {n} из {need}; {bad}")
    print(f"G7 ok строк решений {n}, ступеней {sum('ступень' in ln.split('|')[-2] for ln in rows)}")


def g8():
    arh = (OUT / "ARH_CAL.md").read_text(encoding="utf-8")
    card = (OUT / "CAL_CARD.md").read_text(encoding="utf-8")
    mc = pd.read_csv(OUT / "MECH_CAL.csv")
    miss = []
    for r in mc[mc["h"] == 1].itertuples(index=False):
        for col in ("pit_pct", "orc_pct"):
            v = getattr(r, col)
            if pd.notna(v):
                s = f"{v:+.2f}".replace(".", ",").replace("-", "−")
                s0 = s.replace("−0,00", "+0,00") if s == "−0,00" else s
                if s not in arh and s0 not in arh:
                    miss.append(f"{r.mech}.{col} {s}")
    for s in ("models_v2/gl3v/t4cal/", "T4CAL", "docs/otchety/gl3v/T4/CAL/"):
        if s not in card:
            miss.append(f"карточка: {s}")
    if miss:
        return fail("G8", f"нет в отчётах: {miss}")
    print(f"G8 ok чисел h1 сверено {2 * int((mc['h'] == 1).sum())} (с пропусками NaN); лист кодеру в карточке")


if __name__ == "__main__":
    for g in sys.argv[1:] or ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]:
        globals()[g.lower()]()
    sys.exit(1 if FAIL else 0)
