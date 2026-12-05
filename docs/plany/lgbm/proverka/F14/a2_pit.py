"""G4: H5-7.SREZ — PIT веса w, якоря m252 и КЛ1 на датах 2022–2025. Для даты d0: (а) усечение — панель и ряд ≤ d0, цели с t⁺ > d0 вне (NaN); (б) переворот будущего —
RV панели после d0 ×1000 в обратном порядке, f ряда после d0 ×5. В обоих случаях F, G, w СТРОК с датой ≤ d0 обязаны совпасть с полным счётом побитно.
Мутанты (на переворот и усечение): якорь с окном +5 сессий вперёд; пара закрыта по дате d, а не по t⁺. Зерно 42 для мутантов, три зерна для честного."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import numpy as np
import pandas as pd

import h5lib as H
from h5lib import Q

P = H.panel()
FR = H.frames(P)
SD = {42: 0, 43: 1, 44: 2}
BIG = pd.Timestamp("2200-01-01")


def tp_y(P_):
    g = P_.groupby("ticker", sort=False)
    return P_.assign(tp=g["date"].shift(-5), y=g["rv"].shift(-5))


def frames_for(P_, d0, scale=1.0):
    out = []
    for f in FR:
        k = f[["date", "ticker", "f"]].copy()
        k = k[k["date"] <= d0] if scale == 1.0 else k.assign(f=np.where(k["date"] > d0, k["f"] * scale, k["f"]))
        m = k.merge(P_[["date", "ticker", "tp", "y"]], on=["date", "ticker"], how="left", validate="one_to_one")
        bad = m["tp"].isna()
        m.loc[bad, "tp"], m.loc[bad, "y"] = BIG, np.nan
        out.append(m.sort_values(["date", "ticker"]).reset_index(drop=True))
    return out


def compute(P_, fr_, lead=0, closure="tp"):
    la = Q.la_of(fr_[0], Q.anchor_col(P_, lead=lead))
    return Q.run_dev(fr_, la, closure)


def flip(P_, d0):
    Pc = P_.copy()
    for t, ix in Pc.groupby("ticker").groups.items():
        sub = Pc.loc[ix]
        fut = sub["date"] > d0
        v = sub.loc[fut, "rv"].to_numpy()[::-1] * 1000.0
        Pc.loc[sub.index[fut], "rv"] = v
    return tp_y(Pc)


# честный полный счёт (те же функции, что в a1)
la0 = Q.la_of(FR[0], Q.anchor_col(P))
BASE = Q.run_dev(FR, la0)
dates_all = FR[0]["date"].to_numpy()
ud = np.array(sorted(set(FR[0]["date"][FR[0]["date"] >= "2022-01-01"])))
pick = list(ud[np.linspace(0, len(ud) - 1, 44).astype(int)])
special = [pd.Timestamp(x) for x in ("2022-03-24", "2022-03-25", "2022-03-28", "2025-06-28", "2025-07-05", "2025-12-30")]
dates = sorted(set(pd.Timestamp(x) for x in pick) | {s for s in special if s in set(ud)})
print(f"дат d0: {len(dates)} (2022-01…2025-12, включая 24–28.03.2022 после остановки и выходные сессии 2025): {dates[0].date()} … {dates[-1].date()}")

rows = []
for d0 in dates:
    Pt = tp_y(P[P["date"] <= d0])
    ra = Pt["date"].to_numpy()
    fa = frames_for(Pt, d0)
    ca = compute(Pt, fa)
    Pf = flip(P, d0)
    fb = frames_for(Pf, d0, scale=5.0)
    cb = compute(Pf, fb)
    # сопоставление по ключам: усечённый кадр — строки ≤ d0 в том же порядке (date, ticker)
    ok = FR[0]["date"] <= d0
    nr = int(ok.sum())
    da = max(float(np.max(np.abs(BASE[j][i][ok.to_numpy()] - ca[j][i]))) for i in range(3) for j in range(3))
    db = max(float(np.max(np.abs(BASE[j][i][ok.to_numpy()] - cb[j][i][ok.to_numpy()]))) for i in range(3) for j in range(3))
    # мутанты, зерно 42
    lead_b = compute(Pf, fb, lead=5)
    lead_a = compute(Pt, fa, lead=5)
    clo_b = compute(Pf, fb, closure="d")
    clo_a = compute(Pt, fa, closure="d")
    dl_b = float(np.max(np.abs(BASE[1][0][ok.to_numpy()] - lead_b[1][0][ok.to_numpy()])))
    dl_a = float(np.max(np.abs(BASE[1][0][ok.to_numpy()] - lead_a[1][0])))
    dc_b = float(np.max(np.abs(BASE[1][0][ok.to_numpy()] - clo_b[1][0][ok.to_numpy()])))
    dc_a = float(np.max(np.abs(BASE[1][0][ok.to_numpy()] - clo_a[1][0])))
    rows.append({"d0": d0.date(), "строк_≤d0": nr, "усечение_max_abs": da, "переворот_max_abs": db, "мутант_якорь+5_усечение": dl_a, "мутант_якорь+5_переворот": dl_b,
                 "мутант_пара_по_d_усечение": dc_a, "мутант_пара_по_d_переворот": dc_b})
R = pd.DataFrame(rows)
R.to_csv(H.OUT / "H5_PIT.csv", index=False)
n = len(R)
print(R.round(12).to_string(index=False, max_rows=60))
print(f"\nдат {n}; честное: расхождений усечение {(R['усечение_max_abs'] > 0).sum()} (max {R['усечение_max_abs'].max():.3e}), переворот {(R['переворот_max_abs'] > 0).sum()} (max {R['переворот_max_abs'].max():.3e})")
for c in R.columns[4:]:
    print(f"{c}: ловится на {(R[c] > 0).sum()} из {n} дат")
good = (R["усечение_max_abs"] == 0).all() and (R["переворот_max_abs"] == 0).all()
caught = all((R[c] > 0).mean() >= 0.9 for c in ("мутант_якорь+5_переворот", "мутант_якорь+5_усечение", "мутант_пара_по_d_переворот"))
print("G4", "OK" if good and caught else f"FAIL (честное {good}, мутанты {caught})")
sys.exit(0 if good and caught else 1)
