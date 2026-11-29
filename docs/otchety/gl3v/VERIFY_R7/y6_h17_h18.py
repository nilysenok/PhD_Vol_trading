"""Р5-VER7: строки гибрида h5 в слайде 13: H1.7 (против первоначального гибрида) и H1.8 (устойчивость У0–У2), своя реализация.
H1.8 У3 (режимы) не проверяется: определение режима не воспроизведено (см. y4b/y4c). Запуск: python3 -W ignore y6_h17_h18.py"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402
import y5_dm as D  # noqa: E402  (dt_series, dm_hln, boot_p — мои)

out, _, frames = pickle.load(open(H / "y2_result.pkl", "rb"))
z = pd.read_csv(C.OT / "STAT/FINAL_ZH5.csv")
zf = z[z.window == "full"]
print("семейство new_old (full): строк", int((zf.family == "new_old").sum()))
for _, r in zf[zf.family == "new_old"].iterrows():
    print("  ", r["Гипотеза"][:44], r["Горизонт"], "эталон", r["QLIKE эталона"], "новая", r["QLIKE новой"], "Δ", r["Δ, %"], "DM", r["DM"], "p", r["p"], "p скорр", r["p скорр."])
# ---- H1.7: первоначальный гибрид (hybrid_adaptive) на ключах FIX
P = C.R / "moex_volatility/data/predictions/walk_forward/"
res = {}
for h in (1, 5, 22):
    o = pd.read_parquet(P / f"hybrid_adaptive_h{h}_annual.parquet")
    o["date"] = pd.to_datetime(o["date"])
    o = o.rename(columns={"rv_actual": "rv", "rv_pred": "f"})[["date", "ticker", "rv", "f"]]
    base = C.loss_frame(o[["date", "ticker", "rv"]].reset_index(drop=True), [o["f"].to_numpy()])
    fh = frames[h]["Гибрид"]
    Dt, n, ma, mb = D.dt_series(fh, base)
    hln, p1, T, L = D.dm_hln(Dt, h)
    res[h] = (mb, ma, 100 * (mb - ma) / mb, hln, p1, n)
    print(f"H1.7 h{h}: мои эталон(старый гибрид) {mb:.4f} новая {ma:.4f} Δ {100 * (mb - ma) / mb:.2f} DM {hln:.3f} p1 {p1:.4f} n {n}")
rows = zf[(zf.family == "new_old") & zf["Гипотеза"].str.startswith("H1.7")]
bad = 0
for _, r in rows.iterrows():
    h = int(str(r["Горизонт"]).strip("h"))
    mb, ma, dl, hln, p1, n = res[h]
    ok = abs(float(r["QLIKE эталона"]) - round(mb, 4)) < 1e-9 and abs(float(r["QLIKE новой"]) - round(ma, 4)) < 1e-9 and abs(float(r["Δ, %"]) - round(dl, 2)) < 1e-9 and abs(float(r["DM"]) - round(hln, 2)) < 1e-9 and abs(float(r["p"]) - round(p1, 4)) < 6e-5
    print("  H1.7 h", h, "в файле", r["QLIKE эталона"], r["QLIKE новой"], r["Δ, %"], r["DM"], r["p"], "→", "совпало" if ok else "РАСХ")
    bad += not ok
print("H1.7 расхождений:", bad)
# ---- H1.8: У0 (Δ > 0), У1 (годов лучше >= 6 из 9), У2 (бумаг лучше >= 12 из 17), эталон — HAR-J exact (FIX), ключи FIX
t18 = zf[zf["Гипотеза"].str.startswith("H1.8")]
import re  # noqa: E402
bad = 0
for _, r in t18.iterrows():
    h = int(str(r["Горизонт"]).strip("h"))
    a = frames[h]["Гибрид"]
    b = C.loss_frame(*C.load_ver(C.exact(h, "HAR-J")))
    k = C.common_keys([a, b])
    a, b = C.restrict(a, k), C.restrict(b, k)
    dl = 100 * (C.m17(b) - C.m17(a)) / C.m17(b)
    ya = a.groupby([a.date.dt.year, "ticker"]).q.mean().groupby(level=0).mean()
    yb = b.groupby([b.date.dt.year, "ticker"]).q.mean().groupby(level=0).mean()
    ny = int((ya < yb).sum())
    ta, tb = a.groupby("ticker").q.mean(), b.groupby("ticker").q.mean()
    nt = int((ta < tb).sum())
    txt = str(r["Вывод"])
    g1 = re.search(r"У0 Δ (-?[\d.]+) %: (да|нет); У1 годы (\d+)/9 \(≥ 6\): (да|нет); У2 бумаги (\d+)/17 \(≥ 12\): (да|нет)", txt)
    ok = (abs(float(g1.group(1)) - round(dl, 2)) < 1e-9 and int(g1.group(3)) == ny and int(g1.group(5)) == nt
          and (g1.group(2) == "да") == (dl > 0) and (g1.group(4) == "да") == (ny >= 6) and (g1.group(6) == "да") == (nt >= 12))
    print(f"H1.8 h{h}: мои У0 Δ {dl:.2f}, У1 годы {ny}/9, У2 бумаги {nt}/17; в файле: {g1.groups()} → {'совпало' if ok else 'РАСХ'}")
    bad += not ok
print("H1.8 (У0–У2) расхождений:", bad)
