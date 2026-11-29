"""Р5-VER7: слайды PRES/SLAJD_{3,4,5,7,13,14,16,25}.md — числа против таблиц-источников (разбор файлов) и против моих пересчётов
(y2_result.pkl, y5_dm.csv; Холм семейства new_old — свой, p H1.7 — свои).
Запуск: python3 -W ignore y7_slides.py [--mutant N]
Мутанты: 1 — слайд 13 H1.5 h5 Δ «2,45» → «2,54»; 2 — слайд 7 «итог h5» гибрида 0,6193 → 0,6166; 3 — слайд 3 h5 0,6166 → 0,6106 (резерв); 4 — слайд 25 MAE гибрида h5 4,67 → 4,69."""
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
sys.path.insert(0, str(H.parent / "VERIFY_R6B"))
import w1_core as C  # noqa: E402
import x1_build as XB  # noqa: E402

out, _, frames = pickle.load(open(H / "y2_result.pkl", "rb"))
dm = pd.read_csv(H / "y5_dm.csv")
MUT = int(sys.argv[sys.argv.index("--mutant") + 1]) if "--mutant" in sys.argv else 0
sys.argv = [a for a in sys.argv if a not in ("--mutant", str(MUT))]   # мутант слайдов не должен включать мутанты y5_dm при импорте
PR = C.OT / "PRES"
CNT = {}


def ck(tab, key, ok):
    c = CNT.setdefault(tab, [0, 0])
    c[0] += 1
    if not ok:
        c[1] += 1
        print("РАСХ", tab, key)


def trows(fn, mut=None):
    t = (PR / fn).read_text(encoding="utf-8")
    if mut:
        t = t.replace(*mut)
    return t, [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in t.splitlines() if ln.startswith("|") and not ln.startswith("|---")]


def f4(x):
    return f"{x:.4f}".replace(".", ",")


def sf(x, d):
    return f"{x:.{d}f}".replace(".", ",")


def pf(p):
    return "<0,0001" if p < 0.00005 else f4(p)


def mine(h, base, fam="main"):
    return dm[(dm.h == h) & (dm.base == base) & (dm.fam == fam)].iloc[0]


z = pd.read_csv(C.OT / "STAT/FINAL_ZH5.csv")
zf = z[z.window == "full"]
KEYW = ["не подтверждена", "подтверждена по принятому критерию", "подтверждена частично", "недостаточно данных"]
kw = lambda s: next((k for k in KEYW if str(s).startswith(k)), None)  # noqa: E731

# ---- Холм семейства new_old (m = 12): p H1.1–H1.3 — из файла (выпуском R7 не менялись), p H1.7 — мои
import y5_dm as D  # noqa: E402

P = C.R / "moex_volatility/data/predictions/walk_forward/"
my17 = {}
for h in (1, 5, 22):
    o = pd.read_parquet(P / f"hybrid_adaptive_h{h}_annual.parquet")
    o["date"] = pd.to_datetime(o["date"])
    o = o.rename(columns={"rv_actual": "rv", "rv_pred": "f"})[["date", "ticker", "rv", "f"]]
    base = C.loss_frame(o[["date", "ticker", "rv"]].reset_index(drop=True), [o["f"].to_numpy()])
    Dt, n, ma, mb = D.dt_series(frames[h]["Гибрид"], base)
    my17[h] = D.dm_hln(Dt, h)[1]
no = zf[zf.family == "new_old"].copy()
pv = []
for _, r in no.iterrows():
    h = int(str(r["Горизонт"]).strip("h"))
    p = my17[h] if r["Гипотеза"].startswith("H1.7") else (0.00005 if str(r["p"]).startswith("<") else float(r["p"]))
    pv.append(p)
adj = D.holm(np.array(pv), m=12)
for (i, r), a, p in zip(no.iterrows(), adj, pv):
    fs = str(r["p скорр."])   # p H1.1–H1.3 в файле округлены до 4 знаков: допуск = округление p × множитель Холма (≤ 12)
    ck("Холм new_old (m = 12; H1.7 — мои p; допуск округления p файла)", (r["Гипотеза"][:5], r["Горизонт"]),
       (fs.startswith("<") and a < 1.5e-3) or (not fs.startswith("<") and abs(float(fs) - a) <= (0.00005 * 12 + 6e-5 if not r["Гипотеза"].startswith("H1.7") else 6e-5)))

# ---- слайд 13
t13, r13 = trows("SLAJD_13.md", ("| 2,45 | 1,86 |", "| 2,54 | 1,86 |") if MUT == 1 else None)
r13 = [r for r in r13 if len(r) == 8 and re.match(r"h\d+", r[1])]
for r in r13:
    h = int(re.match(r"h(\d+)", r[1]).group(1))
    key = "H1 (официальная" if r[0].startswith("H1 (официальная") else r[0][:30]
    s = zf[(zf["Гипотеза"].str.startswith(key)) & (zf["Горизонт"] == f"h{h}")]
    if len(s) != 1:
        ck("слайд 13 строка источника найдена", (r[0], h), False)
        continue
    s = s.iloc[0]
    dmv, ps = str(s["DM"]), str(s["p скорр."])
    ck("слайд 13 = FINAL_ZH5 (QLIKE, Δ, DM, p Холма)", (r[0][:14], h),
       r[2] == f4(float(s["QLIKE эталона"])) and r[3] == f4(float(s["QLIKE новой"])) and r[4] == sf(float(s["Δ, %"]), 2)
       and r[5] == ("—" if dmv in ("—", "nan") else sf(float(dmv), 2)) and r[6] == ("—" if ps == "—" else ("<0,0001" if ps.startswith("<") else sf(float(ps), 4))))
    ck("слайд 13 вывод (класс) = FINAL_ZH5", (r[0][:14], h), kw(r[7]) == kw(s["Вывод"]))
    for pre, b in (("H1 (", "HAR-J"), ("H1.4", "HAR-J"), ("H1.5", "XGBoost"), ("H1.6", "LightGBM")):
        if r[0].startswith(pre):
            me = mine(h, b)
            ck("слайд 13 = мой DM, основное семейство (М17, Δ, DM, p Холма, статус)", (pre, h), r[3] == f4(me.m17_hyb) and r[4] == sf(me.delta, 2)
               and (r[5] == "—" if np.isnan(me.dm) else r[5] == sf(me.dm, 2)) and r[6] == pf(me.p_holm) and (h == 22 or kw(r[7]) == me.status))
    for g, b in (("GJR", "GJR-GARCH"), ("LSTM", "LSTM"), ("GRU", "GRU")):
        if r[0].startswith("Гибрид против " + g):
            me = mine(h, b, "ext")
            ck("слайд 13 = мой DM, расширенное семейство", (g, h), r[2] == f4(me.m17_base) and r[3] == f4(me.m17_hyb) and r[4] == sf(me.delta, 2)
               and r[5] == sf(me.dm, 2) and r[6] == pf(me.p_holm) and (h == 22 or kw(r[7]) == me.status))
    if r[0].startswith("H1.7"):
        ck("слайд 13 H1.7 = мои DM/p (H1.7)", h, r[5] == sf(D.dm_hln(D.dt_series(frames[h]["Гибрид"], C.loss_frame(*(lambda o: (o[["date", "ticker", "rv"]].reset_index(drop=True), [o["f"].to_numpy()]))(
            pd.read_parquet(P / f"hybrid_adaptive_h{h}_annual.parquet").assign(date=lambda d: pd.to_datetime(d["date"])).rename(columns={"rv_actual": "rv", "rv_pred": "f"}))))[0], h)[0], 2))
print("слайд 13: строк таблицы", len(r13))

# ---- слайд 3, 4, 5, 14, 16 (значения гибрида и HAR-J)
h1 = mine(1, "HAR-J")
for fn in ("SLAJD_3.md", "SLAJD_14.md", "SLAJD_16.md"):
    t = (PR / fn).read_text(encoding="utf-8")
    if MUT == 3 and fn == "SLAJD_3.md":
        t = t.replace("| 0,6166 |", "| 0,6106 |")
    ck(f"{fn} p Холма h1 = мой", fn, f"| {pf(h1.p_holm)} |" in t)
    if fn in ("SLAJD_3.md", "SLAJD_16.md"):
        ck(f"{fn} QLIKE эталона/гибрида h1 = мои", fn, f"| {f4(h1.m17_base)} |" in t and f"| {f4(h1.m17_hyb)} |" in t and f"Δ {sf(h1.delta, 2)} %" in t.replace("Δ гибрида", "Δ") or f"| {sf(h1.delta, 2)} |" in t)
t3 = (PR / "SLAJD_3.md").read_text(encoding="utf-8")
if MUT == 3:
    t3 = t3.replace("| 0,6166 |", "| 0,6106 |")
ck("слайд 3 QLIKE гибрида h5 = мой (свои ключи FIX)", 5, f"| {f4(out[('Гибрид', 5)]['own_m17'])} |" in t3)
ck("слайд 3 QLIKE h22 = мой", 22, f"| {f4(out[('Гибрид', 22)]['own_m17'])} |" in t3)
ck("слайд 3: «цель не достигнута» h5 при 0,6166 > 0,600", 5, "цель не достигнута" in t3 and out[("Гибрид", 5)]["own_m17"] > 0.6)
t4 = (PR / "SLAJD_4.md").read_text(encoding="utf-8")
ck("слайд 4 статусы H1 по h = мои (h1, h5 не подтверждена; h22 недостаточно данных)", 0, mine(1, "HAR-J").status == "не подтверждена" and mine(5, "HAR-J").status == "не подтверждена" and "недостаточно данных" in t4)
t5 = (PR / "SLAJD_5.md").read_text(encoding="utf-8")
for b, (d_, p_) in (("XGBoost", ("1,66", "0,1712")), ("LightGBM", ("1,28", "0,0020"))):
    me = mine(1, b)
    ck(f"слайд 5 h1 против {b}", b, sf(me.delta, 2) == d_ and f4(me.p_holm) == p_ and f"| {d_} |" in t5 and f"| {p_} |" in t5)
for g, (d_, p_) in (("GJR-GARCH", ("17,87", "0,0008")), ("LSTM", ("26,23", "<0,0001")), ("GRU", ("24,87", "<0,0001"))):
    me = mine(1, g, "ext")
    ck(f"слайд 5 h1 против {g}", g, sf(me.delta, 2) == d_ and pf(me.p_holm) == p_)
ck("слайд 5: формулировка h5 — C7 ANC, на full не подтверждён; резерв — не достижение", 5, "C7 ANC" in t5 and "резерв — не достижение гибрида (47)" in t5)

# ---- слайд 7
t7, r7 = trows("SLAJD_7.md", ("| 0,6193 | 39236 |", "| 0,6166 | 39236 |") if MUT == 2 else None)
s19 = {}
for h in (1, 5, 22):
    for m in ("HAR-J", "XGBoost", "LightGBM", "GJR-GARCH", "LSTM", "GRU"):
        s19[(m, h)] = XB.slice19(*XB.get(m, h))[0]
    s19[("Гибрид", h)] = XB.slice19(*XB.hyb19(h))[0]
for r in r7:
    if len(r) == 7 and r[0] in ("HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU"):
        for j, h in enumerate((1, 5, 22)):
            ck("слайд 7 график: итог (срез 2019)", (r[0], h), r[2 + 2 * j] == f4(s19[(r[0], h)]))
    if len(r) == 6 and re.match(r"(HAR-J|Гибрид) h\d+", r[0]):
        m, h = re.match(r"(HAR-J|Гибрид) h(\d+)", r[0]).groups()
        h = int(h)
        ck("слайд 7 таблица: итог (М17 full, общие ключи) и n", (m, h), r[3] == f4(out[(m, h)]["m17"]) and r[4] == "39236")
    if len(r) == 9 and r[0].startswith("Гибрид против HAR-J"):
        h = int(re.search(r"h(\d+)", r[0]).group(1))
        me = mine(h, "HAR-J")
        ck("слайд 7 DM новый, p, p Холма, Δ", h, r[4] == sf(me.dm, 2) and r[5] == f4(me.p1) and r[6] == pf(me.p_holm) and r[7] == sf(me.delta, 2))
        ck("слайд 7 вывод", h, kw(r[8]) == (me.status if h != 22 else "недостаточно данных"))
for h, g in ((1, "+43"), (5, "+87"), (22, "+94")):
    ck("слайд 7 GJR к HAR-J, % (тест 2019)", h, f"{100 * (round(s19[('GJR-GARCH', h)], 4) / round(s19[('HAR-J', h)], 4) - 1):+.0f}" == g)

# ---- слайд 14, 16 (формулировки о гибриде h5)
for fn in ("SLAJD_14.md", "SLAJD_16.md"):
    t = (PR / fn).read_text(encoding="utf-8")
    ck(f"{fn}: h5 назван C7 ANC (не резервом HAR-C как достижением)", fn, "C7 ANC" in t and "0,6106" not in t and ("резерв HAR-C — справочно" in t or fn == "SLAJD_16.md"))

# ---- слайд 25
t25, r25 = trows("SLAJD_25.md", ("| 4,67 | 4,77", "| 4,69 | 4,77") if MUT == 4 else None)
for r in r25:
    if len(r) == 9 and r[1] in ("HAR-J", "Гибрид") and r[0] in ("QLIKE", "RMSE ×10⁴", "MAE ×10⁴"):
        key, d = {"QLIKE": ("m17", 4), "RMSE ×10⁴": ("rmse", 2), "MAE ×10⁴": ("mae", 2)}[r[0]]
        for j, h in enumerate((1, 5, 22)):
            ck("слайд 25 итог = мой пересчёт", (r[0], r[1], h), r[3 + 2 * j] == sf(out[(r[1], h)][key], d))
print()
for k, (a, b) in CNT.items():
    print(f"{k:72s} проверено {a:3d} расхождений {b}")
print("ВСЕГО", sum(a for a, b in CNT.values()), "расхождений", sum(b for a, b in CNT.values()))
