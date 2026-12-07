"""П4, G3–G5: ряды ITOG2/ryady и ITOG2/ryady_2026.

G3: sha256 из README (и VERSIYA.json) равны фактическим; csv равен parquet; числа из файлов потерь равны заявленным.
G4: мои прогнозы (out/moj_*.parquet, главный скрипт) совпадают с рядами пакета; допуск 1e-9 относительный (назван до счёта).
G5: во всех файлах обоих каталогов нет date и tp позже 03.02.2026.
"""
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moj as M

R1, R2 = f"{M.ITOG2}/ryady", f"{M.ITOG2}/ryady_2026"
P = f"HARJ_{M.VERSIYA}"
osh = []


def bad(s):
    osh.append(s)
    print("РАСХОЖДЕНИЕ:", s)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def csv(p):
    d = pd.read_csv(p, float_precision="round_trip", parse_dates=["date", "tp"])
    return d


def ravny(a, b):
    """Побитное равенство кадров (NaN равен NaN)."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind == "f" or y.dtype.kind == "f":
            x, y = x.astype(float), y.astype(float)
            if not ((x == y) | (np.isnan(x) & np.isnan(y))).all():
                return False
        elif not (x == y).all():
            return False
    return True


# ---------- G3: sha256
print("== sha256")
for kat, nado in ((R1, 48), (R2, 12)):
    txt = open(f"{kat}/README.md", encoding="utf-8").read()
    zap = dict(re.findall(r"^(HARJ_\S+\.(?:csv|parquet)) — ([0-9a-f]{64})$", txt, flags=re.M))
    fakt = {os.path.basename(p): sha(p) for p in sorted(glob.glob(f"{kat}/HARJ_*"))}
    net = sorted(set(fakt) - set(zap)) + sorted(set(zap) - set(fakt))
    ne = [n for n in zap if n in fakt and zap[n] != fakt[n]]
    print(f"{os.path.relpath(kat, M.ROOT)}: файлов {len(fakt)}, в README {len(zap)}, sha256 равны у {len(zap) - len(ne)}; лишних или пропавших {len(net)}")
    if len(fakt) != nado or net or ne:
        bad(f"{kat}: sha256 — файлов {len(fakt)} (ждали {nado}), не в списке {net}, не равны {ne}")
ver = json.load(open(f"{M.ITOG2}/VERSIYA.json", encoding="utf-8"))
nv = 0
for kl, kat in (("sha256", R1), ("sha256_ryady_2026", R2)):
    for n, s in ver[kl].items():
        nv += 1
        if sha(f"{kat}/{n}") != s:
            bad(f"VERSIYA.json: {n}")
print(f"VERSIYA.json: записей {nv}, все равны фактическим: {not any('VERSIYA' in o for o in osh)}")

# ---------- G3: csv = parquet
print("== csv и parquet")
par = 0
for p in sorted(glob.glob(f"{R1}/HARJ_*.parquet") + glob.glob(f"{R2}/HARJ_*.parquet")):
    a, b = pd.read_parquet(p), csv(p[:-8] + ".csv")
    par += 1
    if not ravny(a, b):
        bad(f"csv не равен parquet: {os.path.basename(p)}")
print(f"пар csv/parquet {par}, побитно равны: {not any('csv не равен' in o for o in osh)}")

# ---------- G3: числа из файлов потерь; G4: мои прогнозы; G5: даты
ZA = {1: "0.482459", 5: "0.729579", 22: "0.901400"}
ZB = {1: "0.482583", 5: "0.730143", 22: "0.904356"}
ZT = {1: "0.298536", 5: "0.407206", 22: "0.462513"}
Z26 = {1: "0.608453", 5: "0.602030", 22: "0.738240"}
SNYATO = {1: 17, 5: 85, 22: 374}
STROK = {1: (39492, 163), 5: (39492, 55), 22: (39492, 33)}
STROK_T = {1: 1, 5: 0, 22: 0}
S26 = {1: (442, 26, "2026-02-02", 11), 5: (374, 22, "2026-01-29", 0), 22: (85, 5, "2026-01-12", 1)}
hud_f, hud_gde = 0.0, ""


def sravni(moj, pak, imya):
    """Мои прогнозы против ряда пакета: ключи, tp, rv, repl равны; f — относительное расхождение."""
    global hud_f, hud_gde
    m = moj.merge(pak, on=["ticker", "date"], how="outer", suffixes=("_m", "_p"), indicator=True)
    if not (m["_merge"] == "both").all() or len(m) != len(moj) or len(m) != len(pak):
        bad(f"{imya}: наборы строк разные (мои {len(moj)}, пакет {len(pak)}, общих {(m['_merge'] == 'both').sum()})")
        return
    if not (m["tp_m"] == m["tp_p"]).all():
        bad(f"{imya}: даты цели разные")
    if not (m["rv_m"] == m["rv_p"]).all():
        bad(f"{imya}: rv разные, наибольшее {np.abs(m['rv_m'] - m['rv_p']).max():.2e}")
    nz = int((m["repl_m"] != m["repl_p"]).sum())
    if nz:
        bad(f"{imya}: флаг repl разный в {nz} строках")
    rel = (np.abs(m["f_m"] - m["f_p"]) / m["f_p"]).max()
    if rel > hud_f:
        hud_f, hud_gde = rel, imya
    if rel > 1e-9:
        bad(f"{imya}: прогноз f расходится, наибольшее относительное {rel:.2e}")
    print(f"  {imya}: строк {len(m)}, repl равны, наибольшее относительное расхождение f {rel:.2e}")


print("== файлы потерь, ряды, мои прогнозы")
for h in M.GORIZONTY:
    mf, my, mt = M.moi_ryady(h)
    ryad, pot = pd.read_parquet(f"{R1}/{P}_h{h}.parquet"), pd.read_parquet(f"{R1}/{P}_POTERI_full_h{h}.parquet")
    rt, pt = pd.read_parquet(f"{R1}/{P}_T2019_h{h}.parquet"), pd.read_parquet(f"{R1}/{P}_POTERI_T2019_h{h}.parquet")
    r26 = pd.read_parquet(f"{R2}/{P}_Y2026_h{h}.parquet")
    # файл потерь = ряд + столбцы
    if not ravny(pot[list(ryad.columns)], ryad) or not ravny(pt[list(rt.columns)], rt):
        bad(f"h{h}: столбцы ряда в файле потерь не равны ряду")
    for d, im in ((pot, "full"), (pt, "T2019")):
        moya = np.where(d["rv"] > 0, M.qlike(d["rv"], d["f"]), np.nan)
        dl = np.nanmax(np.abs(moya - d["loss"].to_numpy()))
        if dl > 1e-12 or not (np.isnan(moya) == d["loss"].isna().to_numpy()).all():
            bad(f"h{h} {im}: столбец loss не равен r − ln r − 1 (до {dl:.2e})")
        if not (d["god"] == d["date"].dt.year).all() or not (d["tp_le_2025"] == (d["tp"] <= pd.Timestamp("2025-12-31"))).all():
            bad(f"h{h} {im}: god или tp_le_2025")
    if not (pot["v_m17"] == ((pot["rv"] > 0) & pot["god"].between(2017, 2025))).all():
        bad(f"h{h}: v_m17 full не равен «rv > 0 и год 2017–2025»")
    if not (pt["v_m17"] == ((pt["rv"] > 0) & (pt["rol"] == "test2019"))).all() or not ((pt["rol"] == "test2019") == (pt["god"] == 2019)).all():
        bad(f"h{h}: v_m17 теста не равен «rv > 0 и rol = test2019»")
    if not (ryad["step"] == ryad["date"].dt.year).all():
        bad(f"h{h}: step ряда full не равен году даты")
    A = pot[pot["v_m17"]].groupby("ticker")["loss"].mean().mean()
    B = pot[pot["v_m17"] & pot["tp_le_2025"]].groupby("ticker")["loss"].mean().mean()
    T = pt[pt["v_m17"]].groupby("ticker")["loss"].mean().mean()
    sn = int((pot["v_m17"] & ~pot["tp_le_2025"]).sum())
    J = M.m17(r26, [2026])
    print(f"h{h}: А {A:.6f} (заявлено {ZA[h]}); Б {B:.6f} ({ZB[h]}), снято строк {sn} ({SNYATO[h]}); тест 2019 {T:.6f} ({ZT[h]}); янв–фев 2026 {J:.6f} ({Z26[h]})")
    if (f"{A:.6f}", f"{B:.6f}", f"{T:.6f}", f"{J:.6f}", sn) != (ZA[h], ZB[h], ZT[h], Z26[h], SNYATO[h]):
        bad(f"h{h}: числа из файлов потерь не равны заявленным")
    st = (len(ryad), int(ryad["repl"].sum()))
    stt = (len(rt), int((rt["rol"] == "val2018").sum()), int((rt["rol"] == "test2019").sum()), int(rt["repl"].sum()))
    s26 = (len(r26), r26["date"].nunique(), str(r26["date"].max().date()), int(r26["repl"].sum()))
    print(f"  строк full {st[0]}, замен {st[1]}; T2019 строк {stt[0]} (val2018 {stt[1]}, test2019 {stt[2]}), замен {stt[3]}; 2026: строк {s26[0]}, дат {s26[1]}, последняя {s26[2]}, замен {s26[3]}; rv ≤ 0 в full: {int((ryad['rv'] <= 0).sum())}")
    if st != STROK[h] or stt != (8602, 4318, 4284, STROK_T[h]) or s26 != S26[h]:
        bad(f"h{h}: число строк или замен не равно README")
    sravni(mf[["ticker", "date", "tp", "rv", "f", "repl"]], ryad, f"full h{h}")
    sravni(mt[["ticker", "date", "tp", "rv", "f", "repl"]], rt, f"T2019 h{h}")
    sravni(my[["ticker", "date", "tp", "rv", "f", "repl"]], r26, f"Y2026 h{h}")
print(f"G4: наибольшее относительное расхождение моих прогнозов с рядами пакета {hud_f:.2e} ({hud_gde}); допуск 1e-9")

print("== даты")
md, mtp, nf = pd.Timestamp("1900-01-01"), pd.Timestamp("1900-01-01"), 0
for p in sorted(glob.glob(f"{R1}/HARJ_*") + glob.glob(f"{R2}/HARJ_*")):
    d = pd.read_parquet(p, columns=["date", "tp"]) if p.endswith(".parquet") else csv(p)
    nf += 1
    md, mtp = max(md, d["date"].max()), max(mtp, d["tp"].max())
    if d["date"].max() > M.KONEC or d["tp"].max() > M.KONEC:
        bad(f"дата позже 03.02.2026: {os.path.basename(p)}")
print(f"файлов {nf}; наибольшая дата прогноза {md.date()}, наибольшая дата цели {mtp.date()}; строк с датами с 02.03.2026: {0 if max(md, mtp) <= M.KONEC else 'ЕСТЬ'}")
kf = max(pd.read_parquet(f"{R1}/{P}_h{h}.parquet")["tp"].max() for h in M.GORIZONTY)
print(f"наибольшая дата цели в рядах full базовой: {kf.date()}")

print(f"расхождений: {len(osh)}")
if osh:
    print("G3–G5 НЕ ЗАКРЫТЫ")
    sys.exit(1)
print("G3 OK; G4 OK; G5 OK")
