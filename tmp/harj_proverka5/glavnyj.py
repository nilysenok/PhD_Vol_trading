"""П5, главный скрипт (блок 12): три окна (1 год, 62 месяца, расширяющееся), тест Дибольда — Мариано, окно 62 мес. против расширяющегося,
влияние IRAO — своим счётом от исходной панели и сверка с файлами пакета. Запуск из корня копии:
    OMP_NUM_THREADS=2 python3 tmp/harj_proverka5/glavnyj.py
Счёт: панель и МНК — независимая библиотека прошлой проверки tmp/harj_proverka3/plib.py; тест, Холм, ядро Ньюи — Уэста — здесь, свои.
Модули models_v2/gl3v/harj_* и stat/core.py не импортируются. Панель читается с фильтром даты <= 03.02.2026 на чтении.
Допуски (GATES_P5.md): М17 1e-9; прогноз 1e-9 отн.; статистика и p 1e-6; числа пар — точно."""
import datetime
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, "tmp/harj_proverka3")
import plib as L  # noqa: E402

assert os.path.isdir("docs/plany/harj/OKNO2"), "запускать из корня копии"
L.N_MIN = 100  # порог карточки OKNO2 (отступление 250 -> 100, записано в карточке до счёта)
D2 = "docs/plany/harj/OKNO2"
SER = "data/regen/gl3v/HARJ/OKNO2"
OUT = "tmp/harj_proverka5/out"
os.makedirs(OUT, exist_ok=True)
LAM, LAGS, KUP = 0.625, (5, 6, 8, 10, 12), 1.25
RAS_M = 2000  # «расширяющееся»: нижняя граница окна раньше начала данных (09.06.2014)
WIN = {"O2.W12": 12, "O2.W62": 62, "O2.RAS": RAS_M}
NAME = {"O2.W12": "1 год", "O2.W62": "62 мес.", "O2.RAS": "расшир."}
YA, YB = range(2017, 2026), range(2017, 2027)
TOL_M, TOL_F, TOL_P = 1e-9, 1e-9, 1e-6
worst = {"m17": 0.0, "f": 0.0, "dm": 0.0}
bad = []


def csv(name):
    return pd.read_csv(f"{D2}/{name}", comment="#")


def cmp(kind, mine, theirs, what, tol):
    d = abs(float(mine) - float(theirs))
    worst[kind] = max(worst[kind], d)
    if not d <= tol:
        bad.append(f"{what}: моё {mine!r}, в пакете {theirs!r}, разница {d:.3e}")
    return d


def eq(mine, theirs, what):
    if mine != theirs:
        bad.append(f"{what}: моё {mine!r}, в пакете {theirs!r}")


def nw_lrv(x, lag):
    """Долгосрочная дисперсия, ядро Бартлетта, автоковариации с делителем T."""
    x = np.asarray(x, float)
    T, c = len(x), x - x.mean()
    v = math.fsum(c * c) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * math.fsum(c[k:] * c[:-k]) / T
    return v


def dm(d, h, lag):
    d = np.asarray(d, float)
    T = len(d)
    stat = d.mean() / math.sqrt(nw_lrv(d, lag) / T)
    hln = stat * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return {"T": T, "lag": lag, "mean_d": float(d.mean()), "dm_hln": hln, "p2": float(2.0 * sps.t.sf(abs(hln), T - 1)), "acf1": float(np.corrcoef(d[1:], d[:-1])[0, 1])}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p, kind="stable")
    out, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def losses(fr):
    d = fr[fr["rv"] > 0][["date", "ticker", "rv", "f"]].sort_values(["date", "ticker"]).reset_index(drop=True)
    d["q"] = L.qlike(d["rv"].to_numpy(), d["f"].to_numpy())
    return d


def dm_pair(fw, fb, h):
    """Окно против базовой на общих строках; d = потеря базовой − потеря окна (d > 0 — окно лучше)."""
    a, b = losses(fw), losses(fb)
    assert len(a) == len(b) and (a["date"].values == b["date"].values).all() and (a["ticker"].values == b["ticker"].values).all()
    diff = b["q"].to_numpy() - a["q"].to_numpy()
    card = pd.Series(diff).groupby(a["date"].to_numpy()).mean().sort_index().to_numpy()
    n = a.groupby("ticker")["q"].transform("size").to_numpy(float)
    assert a["ticker"].nunique() == 17
    proj = pd.Series(diff / (17.0 * n)).groupby(a["date"].to_numpy()).sum().sort_index().to_numpy()
    T = len(proj)
    return {"карточка": dm(card, h, h - 1), "проект": dm(proj, h, h - 1 + math.ceil(4 * (T / 100.0) ** (2.0 / 9.0)))}


t0 = datetime.datetime.now()
print(f"П5 главный скрипт; начало {t0:%d.%m.%Y %H:%M:%S}")
panel = L.read_panel()
mx = max(g["date"].max() for g in panel.values())
assert mx <= L.LIMIT
print(f"панель: 17 бумаг, даты {min(g['date'].min() for g in panel.values()).date()} — {mx.date()} (позже 03.02.2026 не читалось)")

# ---------- ОКНА ----------
print("\n=== ОКНА: свой счёт и сверка с пакетом ===")
m17c, t19c, goda, tik = csv("OKNO2_M17.csv"), csv("OKNO2_T2019.csv"), csv("OKNO2_GODA.csv"), csv("OKNO2_TIKERY.csv")
R, INFO, MY = {}, {}, {}
n_full = n_test = 0
for wid, okno in WIN.items():
    key = (LAM, LAGS, okno, KUP)
    for h in L.H:
        fa, ia = L.run_full(panel, key, h, YA)
        fy, iy = L.run_full(panel, key, h, [2026])
        ft, it = L.run_test(panel, key, h)
        n_full, n_test = n_full + 1, n_test + 1
        assert (fy["tp"] <= L.LIMIT).all() and (fa["tp"] <= L.LIMIT).all()
        both = pd.concat([fa, fy], ignore_index=True)
        R[(wid, h)], INFO[(wid, h)] = {"A": fa, "B": both, "Y": fy, "T": ft}, {"A": ia, "Y": iy, "T": it}
        v = {"A": L.m17(fa, YA), "B": L.m17(both, YB), "26": L.m17(fy, [2026]), "T": L.m17(ft, [2019]), "G": L.mean9(fa)}
        MY[(wid, h)] = v
        row = m17c[(m17c["okno"] == wid) & (m17c["h"] == h)].set_index("period")
        cmp("m17", v["A"], row.loc["A", "m17"], f"{wid} h{h} 2017–2025", TOL_M)
        cmp("m17", v["B"], row.loc["B", "m17"], f"{wid} h{h} до 03.02.2026", TOL_M)
        cmp("m17", v["26"], row.loc["2026", "m17"], f"{wid} h{h} янв–фев 2026", TOL_M)
        cmp("m17", v["G"], row.loc["A", "m17_sred_godovykh"], f"{wid} h{h} среднее девяти годовых", TOL_M)
        eq(int(fa["repl"].sum()), int(row.loc["A", "n_zamen"]), f"{wid} h{h} число замен 2017–2025")
        eq(len(fa), int(row.loc["A", "n_strok"]), f"{wid} h{h} число строк 2017–2025")
        eq(len(fy), int(row.loc["2026", "n_strok"]), f"{wid} h{h} число строк 2026")
        na = [r["n"] for r in ia]
        eq((min(na), float(np.median(na))), (int(row.loc["A", "n_par_min"]), float(row.loc["A", "n_par_med"])), f"{wid} h{h} пар мин/медиана")
        tr = t19c[(t19c["okno"] == wid) & (t19c["h"] == h)].iloc[0]
        cmp("m17", v["T"], tr["m17_test2019"], f"{wid} h{h} тест 2019", TOL_M)
        nt = [r["n"] for r in it]
        eq((min(nt), float(np.median(nt))), (int(tr["n_par_min"]), float(tr["n_par_med"])), f"{wid} h{h} тест 2019 пар мин/медиана")
        eq((str(min(r["tr_min"] for r in it))[:10], str(max(r["tr_max"] for r in it))[:10], str(max(r["tp_max"] for r in it))[:10]),
           (tr["obuchenie_ot"], tr["obuchenie_do"], tr["cel_do"]), f"{wid} h{h} тест 2019 границы обучения")
        for y in YB:
            g = goda[(goda["okno"] == wid) & (goda["h"] == h) & (goda["god"] == y)].iloc[0]
            cmp("m17", L.m17(both, [y]), g["m17_goda"], f"{wid} h{h} год {y}", TOL_M)
        pa, pb = L.per_ticker(fa, YA), L.per_ticker(both, YB)
        for _, g in tik[(tik["okno"] == wid) & (tik["h"] == h)].iterrows():
            cmp("m17", pa[g["ticker"]], g["qlike_A"], f"{wid} h{h} {g['ticker']} A", TOL_M)
            cmp("m17", pb[g["ticker"]], g["qlike_B"], f"{wid} h{h} {g['ticker']} B", TOL_M)
        # ряды пакета: прогноз, признак замены, число пар
        for kind, mine, info in (("full", fa, ia), ("y2026", fy, iy), ("T2019", ft, it)):
            path = f"{SER}/{wid}.T2019_h{h}.parquet" if kind == "T2019" else f"{SER}/{wid}.h{h}.{kind}.parquet"
            p = pd.read_parquet(path)
            assert pd.to_datetime(p["date"]).max() <= L.LIMIT and pd.to_datetime(p["tp"]).max() <= L.LIMIT
            m = mine.merge(p[["date", "ticker", "f", "repl", "n_train", "step"]], on=["date", "ticker"], how="outer", suffixes=("", "_p"), indicator=True)
            eq(int((m["_merge"] != "both").sum()), 0, f"{wid} h{h} {kind}: строк вне пересечения с рядом пакета")
            m = m[m["_merge"] == "both"]
            rel = float((np.abs(m["f"] - m["f_p"]) / m["f_p"]).max())
            worst["f"] = max(worst["f"], rel)
            if not rel <= TOL_F:
                bad.append(f"{wid} h{h} {kind}: прогноз расходится с рядом пакета, отн. {rel:.3e}")
            eq(int((m["repl"].to_numpy(bool) != m["repl_p"].to_numpy(bool)).sum()), 0, f"{wid} h{h} {kind}: признак замены")
            if kind != "T2019":
                n_mine = {(r["ticker"], r["Y"]): r["n"] for r in info}
                n_pack = {(t, int(s)): int(n) for t, s, n in m[["ticker", "step_p", "n_train"]].drop_duplicates().itertuples(index=False)}
                eq(n_mine == n_pack, True, f"{wid} h{h} {kind}: число пар по (бумага, якорь)")
            else:
                n_pack = {t: int(n) for t, n in m[["ticker", "n_train"]].drop_duplicates().itertuples(index=False)}
                eq({r["ticker"]: r["n"] for r in info} == n_pack, True, f"{wid} h{h} T2019: число пар по бумаге")

for per, lab in (("A", "2017–2025"), ("B", "2017 — 03.02.2026"), ("26", "январь–февраль 2026"), ("T", "тест 2019"), ("G", "среднее девяти годовых")):
    print(f"\nМ17, {lab} (в скобках — к 62 мес., %):")
    print(f"{'окно':<9}{'h1':>18}{'h5':>18}{'h22':>18}")
    for wid in WIN:
        s = "".join(f"{MY[(wid, h)][per]:>10.6f}({100 * (MY[(wid, h)][per] / MY[('O2.W62', h)][per] - 1):+6.2f})" for h in L.H)
        print(f"{NAME[wid]:<9}{s}")
print(f"\nсверка с OKNO2_M17/T2019/GODA/TIKERY.csv: наибольшее расхождение М17 {worst['m17']:.2e} (допуск {TOL_M:.0e}); прогнозы против рядов пакета: отн. {worst['f']:.2e} (допуск {TOL_F:.0e})")
n_ok = len(bad)
print("G1 OK" if not bad else f"G1 НЕ OK: {len(bad)} расхождений")

# ---------- ТЕСТ ----------
print("\n=== ТЕСТ Дибольда — Мариано против 62 мес. (d > 0 — окно лучше; p двусторонний) ===")
dmc = csv("OKNO2_DM.csv")
MYP = {}
print(f"{'окно':<8}{'h':>3}{'пер':>4} {'вариант':<9}{'T':>5}{'лаг':>4}{'DM(HLN)':>9}{'p':>8}{'p Холма':>9}{'ACF1':>7}")
for h in L.H:
    for per in ("A", "B"):
        for var in ("карточка", "проект"):
            grp = dmc[(dmc["h"] == h) & (dmc["period"] == per) & (dmc["variant"] == var)].set_index("okno")
            assert len(grp) == 6
            p_all = grp["p2"].copy()
            for wid in ("O2.W12", "O2.RAS"):
                r = dm_pair(R[(wid, h)][per], R[("O2.W62", h)][per], h)[var]
                MYP[(wid, h, per, var)] = r
                g = grp.loc[wid]
                eq((r["T"], r["lag"]), (int(g["T"]), int(g["lag"])), f"DM {wid} h{h} {per} {var}: T и лаг")
                for k in ("mean_d", "dm_hln", "p2", "acf1"):
                    cmp("dm", r[k], g[k], f"DM {wid} h{h} {per} {var}: {k}", TOL_P)
                p_all[wid] = r["p2"]  # мои p двух окон; p четырёх остальных — из csv (без пересчёта)
            hm = pd.Series(holm(p_all.to_numpy()), index=p_all.index)
            for wid in grp.index:
                cmp("dm", hm[wid], grp.loc[wid, "p2_holm"], f"Холм {wid} h{h} {per} {var}", TOL_P)
            for wid in ("O2.W12", "O2.RAS"):
                r = MYP[(wid, h, per, var)]
                r["holm"] = float(hm[wid])
                print(f"{NAME[wid]:<8}{h:>3}{per:>4} {var:<9}{r['T']:>5}{r['lag']:>4}{r['dm_hln']:>+9.2f}{r['p2']:>8.4f}{r['holm']:>9.4f}{r['acf1']:>+7.2f}")
print(f"сверка с OKNO2_DM.csv: наибольшее расхождение {worst['dm']:.2e} (допуск {TOL_P:.0e})")
print("G3 OK" if len(bad) == n_ok else f"G3 НЕ OK: {len(bad) - n_ok} расхождений")
n_ok = len(bad)

# ---------- 62 МЕС. ПРОТИВ РАСШИРЯЮЩЕГОСЯ ----------
print("\n=== 62 МЕС. ПРОТИВ РАСШИРЯЮЩЕГОСЯ: пар на регрессию (медиана по бумагам) и равенство рядов ===")
rasc = csv("OKNO2_RAS.csv")
print(f"{'год':<6}{'h1':>11}{'h5':>11}{'h22':>11}  равны")
diff_years = set()
for y in YB:
    cells, same_all = [], True
    for h in L.H:
        k = "Y" if y == 2026 else "A"
        na = {r["ticker"]: r["n"] for r in INFO[("O2.W62", h)][k] if r["Y"] == y}
        nb = {r["ticker"]: r["n"] for r in INFO[("O2.RAS", h)][k] if r["Y"] == y}
        a, b = (R[(w, h)][k] for w in ("O2.W62", "O2.RAS"))
        a, b = a[a["step"] == y], b[b["step"] == y]
        same = len(a) == len(b) and np.array_equal(a["f"].to_numpy(), b["f"].to_numpy()) and np.array_equal(a["repl"].to_numpy(), b["repl"].to_numpy())
        same_all &= same
        ma, mb = float(np.median(list(na.values()))), float(np.median(list(nb.values())))
        g = rasc[(rasc["god"] == y) & (rasc["h"] == h)].iloc[0]
        eq((ma, mb, na == nb, bool(same), len(a)), (float(g["n_par_med_okno62"]), float(g["n_par_med_rasshir"]), bool(g["pary_ravny_po_bumagam"]), bool(g["ryady_ravny"]), int(g["n_strok"])), f"RAS год {y} h{h}")
        cells.append(f"{ma:.0f}/{mb:.0f}")
    if not same_all:
        diff_years.add(y)
    print(f"{y:<6}{cells[0]:>11}{cells[1]:>11}{cells[2]:>11}  {'да' if same_all else 'нет'}")
eq(sorted(diff_years), [2021, 2022, 2023, 2024, 2025, 2026], "годы различия окна 62 мес. и расширяющегося")
print(f"годы различия: {sorted(diff_years)}")
print("G5 OK" if len(bad) == n_ok else f"G5 НЕ OK: {len(bad) - n_ok} расхождений")
n_ok = len(bad)

# ---------- УТЕЧКИ ----------
print("\n=== УТЕЧКИ: границы обучения моих прогонов ===")
leak = 0
for (wid, h), inf in INFO.items():
    for r in inf["A"] + inf["Y"]:
        if not (pd.Timestamp(r["tr_max"]) <= pd.Timestamp(r["Y"] - 2, 12, 31) and pd.Timestamp(r["tp_max"]) < pd.Timestamp(r["Y"], 1, 1)):
            leak += 1
    for r in inf["T"]:
        if not (pd.Timestamp(r["tr_max"]) <= pd.Timestamp("2017-12-31") and pd.Timestamp(r["tp_max"]) <= pd.Timestamp("2017-12-31")):
            leak += 1
eq(leak, 0, "обучений с датой после конца Y−2 или целью не раньше 01.01.Y")
print(f"обучений (бумага × якорь × окно × h) с нарушением границы: {leak}; при этих границах прогнозы равны рядам пакета (отн. {worst['f']:.2e})")
print("G10 (часть главного скрипта) OK" if len(bad) == n_ok else "G10 НЕ OK")
n_ok = len(bad)

# ---------- IRAO ----------
print("\n=== IRAO: базовая без исключения дефектных пар из обучения ===")
days = []
for t in L.TICKERS:
    pt = L.prep_ticker(panel[t], LAGS, LAM)
    days += [(t, str(d)[:10]) for d in pt["date"][pt["defect"]]]
print(f"дней по правилу |ln(close_t/close_(t−1))| > ln 5 (17 бумаг, до 31.12.2025): {len(days)} — {days}")
eq(days, [("IRAO", "2015-01-20")], "дефектные дни по правилу")
spr = json.load(open("docs/plany/harj/PRILOZHENIE/SCHET_SPRAVKA.json", encoding="utf-8"))
pti = L.prep_ticker(panel["IRAO"], LAGS, LAM)
print(f"{'h':<4}{'пар':>4}  {'t от':<11}{'t до':<11}{'в оценке 2017–2025':>19}")
for h in L.H:
    pr = L.pairs(pti, h, LAM, LAGS)
    m = pr["bad"] & pti["ok"] & np.isfinite(pr["y"]) & ~np.isnat(pr["tp"])
    d = pd.DatetimeIndex(pti["date"][m])
    n_ev = int(((d.year >= 2017) & (d.year <= 2025)).sum())
    print(f"h{h:<3}{int(m.sum()):>4}  {str(d.min().date()):<11}{str(d.max().date()):<11}{n_ev:>19}")
    eq((int(m.sum()), n_ev), (spr["пары"][str(h)]["pary_iz_obucheniya"], spr["пары"][str(h)]["v_strokah_ocenki_2017_2025"]), f"IRAO h{h}: пар из обучения / в оценке")
    MY[("pary", h)] = (int(m.sum()), str(d.min().date()), str(d.max().date()), n_ev)
orig = L.prep_ticker


def prep_no_excl(g, lags, lam, lag_sign=1):
    pt = orig(g, lags, lam, lag_sign)
    pt["defect"] = np.zeros(len(pt["defect"]), bool)  # вариант «без исключения»: дефектный день не помечается
    return pt


L.prep_ticker = prep_no_excl
NOEX = {}
try:
    for h in L.H:
        fa, _ = L.run_full(panel, (LAM, LAGS, 62, KUP), h, YA)
        ft, _ = L.run_test(panel, (LAM, LAGS, 62, KUP), h)
        n_full, n_test = n_full + 1, n_test + 1
        NOEX[("full", h)], NOEX[("t2019", h)] = L.m17(fa, YA), L.m17(ft, [2019])
finally:
    L.prep_ticker = orig
GOAL = {"full": L.FULL_GOAL, "t2019": L.TEST_GOAL}
print(f"\n{'число':<11}{'с исключ.':>10}{'без исключ.':>12}{'изм., %':>9}{'пакет без искл.':>16}{'разница':>10}{'к цели с/без, %':>18}")
dev_w, dev_wo, chg = [], [], []
for kind in ("full", "t2019"):
    for h in L.H:
        w = MY[("O2.W62", h)]["A" if kind == "full" else "T"]
        wo, pk = NOEX[(kind, h)], spr["без_исключения"][kind][str(h)]
        cmp("m17", w, spr["с_исключением"][kind][str(h)], f"IRAO с исключением {kind} h{h}", TOL_M)
        d = cmp("m17", wo, pk, f"IRAO без исключения {kind} h{h}", TOL_M)
        a, b = L.pct(w, GOAL[kind][h]), L.pct(wo, GOAL[kind][h])
        dev_w.append(abs(a)), dev_wo.append(abs(b)), chg.append(100 * (wo / w - 1))
        print(f"h{h:<2} {kind:<7}{w:>10.6f}{wo:>12.6f}{chg[-1]:>+9.2f}{pk:>16.6f}{d:>10.1e}{a:>+9.2f}{b:>+9.2f}")
print(f"изменение шести чисел: от {min(chg):+.2f} до {max(chg):+.2f} %; наибольшее отклонение от целей: с исключением {max(dev_w):.3f} %, без исключения {max(dev_wo):.3f} %")
for mine, theirs, what in ((max(dev_w), 1.428, "D с исключением"), (max(dev_wo), 17.647, "D без исключения"), (min(chg), 2.5, "наименьшее изменение"), (max(chg), 17.0, "наибольшее изменение")):
    if abs(mine - theirs) > 0.06:
        bad.append(f"IRAO {what}: моё {mine:.3f}, заявлено {theirs}")
print("G7 OK" if len(bad) == n_ok else f"G7 НЕ OK: {len(bad) - n_ok} расхождений")

# ---------- итог ----------
json.dump({"m17": {f"{w}|h{h}": v for (w, h), v in MY.items() if w != "pary"}, "pary_irao": {f"h{h}": MY[("pary", h)] for h in L.H},
           "dm": {"|".join(map(str, k)): v for k, v in MYP.items()}, "bez_isklyucheniya": {f"{k}|h{h}": v for (k, h), v in NOEX.items()},
           "worst": worst, "rashozhdeniya": bad}, open(f"{OUT}/glavnyj.json", "w"), ensure_ascii=False, indent=1)
with open(f"{OUT}/progony.log", "a", encoding="utf-8") as fh:
    fh.write(f"{t0:%d.%m.%Y %H:%M:%S} прогонов full {n_full} (из них якорь 2026 считается отдельно: 9), актов теста 2019 {n_test}; расхождений {len(bad)}\n")
print(f"\nпрогонов в этом запуске: full 2017–2025 — {n_full} (9 окон × h и 3 без исключения IRAO), якорь 2026 — 9, актов теста 2019 — {n_test}")
print(f"время: {(datetime.datetime.now() - t0).total_seconds():.0f} с")
if bad:
    print(f"РАСХОЖДЕНИЯ ({len(bad)}):")
    for x in bad[:60]:
        print("  ", x)
    sys.exit(1)
print("ГЛАВНЫЙ OK")
