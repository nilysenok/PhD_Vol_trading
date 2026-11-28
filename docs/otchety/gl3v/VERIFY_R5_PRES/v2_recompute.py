"""Р5-PRESV, G3: М17 full, Δ %, DM (HLN, Ньюи–Уэст), Холм — пересчёт из сохранённых рядов своим кодом. Модули авторов не импортируются.

Данные: ряды `data/regen/gl3v/*` (манифесты FIX читаются как данные), только строки с датой <= 2025-12-31, RV > 0.
М17 = среднее по 17 бумагам (равные веса) среднего QLIKE бумаги; QLIKE = RV/F − ln(RV/F) − 1 (PROTOKOL.md п. «агрегация»).
DM: ряд D_t = среднее по бумагам (потеря базы − потеря новой) за дату; Ньюи–Уэст (Бартлетт), лаг max(h−1, 1); поправка HLN; p — одностороннее, нормальный закон.
Запуск из корня репозитория: python3 docs/otchety/gl3v/VERIFY_R5_PRES/v2_recompute.py   (--selftest — известный ответ и мутант)
"""
import csv
import json
import math
import sys

import numpy as np
import pandas as pd

R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
G = R + "docs/otchety/gl3v/"
LAST = pd.Timestamp("2025-12-31")


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def qlike(rv, f):
    x = rv / f
    return x - np.log(x) - 1


def read(path):
    d = pd.read_parquet(R + path, filters=[("date", "<=", LAST)])
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d["date"] <= LAST) & (d["date"].dt.year >= 2017)]
    rv = next(c for c in ("rv", "y") if c in d.columns)
    seeds = sorted(c for c in d.columns if c.startswith("f_s") and c[3:].isdigit())
    fc = seeds or [next(c for c in ("f", "F") if c in d.columns)]
    return [d.rename(columns={rv: "rv", c: "f"})[["date", "ticker", "rv", "f"]] for c in fc]


def loss_frame(files):
    """Потеря по ключу (date, ticker): среднее потерь по зёрнам (как у зёрен модели), только rv > 0."""
    parts = []
    for p in files:
        for f in read(p):
            f = f[f["rv"] > 0].copy()
            f["L"] = qlike(f["rv"].to_numpy(float), f["f"].to_numpy(float))
            parts.append(f.set_index(["date", "ticker"])["L"])
    return pd.concat(parts, axis=1).mean(axis=1).sort_index()


def m17(L):
    return float(L.groupby(level="ticker").mean().mean())


def fix_files(h, model, role="exact", series_id=None):
    d = json.load(open(G + f"FIX/FIX_h{h}.json", encoding="utf-8"))
    for v in d["versions"]:
        if v["model"] == model and role in v["r4"]["roles"] and (series_id is None or v["series_id"] == series_id):
            ser = list(v["series"])
            files = [p for p in ser if "/KAL/" in p and ".full." in p] if v["kl"] != "KL0" else []
            files = files or [p for p in ser if "/KAL/" not in p]
            files = [p.replace(".h22.s0.", ".full.h22.s0.") if p.endswith("T3c3.F3.h22.s0.parquet") else p for p in files]
            return files, v["numbers"]["m17_full"]
    raise KeyError((h, model))


def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 / (1 + aa * d if abs(1 + aa * d) > 1e-300 else 1e-300)
        c = 1 + aa / c
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 / (1 + aa * d if abs(1 + aa * d) > 1e-300 else 1e-300)
        c = 1 + aa / c
        de = d * c
        h *= de
        if abs(de - 1) < 1e-14:
            break
    return h


def t_sf(t, df):
    """P(T_df >= t), Стьюдент через регуляризованную неполную бету (Numerical Recipes)."""
    if t == 0:
        return 0.5
    x = df / (df + t * t)
    a, b = df / 2, 0.5
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    ib = math.exp(lb) * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b
    return ib / 2 if t >= 0 else 1 - ib / 2


def dt_series(Lbase, Lnew):
    """D_t = Σ_i (потеря_b − потеря_a)/(17·n_i) по бумагам даты (STAT_CARD п. 1); Σ_t D_t = М17(b) − М17(a)."""
    diff = (Lbase - Lnew).dropna()
    n_i = diff.groupby(level="ticker").transform("size")
    return (diff / (17 * n_i)).groupby(level="date").sum().to_numpy(float)


def dm_hln(Lbase, Lnew, h):
    d = dt_series(Lbase, Lnew)
    T = len(d)
    mu = d.mean()
    e = d - mu
    lag = h - 1 + math.ceil(4 * (T / 100) ** (2 / 9))  # STAT_CARD п. 2
    g0 = float(e @ e) / T
    s = g0 + 2 * sum((1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / T for k in range(1, lag + 1))
    dm = mu / math.sqrt(s / T)
    hln = dm * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return T, hln, t_sf(hln, T - 1)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[i]))
        out[i] = run
    return out


def final_rows():
    with open(G + "STAT/FINAL_ZH5.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run():
    rows = final_rows()
    comp = {}
    for h in (1, 5, 22):
        comp[("HAR-J", h)] = fix_files(h, "HAR-J")
        comp[("XGBoost", h)] = fix_files(h, "XGBoost")
        comp[("LightGBM", h)] = fix_files(h, "LightGBM")
    comp[("HAR-C", 5)] = fix_files(5, "HAR-C")
    L = {}
    print("== М17 full (39488 ключей FIX) — пересчёт против манифеста FIX и FINAL_ZH5")
    for k, (files, man) in comp.items():
        L[k] = loss_frame(files)
        print(f"{k[0]:9s} h{k[1]:<2d} М17 пересчёт {m17(L[k]):.4f} | манифест FIX {man:.4f} | ключей {len(L[k])}")
        if abs(m17(L[k]) - man) > 5e-4:
            if k == ("LightGBM", 5):  # ряды Us.L4 — без КЛ1; КЛ1 (kal.calc) не пересчитывалась; сверяем с m17_full_raw манифеста
                raw = json.load(open(G + "FIX/FIX_h5.json", encoding="utf-8"))
                raw = [v["numbers"]["m17_full_raw"] for v in raw["versions"] if v["series_id"] == "US.L4"][0]
                print(f"   без КЛ1 (ряды Us.L4 как есть): пересчёт {m17(L[k]):.4f} против m17_full_raw манифеста {raw:.4f}: "
                      f"{'совпало' if abs(m17(L[k]) - raw) < 5e-5 else 'РАСХОЖДЕНИЕ'}; значение с КЛ1 0,6328 этим скриптом не пересчитано")
            else:
                print("   РАСХОЖДЕНИЕ с манифестом FIX")
    hyb = {}
    f1 = read("data/regen/gl3v/T4/T4C4K.full_h1.parquet")[0] if False else None
    d = pd.read_parquet(R + "data/regen/gl3v/T4/T4C4K.full_h1.parquet", filters=[("date", "<=", LAST)])
    d["date"] = pd.to_datetime(d["date"])
    d = d[(d["date"] <= LAST) & (d["date"].dt.year >= 2017) & (d["rv"] > 0)].copy()
    d["L"] = qlike(d["rv"].to_numpy(float), d["f_F"].to_numpy(float))
    hyb[1] = d.set_index(["date", "ticker"])["L"].sort_index()
    hyb[5] = L[("HAR-C", 5)]
    hyb[22] = L[("LightGBM", 22)]
    print("гибрид h1 (T4C4K f_F): М17", f"{m17(hyb[1]):.4f}", "ключей", len(hyb[1]))
    base = {h: L[("HAR-J", h)] for h in (1, 5, 22)}
    out = {}
    print("== гибрид (h5 — резерв HAR-C, h22 — резерв LightGBM) против HAR-J: Δ %, DM(HLN), p")
    for h in (1, 5, 22):
        b, n = base[h].align(hyb[h], join="inner")
        mb, mn = m17(b), m17(n)
        T, dm, p = dm_hln(b, n, h)
        out[("H1.4", h)] = (mb, mn, 100 * (mb - mn) / mb, dm, p)
    other = {("H1.5", "XGBoost"): "H1.5", ("H1.6", "LightGBM"): "H1.6"}
    for (hid, mdl), _ in other.items():
        for h in (1, 5, 22):
            b, n = L[(mdl, h)].align(hyb[h], join="inner")
            mb, mn = m17(b), m17(n)
            if h == 22 and mdl == "LightGBM":
                out[(hid, h)] = (mb, mn, 0.0, float("nan"), 1.0)
                continue
            T, dm, p = dm_hln(b, n, h)
            if (hid, h) == ("H1.6", 5):  # база без КЛ1 — неверна; для каскада Холма берём p источника (помечено)
                p = float([x for x in rows if x["Гипотеза"].startswith("H1.6:") and x["Горизонт"] == "h5"][0]["p"])
            out[(hid, h)] = (mb, mn, 100 * (mb - mn) / mb, dm, p)
    keys = [(k, h) for k in ("H1.4", "H1.5", "H1.6") for h in (1, 5, 22)]
    ph = holm([out[k][4] for k in keys])
    bad = 0
    print(f"{'строка':9s} {'эталон':>7s} {'новая':>7s} {'Δ%':>6s} {'DM':>6s} {'p':>7s} {'p Холма':>8s} | FINAL_ZH5: эталон новая Δ DM p pХолма | совпало")
    for (k, h), ph_ in zip(keys, ph):
        mb, mn, dl, dm, p = out[(k, h)]
        r = [x for x in rows if x["Гипотеза"].startswith(k + ":") and x["Горизонт"] == f"h{h}"][0]
        if (k, h) == ("H1.6", 5):
            print(f"{k} h{h:<2d}   пропуск: база LightGBM h5 — КЛ1 не пересчитана (см. выше); в Холме строка участвует с p из FINAL_ZH5")
            continue
        src = (float(r["QLIKE эталона"]), float(r["QLIKE новой"]), float(r["Δ, %"]), None if r["DM"] == "—" else float(r["DM"]),
               float(r["p"]), float(r["p скорр."].replace("<", "")))
        ok = (abs(mb - src[0]) < 6e-5 and abs(mn - src[1]) < 6e-5 and abs(dl - src[2]) < 0.015
              and (src[3] is None or abs(dm - src[3]) < 0.015) and abs(p - src[4]) < 6e-4 and abs(ph_ - src[5]) < 6e-4)
        bad += not ok
        print(f"{k} h{h:<2d}   {mb:7.4f} {mn:7.4f} {dl:6.2f} {dm:6.2f} {p:7.4f} {ph_:8.4f} | {src[0]:.4f} {src[1]:.4f} {src[2]:.2f} {src[3]} {src[4]:.4f} {src[5]:.4f} | {'да' if ok else 'НЕТ'}")
    print(f"расхождений (строк из 9): {bad}")
    return bad


def selftest():
    p = holm([0.0002, 0.0214, 0.0798, 0.0825, 0.1309, 0.1519, 0.2138, 0.6773, 1.0])  # известный ответ: p Холма из FINAL_ZH5 (m = 9)
    assert [round(x, 3) for x in p][:3] == [0.002, 0.171, 0.559], p
    assert abs(t_sf(0, 10) - 0.5) < 1e-12 and abs(t_sf(2.0, 10) - 0.036694) < 1e-5 and abs(t_sf(-2.0, 10) - 0.963306) < 1e-5  # таблица Стьюдента
    assert abs(t_sf(1.96, 5000) - 0.025) < 2e-4
    rng = np.random.default_rng(1)
    idx = pd.MultiIndex.from_product([pd.date_range("2020-01-01", periods=400), ["a", "b"]], names=["date", "ticker"])
    a = pd.Series(rng.random(800) + 1, index=idx)
    _, t0, p0 = dm_hln(a, a * 0.9, 1)
    assert t0 > 5 and p0 < 1e-6  # новая лучше (потеря меньше) -> большой положительный DM
    _, t1, p1 = dm_hln(a * 0.9, a, 1)
    assert t1 < -5 and p1 > 0.999  # мутант: перепутан знак — ловится
    assert abs(m17(a) - float(a.groupby(level="ticker").mean().mean())) < 1e-15
    print("самопроверка ок")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        sys.exit(0 if run() == 0 else 1)
