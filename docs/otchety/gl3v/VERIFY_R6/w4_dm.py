"""Р5-VER6: таблица 3.7 — DM (HLN, Ньюи–Уэст, Бартлетт) на D_t по (45), стационарный блочный бутстрап, Холм m = 9 по семейству; свой код.
Гибрид: h1 — T4C4K f_F; h5 — резерв HAR-C (рекомендованная); h22 — резерв LightGBM (рекомендованная). База — роль exact манифеста FIX
(основное семейство) или ряд M7 (расширенное). Запуск: python3 -W ignore w4_dm.py"""
import math
import re

import numpy as np
import pandas as pd
from scipy import stats

import w1_core as C

B = 9999
SEED = 20261129
MAP = {"GJR-GARCH (M7-GJRZ)": "GJR-GARCH", "GRU (M7)": "GRU", "LSTM (M7)": "LSTM"}


def base_series(model, h):
    if model in C.M7N:
        return C.load_m7(model, h)
    return C.load_ver(C.exact(h, model))


def dt_series(fa, fb):
    """D_t = sum_i (q_b - q_a)_{i,t} / (17 n_i) на общих ключах пары; > 0 — a (гибрид) лучше."""
    k = C.common_keys([fa, fb])
    a = C.restrict(fa, k).sort_values(["date", "ticker"]).reset_index(drop=True)
    b = C.restrict(fb, k).sort_values(["date", "ticker"]).reset_index(drop=True)
    assert (a.date.to_numpy() == b.date.to_numpy()).all() and (a.ticker.to_numpy() == b.ticker.to_numpy()).all()
    d = pd.DataFrame({"date": a.date, "ticker": a.ticker, "d": b.q.to_numpy() - a.q.to_numpy()})
    ni = d.groupby("ticker").size()
    nt = len(ni)
    d["w"] = d.d / (nt * d.ticker.map(ni))
    return d.groupby("date").w.sum().sort_index(), len(a), C.m17(C.restrict(fa, k)), C.m17(C.restrict(fb, k))


def dm_hln(D, h):
    x = D.to_numpy()
    T = len(x)
    L = h - 1 + math.ceil(4 * (T / 100) ** (2 / 9))
    e = x - x.mean()
    v = (e @ e) / T
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / T
    dm = x.mean() / math.sqrt(v / T)
    hln = dm * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return hln, 1 - stats.t.cdf(hln, T - 1), T


def boot_p(D, h, rng):
    x = D.to_numpy()
    T = len(x)
    bl = max(22, 2 * h)
    idx = np.empty((B, T), dtype=np.int32)
    idx[:, 0] = rng.integers(0, T, B)
    new = rng.random((B, T)) < 1.0 / bl
    starts = rng.integers(0, T, (B, T))
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    mb = x[idx].mean(axis=1)
    xm = x.mean()
    return (1 + int(np.sum(mb - xm >= xm))) / (B + 1)


def holm(p, m=9):
    o = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, p[i] * (m - r)))
        adj[i] = run
    return adj


def status(p1, ph):
    return "подтверждена по принятому критерию" if ph < 0.05 else ("подтверждена частично" if p1 < 0.05 else "не подтверждена")


def fl(x):
    return np.nan if str(x) == "не определён" else float(x.replace(",", "."))


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    rows = []
    for fam, models in (("main", ["HAR-J", "XGBoost", "LightGBM"]), ("ext", ["GJR-GARCH", "LSTM", "GRU"])):
        for h in (1, 5, 22):
            fh = C.loss_frame(*C.load_hyb(h))
            for m in models:
                fb = C.loss_frame(*base_series(m, h))
                D, n, ma, mb = dt_series(fh, fb)
                if np.allclose(D.to_numpy(), 0):
                    rows.append((fam, h, m, n, np.nan, 1.0, 1.0, len(D), ma, mb))
                    continue
                hln, p1, T = dm_hln(D, h)
                rows.append((fam, h, m, n, hln, p1, boot_p(D, h, rng), T, ma, mb))
    t = pd.DataFrame(rows, columns=["fam", "h", "base", "n", "dm", "p1", "p_boot", "T", "m17_hyb", "m17_base"])
    for fam in ("main", "ext"):
        i = t.fam == fam
        t.loc[i, "p_holm"] = holm(t.loc[i, "p1"].to_numpy())
    pd.set_option("display.width", 220)
    print(t.to_string())
    tab = pd.read_csv(C.TAB / "TAB_ITOG_3.7.csv")
    bad, tot = [], 0
    for _, r in tab.iterrows():
        if "DM (HLN" not in r["столбец"]:
            continue
        h = int(r["строка"].split("=")[1].split(":")[0])
        m = MAP.get(r["строка"].split(": ", 1)[1], r["строка"].split(": ", 1)[1])
        a = [fl(x) for x in str(r["итоговый"]).split(" / ")]
        me = t[(t.h == h) & (t.base == m)].iloc[0]
        note = r["объяснение"]
        mm = re.search(r"М17 гибрида ([\d,]+), базы ([\d,]+), Δ (-?[\d,]+) %", note)
        ta, tb, td = (fl(x) for x in mm.groups())
        dpct = 100 * (me.m17_base - me.m17_hyb) / me.m17_base
        okdm = (np.isnan(a[0]) and np.isnan(me.dm)) or abs(a[0] - me.dm) < 6e-4 * max(1, abs(a[0]))
        okp1 = abs(a[1] - me.p1) <= max(2e-3 * me.p1, 2e-5)
        okh = abs(a[2] - me.p_holm) <= max(2e-3 * me.p_holm, 2e-5)
        sd = math.sqrt(max(me.p_boot * (1 - me.p_boot), 1e-4) / B) * math.sqrt(2) * 3 + 2e-4
        okb = abs(a[3] - me.p_boot) <= sd
        # М17 в пояснении округлены до 4 значащих цифр (0,5 / 0,491 — без нулей)
        okm = abs(ta - me.m17_hyb) < 6e-4 * max(1, ta) and abs(tb - me.m17_base) < 6e-4 * max(1, tb) and abs(td - dpct) < 6e-3 * max(1, abs(td))
        okn = int(r["n"]) == me.n and f"T = {me['T']} дат" in note
        sid = None
        if m in ("HAR-J", "XGBoost", "LightGBM"):
            v = C.exact(h, m)
            sid = f"{m}: {v['series_id']} ({v['kl']})"
        okb_id = sid is None or sid in note
        # статус по p (h1 — колонка «статус»; h5/h22 — «статус до решения о резерве»)
        stt = status(me.p1, me.p_holm)
        if np.isnan(me.dm):
            stt = "не подтверждена"
        txt = r["статус"] if h == 1 else note.split("статус до решения о резерве: ")[1].split(";")[0]
        oks = txt == stt
        ok = okdm and okp1 and okh and okb and okm and okn and okb_id and oks
        tot += 1
        if not ok:
            bad.append((h, m))
        print(("OK  " if ok else "РАСХ"), f"h{h} {m}: таблица {a}; моё DM {me.dm:.4f} p1 {me.p1:.5g} Холм {me.p_holm:.4g} бут {me.p_boot:.4f} | "
              f"dm {okdm} p1 {okp1} holm {okh} boot {okb} M17/Δ {okm} (Δ моя {dpct:.3f}) n/T {okn} id {okb_id} статус {oks} ({txt!r} / {stt!r})")
    print("строк DM:", tot, "расхождений:", len(bad), bad)
    # старые t (простое t по пулу строк): 13,55 / h5 / 7,03
    P = C.R / "moex_volatility/data/predictions/walk_forward/"
    for h in (1, 5, 22):
        a = pd.read_parquet(P / f"har_h{h}_annual.parquet")
        b = pd.read_parquet(P / f"hybrid_adaptive_h{h}_annual.parquet")
        for d in (a, b):
            d["date"] = pd.to_datetime(d["date"])
        m = a.merge(b, on=["date", "ticker"], suffixes=("_a", "_b"))
        m = m[(m.date >= "2017-01-01") & (m.date <= "2025-12-31") & (m.rv_actual_a > 0)]
        y = m.rv_actual_a.to_numpy()
        d = ((y / m.rv_pred_a - np.log(y / m.rv_pred_a)) - (y / m.rv_pred_b - np.log(y / m.rv_pred_b))).to_numpy()
        row = tab[(tab.строка == f"h={h}") & tab.столбец.str.startswith("t (оригинал")].iloc[0]
        print(f"старое t h{h}: моё {d.mean() / (d.std(ddof=1) / np.sqrt(len(d))):.4f} n {len(d)}; таблица оригинал {row['оригинал']}, воспроизведённый {row['воспроизведённый']}, n {row['n']}")
    t.to_csv(C.Path(__file__).parent / "w4_dm.csv", index=False)
