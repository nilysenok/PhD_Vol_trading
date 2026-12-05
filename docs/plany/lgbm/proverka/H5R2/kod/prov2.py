"""Режимы --ctrl --robust --pay --mut --risk."""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as C
import plib as Q
import prov as V

pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 40)


def prep(S: dict) -> list:
    return [(F, Q.Step(fr["date"], fr["tp"], fr["y"])) for fr, F in zip(S["fr"], S["Fs"])]


def eff_la(S: dict, pre: list, la: np.ndarray) -> float:
    Gs = [st.apply(F, la, st.pick(F, la)) for F, st in pre]
    return Q.eff(Q.m17(Q.loss_frame(S["fr"][0], Gs)), Q.m17(S["Lb"]))


def la_matrix(S: dict) -> tuple:
    """LA (даты × бумаги) ln-якорь m252 по панели; индексы строк кадра."""
    W = S["A"].pivot(index="date", columns="ticker", values="a").reindex(columns=list(Q.TICKERS))
    fr = S["fr"][0]
    return W.to_numpy(), W.index.get_indexer(fr["date"]), np.array([Q.TICKERS.index(t) for t in fr["ticker"]])


def derangement(rng, n: int) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def quintile_swap(LA: np.ndarray, rng=None) -> np.ndarray:
    """На каждой дате бумаги по рангу ln m252 делятся на 5 групп; внутри группы якорь берётся у соседа (цикл +1; rng — случайная перестановка без неподвижных точек)."""
    out = LA.copy()
    for i in range(LA.shape[0]):
        fin = np.flatnonzero(np.isfinite(LA[i]))
        if len(fin) < 12:
            continue
        order = fin[np.argsort(LA[i, fin])]
        for g in np.array_split(order, 5):
            if len(g) < 2:
                continue
            src = g[(np.arange(len(g)) + 1) % len(g)] if rng is None else g[derangement(rng, len(g))]
            out[i, g] = LA[i, src]
    return out


def mode_ctrl() -> bool:
    S = C.setup()
    pre = prep(S)
    LA, di, ti = la_matrix(S)
    rows_take = lambda M, perm=None: (M[di, ti] if perm is None else M[di, perm[ti]])  # noqa: E731
    e0 = eff_la(S, pre, S["la"])
    print(f"эффект ступени: {e0:.4f} % (порог ½ = {0.5 * e0:.4f})")
    rng = np.random.default_rng(20261205)
    rows = []

    def add(name, vals, note=""):
        v = np.atleast_1d(np.asarray(vals, float))
        rows.append({"контроль": name, "draws": len(v), "эффект, % (среднее)": v.mean(), "макс": v.max(), "мин": v.min(), "доля эффекта ступени (макс)": v.max() / e0,
                     "все < ½ эффекта": bool((v < 0.5 * e0).all()), "примечание": note})

    add("якорь соседа (автор: цикл +1 по списку)", eff_la(S, pre, V.neighbor_la(S["fr"][0], S["A"])), "повтор контроля автора")
    add("сдвиг на 252 сессии (автор)", eff_la(S, pre, Q.la_of(S["fr"][0], V.shifted_A(S["A"]))), "повтор контроля автора; слабое плацебо")
    add("без якоря (автор)", eff_la(S, pre, np.zeros(len(S["la"]))), "повтор контроля автора")
    add("случайные фиксированные перестановки бумаг (одна на все даты)", [eff_la(S, pre, rows_take(LA, derangement(rng, 17))) for _ in range(100)], "якорь чужой бумаги, 100 перестановок")
    add("якорь чужой бумаги из того же квинтиля уровня (цикл +1)", eff_la(S, pre, quintile_swap(LA)[di, ti]), "квинтили по рангу ln m252 на дате")
    add("то же, случайный сосед в квинтиле", [eff_la(S, pre, quintile_swap(LA, rng)[di, ti]) for _ in range(30)], "30 розыгрышей")
    Ad = np.nanmean(LA, axis=1, keepdims=True)
    add("обращённый знак отклонения якоря (2A − la)", eff_la(S, pre, (2 * Ad - LA)[di, ti]), "все бумаги")
    sg = lambda s: (Ad + s[None, :] * (LA - Ad))[di, ti]  # noqa: E731
    add("случайный знак отклонения якоря по бумаге (одинаков на все даты)", [eff_la(S, pre, sg(rng.choice([-1.0, 1.0], 17))) for _ in range(40)], "40 розыгрышей; половина бумаг с верным знаком")
    # якорь «из старого»: тот же m252, но на 504 сессии раньше (ещё слабее связь)
    add("сдвиг на 504 сессии", eff_la(S, pre, Q.la_of(S["fr"][0], V.shifted_A(S["A"], 504))), "дольше сдвиг")
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    df.to_csv(C.OUTD / "KONTROLI_ZHYOSTKIE.csv", index=False, float_format="%.6g")
    return True


# ---- прочность теста 2019 -------------------------------------------------------------------------------------------------------------------
def mode_robust() -> bool:
    S = C.setup()
    raw = C.t19_raw(S["P"])
    fz = C.frozen_all(raw, S["A"])
    Lb, Lc = C.test_losses(fz, "F"), C.test_losses(fz, "G")
    tail, mt = C.tail_masks(Lb)
    print(f"строк теста {len(Lb)}, хвост {int(tail.sum())}, хвост MTLR {int((tail & mt).sum())}; М17 база {Q.m17(Lb):.6f}, ступень {Q.m17(Lc):.6f}")
    parts = {"голова (4199 строк)": ~tail, "хвост MTLR (5 строк)": tail & mt, "хвост прочих (80 строк)": tail & ~mt}
    rows = [{"часть": k, "вклад базы в М17": C.contrib(Lb, m), "вклад ступени в М17": C.contrib(Lc, m), "снято": C.contrib(Lb, m) - C.contrib(Lc, m),
             "доля снятого, %": 100 * (C.contrib(Lb, m) - C.contrib(Lc, m)) / (Q.m17(Lb) - Q.m17(Lc))} for k, m in parts.items()]
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    m16 = lambda L, m=None: float(L[(L["ticker"] != "MTLR")].groupby("ticker")["L"].mean().mean())  # noqa: E731
    print(f"тест без MTLR (16 бумаг): база {m16(Lb):.6f}, ступень {m16(Lc):.6f}, эффект {Q.eff(m16(Lc), m16(Lb)):+.3f} %")
    h_b, h_c = Lb[~tail], Lc[~tail]
    print(f"тест без хвоста (167+... строк головы): база {Q.m17(h_b):.6f}, ступень {Q.m17(h_c):.6f}, эффект {Q.eff(Q.m17(h_c), Q.m17(h_b)):+.3f} %")
    s_noMT = Q.m17(Lc) + C.contrib(Lb, tail & mt) * 0 + (C.contrib(Lb, tail & mt) - C.contrib(Lc, tail & mt))  # ступень без выигрыша на хвосте MTLR
    print(f"ступень, из которой убран выигрыш на 5 строках MTLR (хвост MTLR как у базы): {s_noMT:.6f}; планки: 0,3906 / 0,3794")
    # по датам: М17 = среднее по датам среднего по бумагам (строк на бумагу поровну)
    n_t = Lb.groupby("ticker").size()
    assert n_t.nunique() == 1
    db = Lb.groupby("date")["L"].mean().sort_index().to_numpy()
    ds = Lc.groupby("date")["L"].mean().sort_index().to_numpy()
    assert abs(db.mean() - Q.m17(Lb)) < 1e-12 and abs(ds.mean() - Q.m17(Lc)) < 1e-12
    T = len(ds)
    rng = np.random.default_rng(20261205)
    res = {}
    for name, blk in (("iid по датам", 1), ("блоки 5 дат (циркулярные)", 5)):
        sims, dif = np.empty(2000), np.empty(2000)
        for i in range(2000):
            nb = -(-T // blk)
            st = rng.integers(0, T, nb)
            ix = ((st[:, None] + np.arange(blk)[None, :]) % T).ravel()[:T]
            sims[i], dif[i] = ds[ix].mean(), (db[ix] - ds[ix]).mean()
        res[name] = {"M17 ступени: среднее": sims.mean(), "2,5 %": np.percentile(sims, 2.5), "97,5 %": np.percentile(sims, 97.5), "P(≤ 0,3906)": float((sims <= 0.3906).mean()),
                     "P(≤ 0,3794)": float((sims <= 0.3794).mean()), "P(ступень лучше базы)": float((dif > 0).mean())}
    r = pd.DataFrame(res).T
    print(r.to_string(float_format=lambda v: f"{v:.4f}"))
    # без последних 5 дат: головой
    top = pd.Series(ds - db).sort_values().head(6)
    gain = pd.DataFrame({"date": np.sort(Lb["date"].unique()), "gain": db - ds})
    gt = gain.sort_values("gain", ascending=False).head(8)
    print("наибольший выигрыш по датам (М17 базы − ступени, дневной вклад / 252):\n", gt.assign(вклад=gt["gain"] / T).to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(f"сумма вклада 4 дат 24–30.12 (последние d с t⁺ в 2020): {gain[gain['date'] >= pd.Timestamp('2019-12-24')]['gain'].sum() / T:.6f} из {(db - ds).mean():.6f}")
    # по бумагам тест
    tb, tc = Lb.groupby("ticker")["L"].mean(), Lc.groupby("ticker")["L"].mean()
    print("тест 2019 по бумагам (эффект, %):", {t: round(Q.eff(tc[t], tb[t]), 2) for t in tb.index})
    r.to_csv(C.OUTD / "BUTSTREP_T19.csv", float_format="%.6g")
    pd.DataFrame(rows).to_csv(C.OUTD / "T19_RAZLOZHENIE.csv", index=False, float_format="%.8g")
    return True


# ---- кто платит ------------------------------------------------------------------------------------------------------------------------------
def mode_pay() -> bool:
    S = C.setup()
    Lb, Lc, fr = S["Lb"], S["Lc"], S["fr"][0]
    yr = lambda L: L["date"].dt.year  # noqa: E731
    tb = Lb.assign(y=yr(Lb)).groupby(["ticker", "y"])["L"].mean().unstack()
    tc = Lc.assign(y=yr(Lc)).groupby(["ticker", "y"])["L"].mean().unstack()
    E = 100 * (1 - tc / tb)
    E["все 5 лет"] = [Q.eff(Lc[Lc.ticker == t]["L"].mean(), Lb[Lb.ticker == t]["L"].mean()) for t in E.index]
    print("эффект по бумагам и годам, %:\n", E.round(2).to_string())
    E.to_csv(C.OUTD / "BUMAGI_GODY.csv", float_format="%.4f")
    m21 = (Lb["date"].dt.year == 2021).to_numpy()
    ym = Lb.assign(m=Lb["date"].dt.to_period("M"))
    mb = ym[m21].groupby("m")["L"].mean()
    mc = Lc.assign(m=Lc["date"].dt.to_period("M"))[m21].groupby("m")["L"].mean()
    print("2021 по месяцам: эффект, % и потеря базы:\n", pd.DataFrame({"эффект": 100 * (1 - mc / mb), "база": mb}).round(3).T.to_string())
    d_b, d_c = Lb[m21].groupby("date")["L"].mean(), Lc[m21].groupby("date")["L"].mean()
    inc = (d_c - d_b).sort_values(ascending=False)
    print(f"2021: сумма прироста потерь по дням, ухудшение (>0) {inc[inc > 0].sum():.3f}, улучшение {inc[inc < 0].sum():.3f}, чистое {inc.sum():.3f}; дней хуже {int((inc > 0).sum())} из {len(inc)}; топ-10 дней дают {inc.head(10).sum():.3f}")
    print("топ-5 дней 2021 (ухудшение):\n", inc.head(5).round(4).to_string())
    # 2021: кто даёт ухудшение: бумаги вклад в М17 года
    n = Lb[m21].groupby("ticker").size()
    ct = ((Lc[m21].groupby("ticker")["L"].sum() - Lb[m21].groupby("ticker")["L"].sum()) / n).sort_values()
    print("2021: вклад бумаг в изменение М17 года (потеря ступени − база, /17):", (ct / 17).round(5).to_dict())
    # настройка w: фиксированный w по годам (оракул по году) и PIT w
    F = S["Fs"][0]
    st = Q.Step(fr["date"], fr["tp"], fr["y"])
    base_year = Q.year_m17(Lb)
    ok = (fr["y"] > 0).to_numpy()
    rows = []
    for v in Q.GW:
        G = [Q.xs(Fp, S["la"], v, st.codes, st.k) for Fp in S["Fs"]]
        Lv = Q.loss_frame(fr, G)
        yv = Q.year_m17(Lv)
        rows.append({"w": v} | {int(y): Q.eff(yv[y], base_year[y]) for y in yv.index} | {"все": Q.eff(Q.m17(Lv), Q.m17(Lb))})
    cur = pd.DataFrame(rows)
    print("эффект при фиксированном w (на всех строках; w = 0 даёт базу), % по годам:\n", cur.round(2).to_string(index=False))
    print("PIT w по годам (среднее):", {int(y): round(float(np.mean([w[(fr['date'].dt.year == y).to_numpy()].mean() for w in S['Ws']])), 3) for y in range(2017, 2022)})
    cur.to_csv(C.OUTD / "W_FIKS_PO_GODAM.csv", index=False, float_format="%.4f")
    # диагностика связи: относительный уровень цели с относительным ln F и с якорем (по годам)
    lf = np.mean([np.log(x) for x in S["Fs"]], axis=0)
    ly = np.log(fr["y"].to_numpy(float).clip(min=1e-12))
    la = S["la"]
    D = pd.DataFrame({"y": fr["date"].dt.year.to_numpy(), "d": fr["date"].to_numpy(), "rf": lf, "ra": la, "ry": ly}).dropna()
    for c in ("rf", "ra", "ry"):
        D[c] = D[c] - D.groupby("d")[c].transform("mean")
    out = []
    for y, g in D.groupby("y"):
        X = np.column_stack([g["rf"], g["ra"]])
        b = np.linalg.lstsq(X, g["ry"].to_numpy(), rcond=None)[0]
        out.append({"год": y, "корр(ry, rf)": np.corrcoef(g["ry"], g["rf"])[0, 1], "корр(ry, ra)": np.corrcoef(g["ry"], g["ra"])[0, 1], "корр(rf, ra)": np.corrcoef(g["rf"], g["ra"])[0, 1],
                    "b_F": b[0], "b_a": b[1], "ср. ln RV": float(np.mean(ly[(fr['date'].dt.year == y).to_numpy()])), "std rf": g["rf"].std(), "std ra": g["ra"].std(), "std ry": g["ry"].std()})
    print("межбумажная часть (отклонение от среднего по дате), по годам:\n", pd.DataFrame(out).round(3).to_string(index=False))
    pd.DataFrame(out).to_csv(C.OUTD / "MEZHBUMAZHNAYA_CHAST.csv", index=False, float_format="%.5g")
    return True


# ---- мутанты ----------------------------------------------------------------------------------------------------------------------------------
def mode_mut() -> bool:
    S = C.setup()
    fr = S["fr"]
    e_h = Q.eff(Q.m17(S["Lc"]), Q.m17(S["Lb"]))
    rows = [{"вариант": "честная ступень (PIT)", "М17 dev": Q.m17(S["Lc"]), "эффект, %": e_h, "против честной, п. п.": 0.0}]
    A5 = Q.anchor_col(S["P"], lead=5)
    la5 = Q.la_of(fr[0], A5)
    Fs, Gs, _ = Q.run_dev(fr, la5)
    L = Q.loss_frame(fr[0], Gs)
    rows.append({"вариант": "мутант: якорь знает RV до t⁺ (окно +5 сессий)", "М17 dev": Q.m17(L), "эффект, %": Q.eff(Q.m17(L), Q.m17(S["Lb"])), "против честной, п. п.": Q.eff(Q.m17(L), Q.m17(S["Lb"])) - e_h})
    A1 = Q.anchor_col(S["P"], lead=1)
    Fs, Gs, _ = Q.run_dev(fr, Q.la_of(fr[0], A1))
    L = Q.loss_frame(fr[0], Gs)
    rows.append({"вариант": "мутант: якорь знает RV d+1 (окно +1)", "М17 dev": Q.m17(L), "эффект, %": Q.eff(Q.m17(L), Q.m17(S["Lb"])), "против честной, п. п.": Q.eff(Q.m17(L), Q.m17(S["Lb"])) - e_h})
    Fs, Gs, _ = Q.run_dev(fr, S["la"], closure="d")
    L = Q.loss_frame(fr[0], Gs)
    rows.append({"вариант": "мутант: пара закрыта по дате d (w видит цели до t⁺)", "М17 dev": Q.m17(L), "эффект, %": Q.eff(Q.m17(L), Q.m17(S["Lb"])), "против честной, п. п.": Q.eff(Q.m17(L), Q.m17(S["Lb"])) - e_h})
    best = None
    for v in Q.GW:
        Fs, Gs, _ = Q.run_dev(fr, S["la"], fixed=v)
        L = Q.loss_frame(fr[0], Gs)
        e = Q.eff(Q.m17(L), Q.m17(S["Lb"]))
        rows.append({"вариант": f"мутант: w = {v} одно на весь dev (подбор по всему dev)", "М17 dev": Q.m17(L), "эффект, %": e, "против честной, п. п.": e - e_h})
        best = (v, e) if best is None or e > best[1] else best
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(f"лучший фиксированный w по всему dev: {best[0]} — {best[1]:.4f} %; честный PIT {e_h:.4f} % (разница {best[1] - e_h:+.4f} п. п.)")
    df.to_csv(C.OUTD / "MUTANTY.csv", index=False, float_format="%.6g")
    return True


# ---- риск для full ----------------------------------------------------------------------------------------------------------------------------
def mode_risk() -> bool:
    S = C.setup()
    Lb, Lc = S["Lb"], S["Lc"]
    q = Lb["date"].dt.to_period("Q")
    rows = []
    for k in sorted(q.unique()):
        m = (q == k).to_numpy()
        tb = Lb[m].groupby("ticker")["L"].mean()
        tc = Lc[m].groupby("ticker")["L"].mean()
        rows.append({"кв": str(k), "база М17": tb.mean(), "ступень М17": tc.mean(), "эффект, %": Q.eff(tc.mean(), tb.mean())})
    Qd = pd.DataFrame(rows)
    print(Qd.round(4).to_string(index=False))
    e = Qd["эффект, %"].to_numpy()
    print(f"кварталов {len(e)}: эффект > 0 в {int((e > 0).sum())}, < 0 в {int((e < 0).sum())}; среднее {e.mean():.3f} %, ст. откл. {e.std(ddof=1):.3f}; "
          f"корр(эффект, потеря базы) = {np.corrcoef(e, Qd['база М17'])[0, 1]:.3f}; последние 8 кв.: средний {e[-8:].mean():.3f} %, первые 12: {e[:12].mean():.3f} %")
    hi = Qd.sort_values("база М17").tail(5)
    print("5 самых тяжёлых кварталов по потере базы:", hi[["кв", "база М17", "эффект, %"]].round(3).to_dict("records"))
    # годовые эффекты и безубыточность для full
    yb, yc = Q.year_m17(Lb), Q.year_m17(Lc)
    ey = np.array([Q.eff(yc[y], yb[y]) for y in yb.index])
    mb = Q.m17(Lb)
    full_base, dev_years, post_years = 0.6257, 5, 4  # М17 full базы из задания (V13.md, п. сверки) ; 2017–2021 и 2022–2025 — допущение равных чисел сессий
    L_post = ((dev_years + post_years) * full_base - dev_years * mb) / post_years
    gain_dev = (mb - Q.m17(Lc)) * dev_years
    e_be = -100 * gain_dev / (post_years * L_post)
    print(f"годовые эффекты dev: {np.round(ey, 2).tolist()}, среднее {ey.mean():.3f}, ст. откл. {ey.std(ddof=1):.3f}")
    print(f"оценка (допущение: 9 лет с равным числом строк; М17 full базы 0,6257 из задания): средняя потеря базы 2022–2025 ≈ {L_post:.3f} (dev {mb:.4f}); безубыточный эффект на 2022–2025 ≈ {e_be:.3f} %")
    from math import erf, sqrt
    s_pred = ey.std(ddof=1) * sqrt(1 / post_years + 1 / dev_years)
    z = (e_be - ey.mean()) / s_pred
    print(f"наивно: годовые эффекты — одинаковые независимые; среднее 2022–2025 ~ N({ey.mean():.2f}; {s_pred:.2f}); P(средний < {e_be:.2f}) ≈ {0.5 * (1 + erf(z / sqrt(2))):.3f} (нормальное), t(4) см. ниже")
    from scipy import stats as sps
    print(f"то же по t(4): {sps.t.cdf(z, 4):.3f}; сценарий «2021 повторится»: эффект {ey[-1]:.2f} % против безубыточного {e_be:.2f} % → full {'хуже' if ey[-1] < e_be else 'лучше'} базы")
    # бутстрап эффекта по датам dev (блоки 22) и 2021
    db = Lb.groupby("date")["L"].mean().sort_index()
    dc = Lc.groupby("date")["L"].mean().sort_index()
    rng = np.random.default_rng(7)
    for name, sel in (("dev 2017–2021", np.ones(len(db), bool)), ("2021", (db.index.year == 2021)), ("2020–2021", (db.index.year >= 2020))):
        b, c = db.to_numpy()[sel], dc.to_numpy()[sel]
        T, blk = len(b), 22
        es = np.empty(2000)
        for i in range(2000):
            st = rng.integers(0, T, -(-T // blk))
            ix = ((st[:, None] + np.arange(blk)[None, :]) % T).ravel()[:T]
            es[i] = 100 * (1 - c[ix].mean() / b[ix].mean())
        print(f"бутстрап эффекта (блоки 22 дат, 2000): {name}: {Q.eff(c.mean(), b.mean()):.2f} %, 95 % [{np.percentile(es, 2.5):.2f}; {np.percentile(es, 97.5):.2f}], P(эффект ≤ 0) = {(es <= 0).mean():.3f}")
    Qd.to_csv(C.OUTD / "KVARTALY.csv", index=False, float_format="%.5g")
    C.save_json("risk.json", {"L_post": L_post, "e_be": e_be, "ey": ey.tolist()})
    return True


def dm_lag(Lb, Lc, lag: int) -> float:
    return Q.dm_p1(Lb, Lc, lag)


def mode_extra() -> bool:
    """Правило в пользу ступени? Иные определения года, лаги DM, исключение бумаг и дат; чувствительность теста 2019 к w."""
    S = C.setup()
    Lb, Lc = S["Lb"], S["Lc"]
    by_tp = lambda L: L.assign(yr=pd.to_datetime(L["tp"]).dt.year)  # noqa: E731
    yb, yc = Q.year_m17(Lb), Q.year_m17(Lc)
    print("год по d (М17 года):", {int(y): round(Q.eff(yc[y], yb[y]), 3) for y in yb.index})
    ob, oc = by_tp(Lb), by_tp(Lc)
    ybt = ob.groupby(["yr", "ticker"])["L"].mean().groupby(level=0).mean()
    yct = oc.groupby(["yr", "ticker"])["L"].mean().groupby(level=0).mean()
    print("год по t⁺ (М17 года):", {int(y): round(Q.eff(yct[y], ybt[y]), 3) for y in ybt.index})
    pb = Lb.assign(yr=Lb["date"].dt.year).groupby("yr")["L"].mean()
    pc = Lc.assign(yr=Lc["date"].dt.year).groupby("yr")["L"].mean()
    print("год по d, пул строк (как у h22):", {int(y): round(Q.eff(pc[y], pb[y]), 3) for y in pb.index})
    print("p DM односторонний по лагам 4 / 10 / 22 / 44:", [round(dm_lag(Lb, Lc, k), 5) for k in (4, 10, 22, 44)])
    tb, tc = Lb.groupby("ticker")["L"].mean(), Lc.groupby("ticker")["L"].mean()
    loo = {t: Q.eff(tc.drop(t).mean(), tb.drop(t).mean()) for t in tb.index}
    s = pd.Series(loo).sort_values()
    print(f"эффект без одной бумаги (16 бумаг): мин {s.iloc[0]:.3f} ({s.index[0]}), макс {s.iloc[-1]:.3f} ({s.index[-1]})")
    top = (tb - tc).sort_values(ascending=False).index[:3].tolist()
    print(f"без трёх главных выигравших бумаг {top}: {Q.eff(tc.drop(top).mean(), tb.drop(top).mean()):.3f} %; без пяти: {Q.eff(tc.drop((tb - tc).sort_values(ascending=False).index[:5]).mean(), tb.drop((tb - tc).sort_values(ascending=False).index[:5]).mean()):.3f} %")
    nb = Lb.groupby("date")["L"].mean(); nc = Lc.groupby("date")["L"].mean()
    g = (nb - nc).sort_values(ascending=False)
    print(f"выигрыш dev по дням: топ-10 дат дают {g.head(10).sum() / g.sum() * 100:.1f} % суммарного выигрыша; топ-1 % дат (13): {g.head(13).sum() / g.sum() * 100:.1f} %; дней с плюсом {int((g > 0).sum())} из {len(g)}")
    ex = Q.eff(nc.drop(g.head(13).index).mean(), nb.drop(g.head(13).index).mean())
    print(f"эффект без 13 лучших дат (1 %): {ex:.3f} % (по среднему дат; полный {Q.eff(nc.mean(), nb.mean()):.3f} %)")
    raw = C.t19_raw(S["P"])
    rows = []
    for v in (0.0, 0.25, 0.375, 0.5, 0.625, 0.75):
        fz = C.frozen_all(raw, S["A"], fixed_w=v)
        L = C.test_losses(fz, "G")
        tail, mt = C.tail_masks(L)
        rows.append({"w заморож.": v, "тест 2019 М17": Q.m17(L), "без хвоста MTLR (выигрыш убран из хвоста)": float("nan")})
    print(pd.DataFrame(rows)[["w заморож.", "тест 2019 М17"]].round(6).to_string(index=False))
    return True


MODES = {"--ctrl": mode_ctrl, "--robust": mode_robust, "--pay": mode_pay, "--mut": mode_mut, "--risk": mode_risk, "--extra": mode_extra}


def run(a: str) -> int:
    if a not in MODES:
        print("использование: --reads --base --step --t19 --pit --rule --ctrl --robust --pay --mut --risk")
        return 2
    ok = MODES[a]()
    print("РЕЗУЛЬТАТ", a, "ok" if ok else "НЕ СОВПАЛО")
    return 0 if ok else 1
