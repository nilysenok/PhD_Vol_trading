"""П. 4 и 5 задания В4-H22R2: схема обучения (оценка без бустинга) и остаток ошибки ряда «срез → пол». Только dev.

Таблицы: R5_skhema (свежая модель Y1 со слоями и потолком; T22 как якорь; линейный аналог: свежесть окна и веса строк по близости режима),
R5b_Y1_kvartaly, R6_s3_razlozhenie (уровень / наклон / остаток по бумагам и годам, как в M7/GRU_H22/PRICHINY.md § 2), R7_tretiy_sloy (третий слой поверх S3).
Линейный аналог — пул 17 бумаг, МНК по ln RV(t+22) на ln RV дня, 5, 22 дней и 252 дней; это не бустинг: показывает знак и порядок эффекта схемы, не его величину в деревьях.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import r2_lib as L

M = L.M
GB = (np.inf, 4.0, 3.0, 2.5, 2.0, 1.75, 1.5, 1.25)  # сетка потолка β (первое — «без изменения»)
GC = (1.0, 0.9, 0.95, 1.05, 1.1, 1.2, 1.3)  # сетка общего множителя (первое — «без изменения»)


# ---------- линейный аналог схемы обучения ----------
def lin_data(P: pd.DataFrame, D: pd.DataFrame, X: pd.DataFrame):
    Q = P[["date", "ticker", "rv", "tp", "y", "a22", "m252"]].copy()
    Q["a5"] = Q.groupby("ticker", sort=False)["rv"].transform(lambda s: s.rolling(5).mean())
    for c in ("rv", "a5", "a22", "m252"):
        Q["l_" + c] = np.log(Q[c].where(Q[c] > 0))
    Q["u"] = Q["date"].map(X["L252"])
    cols = ["l_rv", "l_a5", "l_a22", "l_m252"]
    tr = Q[Q["y"].notna() & (Q["y"] > 0) & Q[cols].notna().all(axis=1) & Q["u"].notna()].reset_index(drop=True)
    te = D[["date", "ticker"]].merge(Q[["date", "ticker", "u"] + cols], on=["date", "ticker"], how="left", validate="one_to_one")
    assert te[cols].notna().all().all()
    A = lambda t: np.column_stack([np.ones(len(t))] + [t[c].to_numpy() for c in cols])  # noqa: E731
    return tr, A(tr), np.log(tr["y"].to_numpy()), te, A(te)


def lin_series(tr, At, yt, te, Ae, period: str, lag_years: int, bw: float | None) -> np.ndarray:
    """Прогноз линейной модели. period: 'Y' / 'Q' / 'M' — частота переоценки; обучение — пары с t⁺ ≤ начало периода − 1 день − lag_years лет
    (lag_years = 1 при 'Y' — окно F3: t⁺ ≤ 31.12.(Y−2)); bw — ширина ядра по рыночному уровню L252 (вес пары exp(−(u_пары − u_сейчас)²/2bw²), u_сейчас — на последнюю дату до периода)."""
    out = np.full(len(te), np.nan)
    per = te["date"].dt.to_period(period)
    tp, dtr = tr["tp"].to_numpy("datetime64[ns]"), tr["date"].to_numpy("datetime64[ns]")
    for p in per.unique():
        start = p.start_time
        edge = np.datetime64(start - pd.Timedelta(days=1) - pd.DateOffset(years=lag_years))
        m = tp <= edge
        w = np.ones(m.sum())
        if bw is not None:
            known = tr["u"].to_numpy()[dtr < np.datetime64(start)]
            w = np.exp(-((tr["u"].to_numpy()[m] - known[-1]) ** 2) / (2 * bw * bw))
        sw = np.sqrt(w)
        b = np.linalg.lstsq(At[m] * sw[:, None], yt[m] * sw, rcond=None)[0]
        ix = (per == p).to_numpy()
        out[ix] = Ae[ix] @ b
    return np.exp(out)


def t_scheme(D: pd.DataFrame, C, P: pd.DataFrame, X: pd.DataFrame) -> tuple:  # xtask: длинная — линейный перечень строк таблицы
    R = []
    add = lambda *a, **k: R.append(L.row2(C, *a, **k))  # noqa: E731
    f, y1, g5, m2 = D["f"].to_numpy(), D["y1"].to_numpy(), np.nan_to_num(D["g504"].to_numpy(), nan=0.0), D["m252"].to_numpy()
    # (а) свежая модель Y1 (год Y−1 в обучении) + слои + потолок по долгому уровню
    ly1 = L.layers(C, D, y1)
    add("Y1 (год Y−1 в обучении)", y1, "сохранённый ряд")
    add("Y1 → срез → пол", ly1, "PIT")
    for anc, nm in ((m2, "m252"), (g5, "g504")):
        fc, i = L.pit_pick(C, [np.where(np.isfinite(b * anc) & (anc > 0), np.minimum(ly1, b * anc), ly1) for b in GB])
        add(f"Y1 → срез → пол → потолок β·{nm}, β PIT", fc, "PIT", note=f"β по годам {L.by_year(np.where(np.isinf(np.array(GB)[i]), 9, np.array(GB)[i]), D)} (9 — без потолка)")
        add(f"Y1 → срез → пол → потолок 2·{nm} фикс.", np.minimum(ly1, np.where(anc > 0, 2 * anc, np.inf)), "фикс.")
    add("(F3 × Y1)^½ → срез → пол", L.layers(C, D, np.sqrt(f * y1)), "PIT")
    Dq = D.assign(_ly1=ly1)
    add("гибрид: рыночная часть S3 + относительная часть (Y1 → срез → пол)", L.shift_mk(Dq, "_ly1", L.mk_part(D, "s3")), "PIT", note="свежесть только в межбумажной части")
    add("гибрид: рыночная часть (Y1 → срез → пол) + относительная часть S3", L.shift_mk(D, "s3", L.mk_part(Dq, "_ly1")), "PIT", note="свежесть только в рыночной части")
    # (в) T22 (цель — среднее окна) как вспомогательный прогноз без обучения: якорь относительной части и наклон
    t22 = L.read_series(L.T3 + "T3c6.T22av.h22.s0.parquet", D)
    add("T22 (цель — среднее RV окна t+1…t+22) → срез → пол", L.layers(C, D, t22), "PIT")
    w = C.pit(lambda ww: M.xs(D, t22, ww), L.GW9)
    x = M.xs(D, t22, w)
    k = C.pit(lambda kk: np.maximum(x, kk * g5), M.GK)
    add("F3: срез к относительной части T22 (w PIT) → пол", np.maximum(x, k * g5), "PIT", note=f"w по годам {L.by_year(w, D)}")
    D2 = D.assign(_x=M.xs(D, t22, 0.5))
    add("F3: срез к отн. части T22 (w = 0,5) → срез к m252 → пол", L.layers(C, D2, D2["_x"].to_numpy()), "PIT")
    e, z = np.log(D["rv"] / D["s3"]).to_numpy(), np.log(t22 / D["s3"]).to_numpy()
    n = np.maximum(C.n, 2)
    cz, ce, czz, cze = C.csum(z), C.csum(e), C.csum(z * z), C.csum(z * e)
    b = np.where(C.n >= M.MINP, (cze - cz * ce / n) / np.maximum(czz - cz * cz / n, 1e-12), 0.0)
    add("S3 · exp(b·(ln T22 − ln S3 − среднее)), b — МНК по закрытым парам", D["s3"].to_numpy() * np.exp(b * (z - cz / n)), "PIT", note=f"b по годам {L.by_year(b, D)}; T22 как вспомогательный прогноз (линейный аналог признака)")
    # линейный аналог: свежесть и веса по близости режима
    tr, At, yt, te, Ae = lin_data(P, D, X)
    base = lin_series(tr, At, yt, te, Ae, "Y", 1, None)
    lb = L.layers(C, D, base)
    D["_lin"], D["_linl"] = base, lb
    lin = {"линейная, окно как у F3 (год, t⁺ ≤ Y−2)": base, "линейная, год, t⁺ ≤ Y−1": lin_series(tr, At, yt, te, Ae, "Y", 0, None),
           "линейная, квартал, t⁺ < начала квартала": lin_series(tr, At, yt, te, Ae, "Q", 0, None), "линейная, месяц, t⁺ < начала месяца": lin_series(tr, At, yt, te, Ae, "M", 0, None)}
    for bw in (0.15, 0.3, 0.6):
        lin[f"линейная, месяц, окно F3 (t⁺ ≤ год назад), веса ядром по L252, ширина {bw}"] = lin_series(tr, At, yt, te, Ae, "M", 1, bw)
        lin[f"линейная, месяц, свежее окно, веса ядром по L252, ширина {bw}"] = lin_series(tr, At, yt, te, Ae, "M", 0, bw)
    lin["линейная, месяц, окно со сдвигом на год (t⁺ ≤ начало месяца − 1 год), без весов"] = lin_series(tr, At, yt, te, Ae, "M", 1, None)
    for nm, v in lin.items():
        r = L.row2(C, nm, v, "линейный аналог", bases=("_lin", "s3"))
        r2 = L.row2(C, nm, L.layers(C, D, v), "", bases=("_linl", "s3"))
        r = {("к_ЛИН" + k[4:] if k.startswith("к_F3") else k): val for k, val in r.items()}
        r["со_слоями_M17"], r["со_слоями_к_ЛИН+слои_%"], r["со_слоями_к_ЛИН+слои_лет"], r["со_слоями_к_ЛИН+слои_p"] = r2["M17_dev"], r2["к_F3_%"], r2["к_F3_лет"], r2["к_F3_p"]
        r["со_слоями_к_S3_%"] = r2["к_S3_%"]
        R.append(r)
    per = D["date"].dt.to_period("Q").astype(str)
    g = lambda v: pd.Series(np.asarray(v), index=D.index).groupby(per).mean()  # noqa: E731
    Qt = pd.DataFrame({"QLIKE_S3": g(M.ql(D["rv"], D["s3"])), "QLIKE_Y1+слои": g(M.ql(D["rv"], ly1)), "bias_S3": g(np.log(D["rv"] / D["s3"])), "bias_Y1+слои": g(np.log(D["rv"] / ly1)),
                       "QLIKE_лин_окно_F3+слои": g(M.ql(D["rv"], lb)), "QLIKE_лин_квартал+слои": g(M.ql(D["rv"], L.layers(C, D, lin["линейная, квартал, t⁺ < начала квартала"])))}).reset_index(names="квартал")
    return pd.DataFrame(R), Qt


# ---------- остаток ошибки S3 ----------
def decomp(rv: np.ndarray, f: np.ndarray) -> tuple:
    """QLIKE = уровень + наклон + остаток: уровень = mean(r) − 1 − ln mean(r), r = RV/F; наклон — что снимает пересчёт ln F → a + b·ln F (a, b — минимум QLIKE на группе: потолок)."""
    r = rv / f
    q, lev = float(np.mean(M.ql(rv, f))), float(r.mean() - 1 - np.log(r.mean()))
    lf, lc = np.log(f), np.log(f).mean()
    fun = lambda p: float(np.mean(M.ql(rv, np.exp(p[0] + p[1] * (lf - lc)))))  # noqa: E731
    o = minimize(fun, [lc + np.log(r.mean()), 1.0], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 4000})
    return q, lev, q - lev - float(o.fun), float(o.fun), float(o.x[1])


def t_decomp(D: pd.DataFrame, C) -> pd.DataFrame:
    rows = []
    D["_monl"] = L.layers(C, D, D["mon"].to_numpy())
    for c, nm in (("f", "F3"), ("s3", "S3 (срез → пол)"), ("_monl", "MON → срез → пол")):
        for scope, keys in (("бумага (весь dev)", ["ticker"]), ("бумага × год", ["ticker", "yr"])):
            G = pd.DataFrame([dict(zip(keys, k if isinstance(k, tuple) else (k,))) | dict(zip(("q", "ур", "накл", "ост", "b"), decomp(g["rv"].to_numpy(), g[c].to_numpy()))) | {"bias": float(np.log(g["rv"] / g[c]).mean())}
                              for k, g in D.groupby(keys)])
            if scope.startswith("бумага ("):
                rows.append({"ряд": nm, "группы": scope, "срез": "М17", "QLIKE": G["q"].mean(), "уровень": G["ур"].mean(), "наклон": G["накл"].mean(), "остаток": G["ост"].mean(), "наклон_b": G["b"].mean(), "bias": G["bias"].mean()})
                if c == "s3":
                    for _, g in G.iterrows():
                        rows.append({"ряд": nm, "группы": scope, "срез": g["ticker"], "QLIKE": g["q"], "уровень": g["ур"], "наклон": g["накл"], "остаток": g["ост"], "наклон_b": g["b"], "bias": g["bias"]})
            else:
                for y, g in [("М17 всех лет", G)] + list(G.groupby("yr")):
                    rows.append({"ряд": nm, "группы": scope, "срез": str(y), "QLIKE": g["q"].mean(), "уровень": g["ур"].mean(), "наклон": g["накл"].mean(), "остаток": g["ост"].mean(), "наклон_b": g["b"].mean(), "bias": g["bias"].mean()})
    return pd.DataFrame(rows)


def t_third(D: pd.DataFrame, C) -> pd.DataFrame:  # xtask: длинная — линейный перечень строк таблицы
    R = []
    add = lambda *a, **k: R.append(L.row2(C, *a, **k))  # noqa: E731
    s3, rv = D["s3"].to_numpy(), D["rv"].to_numpy()
    e, r = np.log(rv / s3), rv / s3
    n = np.maximum(C.n, 2).astype(float)
    var = np.maximum((C.csum(e * e) - C.csum(e) ** 2 / n) / (n - 1), 0)
    on = C.n >= M.MINP
    add("S3 (база)", s3, "база")
    for nm, key in (("общий", None), ("по году", "yr"), ("по бумаге", "ticker"), ("бумага × год", ["ticker", "yr"])):
        c = (rv / s3).mean() if key is None else pd.Series(r).groupby([D[k].to_numpy() for k in ([key] if isinstance(key, str) else key)]).transform("mean").to_numpy()
        add(f"оракул: множитель mean(RV/F) {nm}", s3 * c, "оракул", note="потолок слоя уровня")
    add("КЛ1 над S3: exp(s²/2), PIT", s3 * np.where(on, np.exp(var / 2), 1.0), "PIT", note="КЛ1 над F3 на full просмотрен ранее (docs/otchety/gl3v/M7/GRU_H22/PRICHINY.md)")
    for a in (0.25, 0.5):
        add(f"частичная КЛ1 над S3: exp({a}·s²/2), доля фикс.", s3 * np.where(on, np.exp(a * var / 2), 1.0), "PIT s²", note="доля выбрана по dev — потолок")
    add("КЛ3 над S3: mean(RV/F) закрытых пар, PIT", s3 * np.where(on, C.csum(r) / n, 1.0), "PIT")
    f, i = L.pit_pick(C, [s3 * c for c in GC])
    add("общий множитель из сетки по QLIKE закрытых пар, PIT", f, "PIT", note=f"c по годам {L.by_year(np.array(GC)[i], D)}")
    # множитель по бумаге (сжатый к 1): c_i = (Σ r_i + 60) / (n_i + 60) по закрытым парам бумаги
    ci = np.ones(len(D))
    d, tp = D["date"].to_numpy("datetime64[ns]"), D["tp"].to_numpy("datetime64[ns]")
    for t in M.TICKERS:
        m = (D["ticker"] == t).to_numpy()
        o = np.argsort(tp[m], kind="stable")
        k = np.searchsorted(tp[m][o], d[m], side="right")
        ci[m] = (np.concatenate([[0.0], np.cumsum(r[m][o])])[k] + 60) / (k + 60)
    add("множитель по бумаге (PIT, сжатие к 1 весом 60 пар)", s3 * ci, "PIT")
    add("множитель по бумаге, центрированный по дате (уровень рынка не меняется)", s3 * ci / np.exp(pd.Series(np.log(ci)).groupby(D["date"].to_numpy()).transform("mean").to_numpy()), "PIT")
    # потолок сверху: по долгому уровню своей бумаги; после затухания рыночного всплеска
    for anc in ("m252", "g504", "m504"):
        a = D[anc].to_numpy()
        f, i = L.pit_pick(C, [np.where(np.isfinite(a), np.minimum(s3, b * a), s3) for b in GB])
        add(f"потолок: min(S3, β·{anc}), β PIT", f, "PIT", note=f"β по годам {L.by_year(np.where(np.isinf(np.array(GB)[i]), 9, np.array(GB)[i]), D)} (9 — без потолка)")
    mk = L.mk_part(D, "s3")
    for k in (1.5, 2.0):
        for mem in ("mk_mx66", "mk_mx126"):
            fade = ((D[mem] - D["mk_L504"]).to_numpy() > np.log(k)) & ((D["mk_s5"] - D["mk_L504"]).to_numpy() <= np.log(k))
            for lev, nm in (("mk_L504", "долгого рыночного уровня"), ("mk_s22", "рынка 22 дней")):
                a = D[lev].to_numpy()
                f, i = L.pit_pick(C, [L.shift_mk(D, "s3", np.where(fade & np.isfinite(a) & np.isfinite(b), np.minimum(mk, np.log(b) + a), mk)) for b in GB])
                add(f"потолок после затухания всплеска (> {k} × L504 за {mem[5:]} дат, сейчас ниже): рыночная часть ≤ β × {nm}, β PIT", f, "PIT",
                    note=f"β по годам {L.by_year(np.where(np.isinf(np.array(GB)[i]), 9, np.array(GB)[i]), D)}; доля строк в режиме {fade.mean():.3f}")
    fade = ((D["mk_mx66"] - D["mk_L504"]).to_numpy() > np.log(2.0)) & ((D["mk_s5"] - D["mk_L504"]).to_numpy() <= np.log(2.0))
    for b in (1.5, 2.0, 3.0):
        add(f"потолок после затухания (k = 2, память 66): рыночная часть ≤ {b} × рынка 22 дней, фикс.", L.shift_mk(D, "s3", np.where(fade, np.minimum(mk, np.log(b) + D["mk_s22"].to_numpy()), mk)), "фикс.", note="β выбрано по dev — потолок")
    # второй пол: по более коротким уровням своей бумаги
    for anc in ("g252", "a66"):
        a = np.nan_to_num(D[anc].to_numpy(), nan=0.0)
        k2 = C.pit(lambda kk: np.maximum(s3, kk * a), M.GK)
        add(f"второй пол: max(S3, κ·{anc}), κ PIT", np.maximum(s3, k2 * a), "PIT", note=f"κ по годам {L.by_year(k2, D)}")
    return pd.DataFrame(R)


def build(D, C, P, X) -> dict:
    sc, qt = t_scheme(D, C, P, X)
    return {"R5_skhema.csv": sc, "R5b_Y1_kvartaly.csv": qt, "R6_s3_razlozhenie.csv": t_decomp(D, C), "R7_tretiy_sloy.csv": t_third(D, C)}
