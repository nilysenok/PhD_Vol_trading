"""Q6 (е) сглаженная цель вокруг дня цели — линейный PIT-аналог (не бустинг); Q7 (ж) прогноз h5 LightGBM (`UPR8.LG5.GF175` dev) как член, якорь и поправка ENS.

Q6: МНК на пуле 17 бумаг, входы дня d — ln RV дня и ln средних RV за 5, 22, 66, 252 дня; модель на год Y по парам, у которых конец окна цели ≤ 31.12.(Y−1).
    Цели: y1 = ln RV(t+22); y2 = ln среднего RV(t+18…t+26); y2 + квантиль 0,6 остатков обучения. Каждая — член ENS-pre^⅔ · L^⅓ под всеми слоями.
    Контроль уровня для y2: прогноз y1, сдвинутый на среднее (y2 − y1) обучающих пар года (PIT): показывает, сколько эффекта — уровень, а не форма.
Q7: H5 — геом. среднее зёрен 42–44; читаются только date, ticker, f строк с датой ≤ 30.11.2021. Контроль — H5, циклически сдвинутый на 252 строки бумаги.
    После просмотра (помечено): срез к отн. части средней RV за 5 и 22 дня без модели (знает ли H5 больше недавней RV) и сочетание «срез к H5 → срез к m126».
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r4_lib as R
import r4_sloi
from models_v2.gl3v.lgbm_h22a import layers as Ly, load

H5 = "data/regen/gl3v/UPR8/UPR8.LG5.GF175_dev_s{}.parquet"
GB = (0.0, -0.2, -0.1, 0.1, 0.2, 0.3)
XS = ("x1", "x5", "x22", "x66", "x252")


def lin_panel() -> pd.DataFrame:
    P = load.read_panel(str(R.EXT)).sort_values(["ticker", "date"]).reset_index(drop=True)
    if P["date"].max() > R.CUT:
        raise SystemExit("отказ: панель позже 31.12.2021")
    g = P.groupby("ticker", sort=False)["rv"]
    P["x1"] = np.log(P["rv"].where(P["rv"] > 0))
    for w in (5, 22, 66, 252):
        P[f"x{w}"] = np.log(g.transform(lambda s, w=w: s.rolling(w).mean()))
    gd = P.groupby("ticker", sort=False)["date"]
    P["y1"], P["e1"] = np.log(g.shift(-22).where(g.shift(-22) > 0)), gd.shift(-22)
    P["y2"], P["e2"] = np.log(g.transform(lambda s: s.rolling(9).mean().shift(-26))), gd.shift(-26)
    return P


def fit_year(P: pd.DataFrame, Y: int, y: str, e: str) -> tuple:
    tr = P[(P[e] <= pd.Timestamp(Y - 1, 12, 31)) & P[list(XS) + [y]].notna().all(axis=1) & np.isfinite(P[y])]
    if tr[e].max() > R.CUT:
        raise SystemExit("отказ: пара обучения позже 31.12.2021")
    X = np.column_stack([np.ones(len(tr))] + [tr[c].to_numpy() for c in XS])
    b = np.linalg.lstsq(X, tr[y].to_numpy(), rcond=None)[0]
    res = tr[y].to_numpy() - X @ b
    return b, float(np.quantile(res, 0.6)), len(tr)


def on_frame(K, P: pd.DataFrame, cols) -> pd.DataFrame:
    return K.D[["date", "ticker"]].merge(P[["date", "ticker"] + list(cols)], on=["date", "ticker"], how="left")


def lin_fc(K, P: pd.DataFrame) -> tuple:
    """Прогнозы ln на строках кадра: y1, y2, y2q (+ квантиль 0,6), y1c (y1 + средний (y2 − y1) обучения)."""
    A = on_frame(K, P, XS)
    X = np.column_stack([np.ones(len(A))] + [A[c].to_numpy() for c in XS])
    out = {k: np.full(len(A), np.nan) for k in ("y1", "y2", "y2q", "y1c")}
    n = {}
    for Y in R.YEARS:
        m = (K.yr == Y)
        b1, _, n1 = fit_year(P, Y, "y1", "e1")
        b2, q2, n2 = fit_year(P, Y, "y2", "e2")
        tr = P[(P["e2"] <= pd.Timestamp(Y - 1, 12, 31)) & P[list(XS) + ["y1", "y2"]].notna().all(axis=1) & np.isfinite(P["y1"]) & np.isfinite(P["y2"])]
        c = float((tr["y2"] - tr["y1"]).mean())
        out["y1"][m], out["y2"][m] = X[m] @ b1, X[m] @ b2
        out["y2q"][m], out["y1c"][m] = X[m] @ b2 + q2, X[m] @ b1 + c
        n[Y] = (n1, n2)
    for k, v in out.items():
        if not np.isfinite(v).all():
            raise SystemExit(f"линейный прогноз {k}: пропуски")
    return out, n


def q6(K, P: pd.DataFrame) -> list:
    L, n = lin_fc(K, P)
    D, rows = K.D, []
    mix = lambda pre, ly: np.exp(2 / 3 * np.log(pre) + ly / 3)  # noqa: E731
    pre_s = {s: np.exp(0.5 * np.log(D[f"n{s}"].to_numpy()) + 0.5 * np.log(D[f"m{s}"].to_numpy())) for s in R.SEEDS}
    note_n = "строк обучения по годам (y1/y2): " + "; ".join(f"{Y}: {a}/{b}" for Y, (a, b) in n.items())
    for k, nm in (("y1", "ln RV(t+22)"), ("y2", "ln среднего RV(t+18…t+26)"), ("y2q", "ln среднего RV(t+18…t+26) + квантиль 0,6 остатков")):
        f = K.pipe(mix(K.pre, L[k]))
        seeds = {s: K.pipe(mix(pre_s[s], L[k])) for s in R.SEEDS}
        ctrl = K.pipe(mix(K.pre, L["y1c"])) if k != "y1" else K.pipe(mix(K.pre, K.roll_t(L["y1"])))
        rows.append(K.row("Q6", f"ENS-pre^⅔ · линейный({nm})^⅓ → все слои", f, "PIT (линейный аналог)", seeds=seeds, ctrl=ctrl,
                          note=("контроль — y1 со сдвигом уровня (y2 − y1) обучения" if k != "y1" else "контроль — y1, сдвинутый на 252 строки бумаги") + "; " + note_n))
    for k, nm in (("y1", "ln RV(t+22)"), ("y2", "ln среднего RV(t+18…t+26)")):
        rows.append(K.row("Q6", f"справочно: линейный({nm}) один → все слои", K.pipe(np.exp(L[k])), "справочно"))
    return rows


def q7(K, P: pd.DataFrame) -> list:
    D, C, rows = K.D, K.e.C, []
    h5s = {s: R.read_f(H5.format(s), D) for s in R.SEEDS}
    h5 = np.exp(np.mean([np.log(v) for v in h5s.values()], axis=0))
    hc = K.roll_t(h5)
    f3, mon = np.log(D["f3"].to_numpy()), np.log(D["mon"].to_numpy())
    ns = {s: (np.log(D[f"n{s}"].to_numpy()), np.log(D[f"m{s}"].to_numpy())) for s in R.SEEDS}
    t3 = lambda a, b, h: np.exp((a + b + np.log(h)) / 3)  # noqa: E731
    q4 = lambda a, b, h: np.exp(0.375 * a + 0.375 * b + 0.25 * np.log(h))  # noqa: E731
    for fn, nm in ((t3, "(F3·MON·H5)^⅓"), (q4, "ENS-pre^¾ · H5^¼")):
        rows.append(K.row("Q7", f"{nm} → все слои", K.pipe(fn(f3, mon, h5)), "PIT слоёв", seeds={s: K.pipe(fn(*ns[s], h5s[s])) for s in R.SEEDS},
                          ctrl=K.pipe(fn(f3, mon, hc)), note=f"H5 один к ENS {K.eff(h5):+.2f} %"))
    sl = lambda base, la: Ly.slice_pit(C.pr, C.dt, base, la)  # noqa: E731
    f, w = sl(K.ens, np.log(h5))
    rows.append(K.row("Q7", "ENS → срез к отн. части ln H5 (w PIT)", f, "PIT", seeds={s: sl(K.ens_s[s], np.log(h5s[s]))[0] for s in R.SEEDS},
                      ctrl=sl(K.ens, np.log(hc))[0], note=f"w по годам {R.by_year(w, K.yr)}"))
    f, k = Ly.floor_pit(C.pr, K.ens, h5)
    rows.append(K.row("Q7", "ENS → пол κ·H5 (κ PIT)", f, "PIT", seeds={s: Ly.floor_pit(C.pr, K.ens_s[s], h5s[s])[0] for s in R.SEEDS},
                      ctrl=Ly.floor_pit(C.pr, K.ens, hc)[0], note=f"κ по годам {R.by_year(k, K.yr)}"))

    def corr(base, h):
        b = Ly.pit(C.pr, lambda v: base * np.exp(v * (np.log(h) - np.log(base))), GB)
        return base * np.exp(b * (np.log(h) - np.log(base))), b
    f, b = corr(K.ens, h5)
    rows.append(K.row("Q7", "ENS · exp(b·(ln H5 − ln ENS)) (b PIT)", f, "PIT", seeds={s: corr(K.ens_s[s], h5s[s])[0] for s in R.SEEDS},
                      ctrl=corr(K.ens, hc)[0], note=f"b по годам {R.by_year(b, K.yr)}"))
    rows.append(K.row("Q7", "справочно: H5 один → все слои", K.pipe(h5), "справочно"))
    # после просмотра
    A = on_frame(K, P, ("x5", "x22"))
    for c, nm in (("x5", "средней RV за 5 дней"), ("x22", "средней RV за 22 дня")):
        la = A[c].to_numpy()
        f, w = sl(K.ens, la)
        rows.append(K.row("Q7", f"ENS → срез к отн. части ln {nm}, без модели (после просмотра)", f, "после просмотра", seeds={s: sl(K.ens_s[s], la)[0] for s in R.SEEDS},
                          ctrl=sl(K.ens, K.roll_t(la))[0], note=f"контроль информации H5; w по годам {R.by_year(w, K.yr)}"))
    lm = np.log(r4_sloi.anchors_extra(K)["m126"].to_numpy())
    two = lambda base, lh: sl(sl(base, lh)[0], lm)[0]  # noqa: E731
    rows.append(K.row("Q7", "ENS → срез к ln H5 → срез к m126 (после просмотра)", two(K.ens, np.log(h5)), "после просмотра",
                      seeds={s: two(K.ens_s[s], np.log(h5s[s])) for s in R.SEEDS}, ctrl=two(K.ens, np.log(hc)),
                      note="сочетание двух строк с плюсом вне 2020 года; выбрано после просмотра; контроль — H5 сдвинут на 252 (срез к m126 остаётся)"))
    return rows


def build(K) -> list:
    P = lin_panel()
    return q6(K, P) + q7(K, P)
