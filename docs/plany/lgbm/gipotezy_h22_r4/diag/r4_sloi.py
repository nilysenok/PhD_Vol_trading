"""Q2 (б) слои по бумаге с усадкой к общему; Q3 (в) другие якоря как добавка над ENS; Q4 (г) поправка смещения по бумаге над ENS. Только dev, PIT.

Q2: в цепочке ENS срез (w) и / или пол (κ) выбираются по бумаге: argmin по сетке оценки (S_i + n0 · S_пул / N_пул) / (n_i + n0), закрытые пары t⁺ ≤ d;
    n0 = inf — общий выбор (вложение: ряд обязан совпасть с ENS побитно). Контроль — параметры соседней бумаги.
Q3: второй пол или второй срез поверх готового ENS к якорю другого горизонта (g252, g126, m126, смесь ½ m252 + ½ g504); контроль — якорь соседней бумаги.
Q4: e = ln(RV / ENS) закрытых пар; относительная поправка δ_i = (S_i − n_i · μ_пул) / (n_i + n0) — общий уровень (страховка) не меняется;
    множитель c_i = mean(RV/F) с усадкой; относительный c_i / c_пул; окно последних 252 пар. Контроль — поправка соседней бумаги.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r4_lib as R
from models_v2.gl3v.lgbm_h22a import anchors, layers as Ly, load

N0 = 250.0


def s3_t(K, n0: float, which: str, nb: bool = False):
    """Функция pre → «срез → пол» с параметрами по бумаге (which: floor / slice / both). nb — контроль: параметры соседней бумаги."""
    C = K.e.C

    def tr(v):
        return np.nan_to_num(K.neighbor(v), nan=0.0) if nb else v

    def f(pre):
        if which in ("slice", "both"):
            w = tr(K.pit_t(lambda v: Ly.xs(pre, C.la, v, C.dt), Ly.GW, n0))
            x = Ly.xs(pre, C.la, w, C.dt)
        else:
            x = Ly.slice_pit(C.pr, C.dt, pre, C.la)[0]
        if which in ("floor", "both"):
            k = tr(K.pit_t(lambda v: Ly.floor(x, v, C.g), Ly.GK, n0))
            return Ly.floor(x, k, C.g)
        return Ly.floor_pit(C.pr, x, C.g)[0]
    return f


def pre_s(K, s):
    D = K.D
    return K.pre if s is None else np.exp(0.5 * np.log(D[f"n{s}"].to_numpy()) + 0.5 * np.log(D[f"m{s}"].to_numpy()))


def q2(K) -> list:
    rows = []
    nest = K.pipe(K.pre, s3_t(K, np.inf, "both"))
    if np.abs(nest - K.ens).max() != 0.0:
        raise SystemExit("вложение Q2: n0 = inf не равен ENS побитно")
    for which, nm in (("floor", "пол κ_i"), ("slice", "срез w_i"), ("both", "срез w_i и пол κ_i")):
        for n0 in ((0.0, N0, 1000.0) if which != "both" else (0.0, N0)):
            fn = s3_t(K, n0, which)
            f = K.pipe(K.pre, fn)
            seeds = {s: K.pipe(pre_s(K, s), fn) for s in R.SEEDS}
            ctrl = K.pipe(K.pre, s3_t(K, n0, which, nb=True))
            rows.append(K.row("Q2", f"ENS: {nm} по бумаге, усадка n0 = {n0:g}", f, "PIT", seeds=seeds, ctrl=ctrl, note="вложение n0 = inf → ENS побитно (проверено)"))
    return rows


def anchors_extra(K) -> pd.DataFrame:
    """Якоря других горизонтов из панели RV (дни ≤ d своей бумаги): m126, g252, g126."""
    P = load.read_panel(str(R.EXT))
    a = anchors.roll_anchors(P, win_m=126, win_g=252)[["date", "ticker", "am", "ag"]].rename(columns={"am": "m126", "ag": "g252"})
    b = anchors.roll_anchors(P, win_m=126, win_g=126)[["date", "ticker", "ag"]].rename(columns={"ag": "g126"})
    A = K.D[["date", "ticker"]].merge(a, on=["date", "ticker"], how="left").merge(b, on=["date", "ticker"], how="left")
    if A["date"].max() > R.LAST_D:
        raise SystemExit("отказ: якорь позже 30.11.2021")
    return A


def q3(K) -> list:
    C, rows = K.e.C, []
    A = anchors_extra(K)
    for col in ("g252", "g126"):
        g = A[col].to_numpy()
        f = Ly.floor_pit(C.pr, K.ens, g)[0]
        seeds = {s: Ly.floor_pit(C.pr, K.ens_s[s], g)[0] for s in R.SEEDS}
        ctrl = Ly.floor_pit(C.pr, K.ens, K.neighbor(g))[0]
        rows.append(K.row("Q3", f"ENS → второй пол κ·{col} (κ PIT)", f, "PIT", seeds=seeds, ctrl=ctrl, note=f"доля строк на полу {float((f > K.ens).mean()):.3f}"))
    las = {"m126": np.log(A["m126"].to_numpy()), "g252": np.log(A["g252"].to_numpy()), "½ m252 + ½ g504": 0.5 * C.la + 0.5 * np.log(C.g)}
    for nm, la in las.items():
        f, w = Ly.slice_pit(C.pr, C.dt, K.ens, la)
        seeds = {s: Ly.slice_pit(C.pr, C.dt, K.ens_s[s], la)[0] for s in R.SEEDS}
        ctrl = Ly.slice_pit(C.pr, C.dt, K.ens, K.neighbor(la))[0]
        rows.append(K.row("Q3", f"ENS → второй срез к отн. части {nm} (w PIT)", f, "PIT", seeds=seeds, ctrl=ctrl, note=f"w по годам {R.by_year(w, K.yr)}"))
    return rows


def bias_t(K, f: np.ndarray, kind: str, n0: float, last: int | None = None, nb: bool = False) -> np.ndarray:
    rv, Np = K.rv, K.n_p.astype(float)
    if kind == "ln":
        e = np.log(rv / f)
        mu = K.psum(e) / np.maximum(Np, 1)
        Si, Ni = K.gsum(e, last), K.gsum(np.ones(len(f)), last)
        adj = (Si - Ni * mu) / np.maximum(Ni + n0, 1e-12)
    else:
        r = rv / f
        cp = K.psum(r) / np.maximum(Np, 1)
        Ri, Ni = K.gsum(r, last), K.gsum(np.ones(len(f)), last)
        ci = (Ri + n0 * cp) / np.maximum(Ni + n0, 1e-12)
        adj = np.log(np.where(Ni + n0 > 0, ci, 1.0)) - (np.log(cp) if kind == "c_rel" else 0.0)
    ok = (Np >= R.MINP) & ((Ni >= R.MINP) if n0 == 0 else True)
    adj = np.where(ok, adj, 0.0)
    if nb:
        adj = np.nan_to_num(K.neighbor(adj), nan=0.0)
    return f * np.exp(adj)


def q4(K) -> list:
    rows = []
    var = (("ln", N0, None, "относительная ln-поправка δ_i − μ, усадка 250"), ("ln", 0.0, None, "относительная ln-поправка без усадки"),
           ("ln", N0, 252, "относительная ln-поправка, последние 252 пары бумаги, усадка 250"),
           ("c", N0, None, "множитель c_i = mean(RV/F) с усадкой 250 (уровень меняется)"), ("c_rel", N0, None, "относительный множитель c_i / c_пул, усадка 250"))
    for kind, n0, last, nm in var:
        f = bias_t(K, K.ens, kind, n0, last)
        seeds = {s: bias_t(K, K.ens_s[s], kind, n0, last) for s in R.SEEDS}
        ctrl = bias_t(K, K.ens, kind, n0, last, nb=True)
        rows.append(K.row("Q4", f"ENS → {nm}", f, "PIT", seeds=seeds, ctrl=ctrl, note=f"средняя |поправка ln| {float(np.abs(np.log(f / K.ens)).mean()):.4f}"))
    return rows


def build(K) -> tuple:
    r2, r3, r4 = q2(K), q3(K), q4(K)
    return r2 + r3 + r4
