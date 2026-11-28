"""Р5-C6H5: расчёты Г карточки h5 — свойства входов на dev (Р-Г4, Р-Г6, цель для AG, воспроизведение S1). QLIKE кандидатов не считается (83).

Р-Г6 считает QLIKE и разложение ТОЛЬКО базы B0 h5 (диагностика потерь базы, толкование (71)). Печать — markdown на stdout:
  python3 -W ignore -m models_v2.gl3v.t4c6.h5_g
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t1s import s_calc as S
from models_v2.gl3v.t4c6 import h5_ag as AG, h5_ctrl as K, h5_feat as F, h5_run as R, h5_s1 as S1

CORR_MAX = 0.95
S1_PARQUET = R.ROOT / "data/regen/gl3v/T1/T1s.S1.KL0.dev.h1.parquet"


def harc_x(p: pd.DataFrame) -> pd.DataFrame:
    """ln C_d, ln C_w, ln C_m HAR-C (C = RV − J, J пропуск → 0, RV после rv_pos; окна d0, ln(clip 1e-10)), индекс как у p."""
    c = feat.rv_pos(p)[0] - p["jump"].fillna(0.0)
    d, w, m = feat._win(p, c, 0)
    return pd.DataFrame({"lnC_d": np.log(np.clip(d, 1e-10, None)), "lnC_w": np.log(np.clip(w, 1e-10, None)), "lnC_m": np.log(np.clip(m, 1e-10, None))})


def g4(p: pd.DataFrame, fr: pd.DataFrame) -> tuple:
    """Корреляции 7 признаков с ln C^d, ln C^w, ln C^m на строках кадра (парные, конечные); доля NaN. Возврат (corr, nan_share, исключаемые)."""
    X = pd.DataFrame(R.rb_matrix(fr, p), columns=list(F.NAMES))
    H = pd.DataFrame(R.to_fr(fr, harc_x(p), p), columns=["lnC_d", "lnC_w", "lnC_m"])
    cr = pd.DataFrame({h: {x: X[x].corr(H[h]) for x in X} for h in H})
    return cr, F.nan_share(X), [x for x in X if (cr.loc[x].abs() > CORR_MAX).any()]


def qlike(y, f):
    r = y / f
    return r - np.log(r) - 1.0


def decomp_ticker(y: np.ndarray, lf: np.ndarray) -> dict:
    """Разложение QLIKE бумаги (`PRICHINY.md`): уровень = mean(r) − 1 − ln mean(r), r = y/F; остаток — QLIKE после пересчёта ln F → a + b·ln F (подгонка на самой группе — потолок);
    наклон = q − уровень − остаток; bias = mean ln(y/F)."""
    from scipy.optimize import minimize
    r = y / np.exp(lf)
    q = float(np.mean(qlike(y, np.exp(lf))))
    lvl = float(r.mean() - 1.0 - np.log(r.mean()))
    ly = np.log(y)

    def obj(ab):
        z = ab[0] + ab[1] * lf
        return float(np.mean(np.exp(ly - z) + z - ly - 1.0))

    best = minimize(obj, [0.0, 1.0], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-14, maxiter=4000))
    return dict(q=q, level=lvl, slope=q - lvl - best.fun, resid=float(best.fun), bias=float(np.mean(np.log(r))), a=float(best.x[0]), b=float(best.x[1]))


def g6(fr: pd.DataFrame) -> pd.DataFrame:
    """М17-свёртка разложения B0 h5 на dev (среднее по 17 бумагам, равные веса)."""
    rows = [decomp_ticker(g["y"].to_numpy(float), g["lf"].to_numpy(float)) for _, g in fr[fr["y"] > 0].groupby("ticker")]
    return pd.DataFrame(rows).mean().to_frame("M17 dev").T


def g_target(p: pd.DataFrame, fr: pd.DataFrame) -> dict:
    """Определение цели h5 по коду: y5 = RV одного дня t + 5 строки бумаги (`data.pairs` шкала О); сверка с кадром B0."""
    sh = p.groupby("ticker", sort=False)["rv"].shift(-5)
    chk = pd.Series(sh.to_numpy(float), index=pd.MultiIndex.from_arrays([p["date"], p["ticker"]]))
    mine = chk.reindex(pd.MultiIndex.from_arrays([fr["date"], fr["ticker"]])).to_numpy(float)
    tp5 = p.groupby("ticker", sort=False)["date"].shift(-5)
    tpm = pd.Series(tp5.to_numpy(), index=pd.MultiIndex.from_arrays([p["date"], p["ticker"]])).reindex(pd.MultiIndex.from_arrays([fr["date"], fr["ticker"]])).to_numpy()
    return dict(n=len(fr), y_eq_rv_t5=bool(np.array_equal(mine, fr["y"].to_numpy(float))), tp_eq_date_t5=bool((tpm == fr["tp"].to_numpy("datetime64[ns]")).all()))


def s1_check(p: pd.DataFrame) -> dict:
    """Пересчитанные коэффициенты S1 h1 дают ряд `T1s.S1.KL0.dev.h1` побитно (f = clip(exp(lnf), 1e-10))."""
    models, lnf = S1.s1_models(p)
    mine = lnf[lnf["date"].dt.year >= 2017].assign(f=lambda d: np.clip(np.exp(d["lnf"].to_numpy()), 1e-10, None))
    ref = pd.read_parquet(S1_PARQUET)
    m = ref.merge(mine[["date", "ticker", "f"]], on=["date", "ticker"], how="outer", suffixes=("", "_my"), indicator=True)
    both = m["_merge"] == "both"
    return dict(n_ref=len(ref), n_my=len(mine), n_both=int(both.sum()), bitwise=bool(np.array_equal(m.loc[both, "f"], m.loc[both, "f_my"])),
                max_abs=float(np.abs(m.loc[both, "f"] - m.loc[both, "f_my"]).max()), coefs={y: (c.round(6).tolist(), round(i, 6)) for y, (c, i) in models.items()})


def ag_inputs_facts(p: pd.DataFrame, fr: pd.DataFrame) -> dict:
    """Свойства входов AG на dev (без QLIKE): доля определённых строк, уровневый сдвиг ln F_it − ln F⁰, масштаб x, корреляции; AG0 против AG по доле строк."""
    models, _ = S1.s1_models(p)
    imp = AG.load_impulse(R.IMP)
    out = {}
    for name, im in (("AG", imp), ("AG0", None)):
        li = R.ag_lnit(fr, p, models, im)
        x = AG.centered_diff(fr, li)
        ok = np.isfinite(li)
        out[name] = dict(def_ln_it=float(ok.mean()), def_x=float(np.isfinite(x).mean()), level_shift_mean=float(np.nanmean(li - fr["lf"].to_numpy(float))),
                         sd_x=float(np.nanstd(x)), corr_x_lf=float(pd.Series(x).corr(pd.Series(fr["lf"].to_numpy(float)))),
                         corr_lnit_lf=float(pd.Series(li).corr(pd.Series(fr["lf"].to_numpy(float)))))
    out["impulse"] = dict(n=int(imp.notna().sum()), mean=float(imp.mean()), sd=float(imp.std()))
    return out


def main() -> None:
    p = data.load("dev", "diss", fill="median")
    fr = R.load_h5()
    cr, nan, drop = g4(p, fr)
    print("## Р-Г4\n", cr.round(3).to_markdown(), "\nNaN:", {k: round(v, 4) for k, v in nan.items()}, "\nисключаются (|corr| > 0,95):", drop or "нет")
    print("\n## Р-Г6\n", g6(fr).round(4).to_markdown(), "\nQLIKE M17 dev B0:", round(float(np.mean([qlike(g['y'].to_numpy(float), np.exp(g['lf'].to_numpy(float))).mean() for _, g in fr.groupby('ticker')])), 4))
    print("\n## AG: цель\n", g_target(p, fr))
    print("\n## S1\n", s1_check(p))
    print("\n## AG: входы\n", ag_inputs_facts(p, fr))


if __name__ == "__main__":
    main()
