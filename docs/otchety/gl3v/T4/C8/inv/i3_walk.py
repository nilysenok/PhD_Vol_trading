"""INV_P22, шаг 3 (диагностика, только чтение): полный помесячный проход якоря (выбор θ = 0 / w по блокам включительно) в вариантах оператора.
Код `t4c8`/`t4c7` не меняется: варианты — подмена функций `t4c7.walk._ln_a`, `walk.LinDesign`, `walk.LEVEL_TOL` только в памяти этого процесса.
  V0  как есть (S по бумаге, a_i) — должен совпасть с записанным рядом (гипотезы 5, 8);
  V1  S ≡ 1, применяется h = a_i + w·ℓ;
  V2  S ≡ 1, применяется w·ℓ (a_i только в подгонке);
  V3  S ≡ 1, без a_i и в подгонке, и в применении;
  V4  S без уровня: clip(w·ℓ; min_T, max_T) по бумаге (нормировки mean_T A = 1 нет).
Плюс: w при обычной QLIKE (без ρ_κ) на полном пуле активных месяцев — против w записанного RFit (гипотеза 7); разложение уровня S на mean_T wℓ и Йенсена.
Запуск из корня: python3 -W ignore docs/otchety/gl3v/T4/C8/inv/i3_walk.py H [V0,V1,...]"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import i0_load as L0  # noqa: E402
from models_v2.gl3v.t4c7 import lin as LN, s_op as S, walk as W  # noqa: E402
from models_v2.gl3v.t4c8 import anc2 as A2, run_steps as ST  # noqa: E402

H = int(sys.argv[1])
VARS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["V0", "V1", "V2", "V3", "V4"]
u = L0.unit(H)
c = L0.ctx(u)
col, s = u["col"], u["series"]
NAME, core, ell, POOL = {22: ("P22", col["ll"], 0.5 * (col["lx"] - col["ll"]), "M22"),
                         1: ("HH", col["lb0"], col.get("llin", col["lb0"]) - col["lb0"], "HH½"),
                         5: ("ANC-L", col["lf0"], col["ll"] - col["lf0"], "P5½")}[H]
saved = np.asarray(s[NAME], float)
ORIG_LN_A, ORIG_LIN, ORIG_TOL = W._ln_a, W.LinDesign, W.LEVEL_TOL


class LinNoA(LN.LinDesign):
    """LinDesign без свободных членов бумаг: границы a_i = (0, 0)."""
    def fit(self, rows, lam, maxiter=500):
        tks, idx = np.unique(rows.tk, return_inverse=True)
        std = LN.std_stats(rows.X, rows.tk)
        Xs = LN.std_apply(std, rows.X, rows.tk)
        cm = LN.ticker_cm(rows)
        lnm, lk = LN.row_stats(cm, rows.tk)
        nt, k = len(tks), rows.X.shape[1]
        bnd = [(0.0, 0.0)] * nt + [(0.0, 1.0)] + [(None, None)] * k
        res = minimize(LN.loss_grad, np.zeros(nt + 1 + k), args=(nt, idx, rows.ell, Xs, rows.base_ln, np.log(rows.y), lnm, lk, lam), jac=True,
                       method="L-BFGS-B", bounds=bnd, options=dict(maxiter=maxiter, ftol=1e-10))
        return LN.LinParams(tks, res.x[:nt], float(res.x[nt]), res.x[nt + 1:], std, cm, ok=bool(res.success))


def _w(par):
    return 0.0 if par.zero else par.w


def ln_a_v1(des, par, rT, rR, tT=None, tR=None):
    hT = des.h(par, rT)
    return des.h(par, rR), hT, S.fit_s(hT, rT.tk)


def ln_a_v2(des, par, rT, rR, tT=None, tR=None):
    hT = des.h(par, rT)
    return _w(par) * rR.ell, hT, S.fit_s(hT, rT.tk)


def ln_a_v4(des, par, rT, rR, tT=None, tR=None):
    hT = des.h(par, rT)
    gT, gR = _w(par) * rT.ell, _w(par) * rR.ell
    out = np.empty(len(gR))
    for t in np.unique(rR.tk):
        kT, kR = rT.tk == t, rR.tk == t
        out[kR] = np.clip(gR[kR], gT[kT].min(), gT[kT].max())
    return out, hT, S.fit_s(hT, rT.tk)


PATCH = {"V0": (ORIG_LN_A, ORIG_LIN, ORIG_TOL), "V1": (ln_a_v1, ORIG_LIN, np.inf), "V2": (ln_a_v2, ORIG_LIN, np.inf),
         "V3": (ln_a_v2, LinNoA, np.inf), "V4": (ln_a_v4, ORIG_LIN, np.inf)}

base = L0.m17(c, core)
print(f"h{H} {NAME}: М17 core {base:.6f}; записанный {NAME} {L0.m17(c, saved):.6f}; {POOL} {L0.m17(c, np.asarray(s[POOL], float)):.6f}")
for v in VARS:
    W._ln_a, W.LinDesign, W.LEVEL_TOL = PATCH[v]
    t0 = time.time()
    try:
        lnf, rf, _ = ST.anchor(c, core, ell)
    finally:
        W._ln_a, W.LinDesign, W.LEVEL_TOL = ORIG_LN_A, ORIG_LIN, ORIG_TOL
    act = rf[rf.active]
    th0 = sum(json.loads(p) is None for p in act.point)
    ws = [json.loads(p)["w"] for p, q in zip(act.params, act.point) if json.loads(q) is not None]
    extra = f"; max |Δ| к записанному {np.abs(lnf - saved).max():.3e}" if v == "V0" else ""
    print(f"  {v}: М17 {L0.m17(c, lnf):.6f} ({100 * (L0.m17(c, lnf) / base - 1):+.2f} % к core); активных месяцев {len(act)}, θ = 0 в {th0};"
          f" w: среднее {np.mean(ws) if ws else float('nan'):.3f}, доля w = 1 {np.mean(np.isclose(ws, 1.0)) if ws else float('nan'):.2f}{extra}  [{time.time() - t0:.0f} с]")

# гипотеза 7: w при обычной QLIKE на пуле месяца (без ρ_κ, без выбора) против w RFit; разложение уровня S
rfs = u["rfit"][NAME]
refit = W.refit_dates(c["d"])
dif, lvl_mean, lvl_jen = [], [], []
for (D, (_, r)) in zip(refit, rfs.iterrows()):
    if not r["active"] or json.loads(r["point"]) is None:
        continue
    P = W.closed(c["tp"], D)
    rows = A2.anchor_rows(c["tk"][P], c["d"][P], c["tp"][P], c["y"][P], core[P], ell[P])
    tks, idx = np.unique(rows.tk, return_inverse=True)
    nt = len(tks)
    z = np.zeros(len(idx))
    res = minimize(LN.loss_grad, np.zeros(nt + 1), args=(nt, idx, rows.ell, np.zeros((len(idx), 0)), rows.base_ln, np.log(rows.y), z, z + 50.0, 0.0),
                   jac=True, method="L-BFGS-B", bounds=[(None, None)] * nt + [(0.0, 1.0)], options=dict(maxiter=500, ftol=1e-10))
    w_rf = json.loads(r["params"])["w"]
    dif.append((float(res.x[nt]), w_rf))
    for t in np.unique(rows.tk):
        g = w_rf * rows.ell[rows.tk == t]
        lvl_mean.append(g.mean())
        lvl_jen.append(S.fit_s(g, np.zeros(len(g))).lme[0] - g.mean())
dif = np.array(dif)
print(f"  гипотеза 7: w (обычная QLIKE) − w (ρ_κ, RFit): среднее {np.mean(dif[:, 0] - dif[:, 1]):+.3f}, max |Δ| {np.abs(dif[:, 0] - dif[:, 1]).max():.3f}; "
      f"доля w = 1 при обычной QLIKE {np.mean(np.isclose(dif[:, 0], 1.0)):.2f}")
print(f"  уровень S, ln mean_T e^(wℓ) по (месяц, бумага): mean_T wℓ {np.mean(lvl_mean):+.4f}, Йенсен {np.mean(lvl_jen):+.4f}")
