"""Дополнение диагностики В4-H22R2: ансамбли против ряда S4 (S3 → потолок → календарь) и контроль «ансамбль — это только сдвиг уровня». Только dev.

Таблица R9_k_s4: кандидат = (ряд до слоёв) → срез → пол → потолок → календарь; база — S4 и S3. Контроль уровня: вместо второго члена ансамбля — F3,
сдвинутый на среднее прошлых дат ln(ансамбль / F3) (только прогнозы дат < d, без цели): та же «страховка уровня» без информации второго ряда.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r2_dop as DP
import r2_lib as L
import r2_ryady as RY

M = L.M


def level_ctrl(D: pd.DataFrame, pre: np.ndarray) -> np.ndarray:
    """F3 · exp(среднее по прошлым датам (строго раньше d) от среднего по бумагам ln(pre / F3)); до 22 прошлых дат — F3."""
    g = pd.Series(np.log(pre / D["f"].to_numpy())).groupby(D["date"].to_numpy()).mean().sort_index()
    c = g.expanding().mean().shift(1).where(np.arange(len(g)) >= 22, 0.0)
    return D["f"].to_numpy() * np.exp(D["date"].map(c).to_numpy())


def t_s4(D: pd.DataFrame, C, X: pd.DataFrame) -> pd.DataFrame:
    coef = DP.cal_coef(D, X)

    def s4v(v):
        D["_b"] = v
        D["_c"] = DP.h_cap(D, C, "_b")[0]
        return DP.h_cal(D, C, "_c", coef)[0]
    D["s4"] = s4v(D["s3"].to_numpy())
    for s in M.SEEDS:
        D[f"s4_{s}"] = s4v(D[f"s3_{s}"].to_numpy())
    f = D["f"].to_numpy()
    noes = {s: D[f"s{s}"].to_numpy() for s in M.SEEDS}
    R = [L.row2(C, "S4: S3 → потолок → календарь", D["s4"].to_numpy(), "PIT", bases=("s4", "s3"))]
    cand = []
    mon = DP.seed_files("T3c11.M22", D)
    for w in (0.25, 0.5):
        cand.append((f"ансамбль F3^{1 - w} × MON^{w}", RY.gmix(f, D["mon"].to_numpy(), w), {s: RY.gmix(noes[s], mon[s], w) for s in M.SEEDS}, RY.NOTE_MON + "; "))
    for i in ("T3c11.EQ22", "T3c11.Q22", "T3c11.E22"):
        sf = DP.seed_files(i, D)
        cand.append((f"(F3 × {i})^½", np.sqrt(f * np.exp(np.mean([np.log(v) for v in sf.values()], axis=0))), {s: np.sqrt(noes[s] * sf[s]) for s in M.SEEDS}, ""))
    for name, pre, ps, note in cand:
        v = s4v(L.layers(C, D, pre))
        sd = " / ".join(f"{C.row('', s4v(L.layers(C, D, ps[s])), '', base=f's4_{s}')['эффект_%']:+.2f}" for s in M.SEEDS)
        r = L.row2(C, f"{name} → срез → пол → потолок → календарь", v, "PIT", note=note + f"по зёрнам к S4 зерна {sd}", bases=("s4", "s3"))
        R.append(r)
        vc = s4v(L.layers(C, D, level_ctrl(D, pre)))
        rc = L.row2(C, f"контроль уровня для «{name}»: F3 со сдвигом уровня ансамбля → те же слои", vc, "PIT контроль", bases=("s4", "s3"))
        rc["примечание"] = f"средний сдвиг ln {float(np.log(level_ctrl(D, pre) / f).mean()):+.3f}; доля эффекта ансамбля к S4, которую даёт один сдвиг уровня: {rc['к_F3_%'] / r['к_F3_%']:.2f}"
        R.append(rc)
    T = pd.DataFrame(R)
    return T.rename(columns={c: c.replace("к_F3", "к_S4") for c in T.columns})


def build(D, C, X) -> dict:
    return {"R9_k_s4.csv": t_s4(D, C, X)}
