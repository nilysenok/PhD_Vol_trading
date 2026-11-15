"""S-RR-EVAL (`S_RR_SPEC.md` разд. 5.5): изменение прогноза и индекс компенсации — правило `AC_DIAG.md`, раздел «Правило», БЕЗ изменений (пороги 0,50 и 0,415 объявлены там до расчёта). Чистые функции по массивам; ничего не пишут.
Для пары (ряд, база): x_t = ln(F_ряд/F_база), d_t = ℓ(ряд) − ℓ(база), Q = mean ℓ(база) на D_M; p1 = доля АКТИВНЫХ дат с |x_t| > 1 %; S = 100·mean|d_t|/Q; κ = |Σ d_t|/Σ|d_t|; Δ = 100·mean d_t/Q; Nz = 100·½·mean(RV/F_база·x_t²)/Q.
Формулировка механически: (1) p1 < 0,50 и S < 0,415 — «алгоритмы почти не меняют прогноз»; (2) иначе κ < 0,50 — «прогнозы меняются, но выигрыши и проигрыши компенсируются» (Δ ≤ ½·Nz — «изменения не как случайный шум…», иначе «…как случайный шум того же размера»);
(3) иначе — «прогнозы меняются однонаправленно» (лучше при Δ < 0, хуже при Δ ≥ 0); при p1 < 0,50 и S ≥ 0,415 — пометка «изменения редкие, но крупные». Плюс: доля месяцев с изменённым λ*, с. о. Δθ по месяцам.
API: `PAIRS`, `P1_THR`, `S_THR`, `contrast(rv, Fh, Fb, act) -> dict`, `formulate(c) -> str`, `months(fh, fb, names) -> dict`, `change(rv, d, F, frames, act) -> DataFrame(pair, key, value, text)`, `texts(df) -> {пара: формулировка}`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import rr_eval_cfg as C

PAIRS = (("S-RRK", "S-RRKl"), ("S-RRK", "S-RCK"), ("S-RRKl", "S-RCK"), ("S-RRD", "S-RCD"))
P1_THR, S_THR, K_THR, SMALL = 0.50, C.THR["У1-S"], 0.50, 0.01


def ell(rv, F) -> np.ndarray:
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def contrast(rv, Fh, Fb, act) -> dict:
    rv, Fh, Fb, act = (np.asarray(a) for a in (rv, Fh, Fb, act))
    x, d = np.log(Fh / Fb), ell(rv, Fh) - ell(rv, Fb)
    q, ad = float(ell(rv, Fb).mean()), float(np.abs(d).sum())
    if not q > 0:
        raise ValueError("QLIKE базы ≤ 0: контраст не определён")
    return dict(p1=float((np.abs(x[act.astype(bool)]) > SMALL).mean()), S=100.0 * float(np.abs(d).mean()) / q, kappa=abs(float(d.sum())) / ad if ad > 0 else float("nan"),
                delta=100.0 * float(d.mean()) / q, nz=100.0 * 0.5 * float(np.mean(rv / Fb * x ** 2)) / q)


def formulate(c: dict) -> str:
    if c["p1"] < P1_THR and c["S"] < S_THR:
        return "алгоритмы почти не меняют прогноз"
    rare = " (изменения редкие, но крупные)" if c["p1"] < P1_THR else ""
    if c["kappa"] < K_THR:
        tail = "изменения не как случайный шум: направленная часть гасит цену разброса" if c["delta"] <= 0.5 * c["nz"] else "изменения ведут себя как случайный шум того же размера"
        return "прогнозы меняются, но выигрыши и проигрыши компенсируются; %s%s" % (tail, rare)
    return "прогнозы меняются однонаправленно (%s)%s" % ("лучше" if c["delta"] < 0 else "хуже", rare)


def months(fh: pd.DataFrame, fb: pd.DataFrame, names: list) -> dict:
    """Доля месяцев (по refit_R активных дат) с изменённым λ* и с. о. Δθ по месяцам (ddof = 0), по колонкам θ."""
    act = fh["active"].to_numpy(bool) & fb["active"].to_numpy(bool)
    first = pd.Series(np.arange(len(fh)))[act].groupby(pd.DatetimeIndex(fh["refit_R"])[act]).first().to_numpy()
    lh, lb = fh["lam"].to_numpy(float)[first], fb["lam"].to_numpy(float)[first]
    out = {"n_months": float(len(first)), "share_lam_changed": float((lh != lb).mean()) if len(first) else float("nan")}
    for n in names:
        out["sd_dtheta_" + n] = float(np.std(fh[n].to_numpy(float)[first] - fb[n].to_numpy(float)[first])) if len(first) else float("nan")
    return out


def change(rv, d, F: dict, frames: dict, act) -> pd.DataFrame:
    rows = []
    for h, b in PAIRS:
        c = contrast(rv, F[h], F[b], act)
        txt = formulate(c)
        rows += [dict(pair="%s|%s" % (h, b), key=k, value=v, text="") for k, v in c.items()]
        rows.append(dict(pair="%s|%s" % (h, b), key="formulation", value=float("nan"), text=txt))
        rows += [dict(pair="%s|%s" % (h, b), key=k, value=v, text="") for k, v in months(frames[h], frames[b], C.theta_names(h)).items()]
    return pd.DataFrame(rows)


def texts(df: pd.DataFrame) -> dict:
    return {r["pair"]: r["text"] for _, r in df[df["key"] == "formulation"].iterrows()}
