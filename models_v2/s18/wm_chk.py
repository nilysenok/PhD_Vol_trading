"""W3-M: проверки до расчёта (карточка `docs/otchety/harj_struct/W3/M/CARD.md`, разд. «Проверки до счёта»). Только чтение: ничего не пишет.
Реальная RV D_M не читается: на время проверок `wm_amp.load_rv` подменён «бомбой» (возврат исходной функции — в finally); реальные — только d, t_plus, F двух сохранённых рядов.
- nest: a = 0 ⇒ F = F₀ побитно; a = 1 ⇒ F = F₁ (≤ 1e-12 отн.); тождество плана W3 при a = ½: F = exp(½ ln F₀ + ½ ln F₁) (≤ 1e-12 отн.); при δ = 0 (все d < 2020-08-03) F = F₀ побитно.
- syn: известный ответ — RV = F₀·e^{a*δ}·Z, ln Z ~ N(−s²/2, s²): |â − a*| < 0,03 при a* ∈ {0,2; 0,5; 0,8}; â = минимум средней `metrics.qlike` (scipy, xatol 1e-12) до 1e-6;
  чистая поправка (a* = 1) ⇒ A_HI, поправка-шум (a* = 0) ⇒ A_LO; g(a) возрастает на сетке.
- pit: реальные даты и F, синтетическая RV; порча RV пар t⁺ > D₀ (×7,3) и F₀, F₁ дней d > D₀ не меняет a месяцев с D ≤ D₀ и F дней d ≤ D₀ побитно и меняет a после D₀; мутанты «закрыто + 1» (t⁺ ≤ следующий t⁺ после D) и «пул по всем датам» ловятся.
- bound: a ∈ [A_LO, A_HI] ⊂ (0; 1) на всех датах; a = A0 ровно там, где n_pool < N_MIN; печать первой переоценки с n_pool ≥ N_MIN и числа переоценок с A0 (только даты).
- iden: F > 0 и конечен; тождество ln F = (1 − a) ln F₀ + a ln F₁ по строкам (≤ 1e-12 отн.) на выходе `series` с синтетической RV.
- guard: до регистрации `wm_amp.guard` отказывает, в `data/regen/harj_struct/W3/M` файлов нет.
- ro: sha256 rck, rcd, W1-A1, реестра и контрольной точки до и после всех проверок.
Запуск: python3 -W ignore -m models_v2.s18.wm_chk --all | nest | syn | pit | bound | iden | guard"""
from __future__ import annotations

import hashlib
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from models_v2 import metrics as MT
from models_v2.s13.v6_1_wf import closed_rows
from models_v2.s18 import w1_reg as WR
from models_v2.s18 import wm_amp as WM

TOL = 1e-12
ARCH = [WM.P0, WM.P1, WM.H / "RD/rcd.parquet", WR.CKPT, WR.TRIALS]
SEED, S_Z, A_SYN = 20261116, 0.5, 0.6
D0S = ("2021-11-01", "2023-03-01", "2025-06-02")


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "-"


def _rel(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, float) / np.asarray(b, float) - 1.0)))


def _bomb():
    raise RuntimeError("реальная RV D_M в проверках до регистрации не читается")


def syn_rv(fr: pd.DataFrame, a_true: float = A_SYN, seed: int = SEED) -> np.ndarray:
    """Синтетическая RV на реальных датах: F₀·e^{a*δ}·Z, E Z = 1 (реальная RV не читается)."""
    rng = np.random.default_rng(seed)
    f0, dl = fr["F0"].to_numpy(float), np.log(fr["F1"].to_numpy(float)) - np.log(fr["F0"].to_numpy(float))
    return f0 * np.exp(a_true * dl) * np.exp(S_Z * rng.standard_normal(len(f0)) - 0.5 * S_Z ** 2)


def nest(fr) -> list:
    f0, f1 = fr["F0"].to_numpy(float), fr["F1"].to_numpy(float)
    bad = [] if np.array_equal(WM.forecast(f0, f1, 0.0), f0) else ["a = 0: F ≠ F₀ побитно"]
    r1 = _rel(WM.forecast(f0, f1, 1.0), f1)
    rh = _rel(WM.forecast(f0, f1, 0.5), np.exp(0.5 * np.log(f0) + 0.5 * np.log(f1)))
    pre = np.asarray(pd.DatetimeIndex(fr["d"]) < pd.Timestamp("2020-08-03"))
    bad += ["a = 1: max отн. %.3g > 1e-12" % r1] * (r1 > TOL) + ["a = ½: тождество, max отн. %.3g" % rh] * (rh > TOL)
    bad += [] if np.array_equal(WM.forecast(f0[pre], f1[pre], 0.37), f0[pre]) else ["δ = 0 до 2020-08-03: F ≠ F₀ побитно"]
    print("nest: a=1 max отн. %.2e; a=½ тождество %.2e; дат с δ = 0 до 2020-08-03: %d" % (r1, rh, int(pre.sum())))
    return bad


def _syn_case(a_true: float, n: int, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    f0, dl = np.exp(0.5 * rng.standard_normal(n)), 0.07 * rng.standard_normal(n)
    rv = f0 * np.exp(a_true * dl) * np.exp(S_Z * rng.standard_normal(n) - 0.5 * S_Z ** 2)
    return f0, dl, rv


def syn() -> list:
    bad = []
    for k, a_true in enumerate((0.2, 0.5, 0.8)):
        f0, dl, rv = _syn_case(a_true, 1_000_000, SEED + k)
        ah = WM.fit_a(rv / f0, dl)
        bad += ["a* = %.1f: â = %.4f" % (a_true, ah)] * (abs(ah - a_true) >= 0.03)
        m = 200_000
        obj = lambda a: float(MT.qlike(rv[:m], f0[:m] * np.exp(a * dl[:m])).mean())
        ref = minimize_scalar(obj, bounds=(WM.A_LO, WM.A_HI), method="bounded", options=dict(xatol=1e-12)).x
        ah_m = WM.fit_a(rv[:m] / f0[:m], dl[:m])
        bad += ["a* = %.1f: бисекция %.8f ≠ минимуму qlike %.8f" % (a_true, ah_m, ref)] * (abs(ah_m - ref) > 1e-6)
        g = [WM.grad(a, rv[:m] / f0[:m], dl[:m]) for a in np.linspace(WM.A_LO, WM.A_HI, 91)]
        bad += ["g(a) не возрастает (a* = %.1f)" % a_true] * (not np.all(np.diff(g) > 0))
        print("syn: a* %.1f → â %.4f; на 2e5: бисекция %.8f, qlike-минимум %.8f" % (a_true, ah, ah_m, ref))
    for a_true, want in ((1.0, WM.A_HI), (0.0, WM.A_LO)):
        f0, dl, rv = _syn_case(a_true, 1_000_000, SEED + 10 + int(a_true))
        ah = WM.fit_a(rv / f0, dl)
        bad += ["a* = %.0f: â = %.4f ≠ %.2f" % (a_true, ah, want)] * (ah != want)
        print("syn: a* %.0f → â %.4f (ожидается граница %.2f)" % (a_true, ah, want))
    return bad


def _closed_plus_one(tp, D):
    t = np.asarray(tp, "datetime64[ns]")
    nxt = t[t > np.datetime64(D)]
    return closed_rows(tp, nxt.min() if len(nxt) else D)


def _closed_all(tp, D):
    return np.arange(len(tp))


def pit(fr) -> list:
    bad, rv = [], syn_rv(fr)
    tp, d = fr["t_plus"].to_numpy("datetime64[ns]"), pd.DatetimeIndex(fr["d"])
    dl = np.log(fr["F1"].to_numpy(float)) - np.log(fr["F0"].to_numpy(float))
    for s in D0S:
        D0 = pd.Timestamp(s)
        if D0 not in set(d):
            return ["D₀ %s — не торговый день окна" % s]
        rv2, fr2, late = rv.copy(), fr.copy(), np.asarray(d > D0)
        rv2[tp > np.datetime64(D0)] *= 7.3
        fr2.loc[late, "F1"] *= np.exp(0.1)
        fr2.loc[late, "F0"] *= np.exp(-0.05)
        w, w2 = WM.walk(fr, rv), WM.walk(fr2, rv2)
        old = np.asarray(pd.DatetimeIndex(w["refit_D"]) <= D0)
        F, F2 = WM.forecast(fr["F0"], fr["F1"], w["a"]), WM.forecast(fr2["F0"], fr2["F1"], w2["a"])
        bad += ["D₀ %s: a месяцев ≤ D₀ или F дней d ≤ D₀ изменились" % s] * (not (np.array_equal(w["a"][old], w2["a"][old]) and np.array_equal(F[~late], F2[~late])))
        bad += ["D₀ %s: порча не меняет a после D₀ (проверка слепая)" % s] * np.array_equal(w["a"][~old], w2["a"][~old])
        k = int(np.flatnonzero(tp > np.datetime64(D0))[0])
        if dl[k] == 0:
            bad.append("D₀ %s: у пары t⁺ = %s δ = 0 — мутант неразличим" % (s, pd.Timestamp(tp[k]).date()))
        i0 = int(np.flatnonzero(d == D0)[0])
        cut = {}
        for nm, cl in (("закрыто + 1", _closed_plus_one), ("пул по всем датам", _closed_all)):
            m1, m2 = WM.walk(fr, rv, closed=cl), WM.walk(fr2, rv2, closed=cl)
            cut[nm] = not (np.array_equal(m1["a"][old], m2["a"][old]))
            bad += ["D₀ %s: мутант «%s» не пойман" % (s, nm)] * (not cut[nm])
        print("pit: D₀ %s: a_D₀ %.6f, честный путь не меняется; мутанты пойманы %s; a мутанта «закрыто + 1» на D₀ %.6f → %.6f"
              % (s, w["a"][i0], cut, WM.walk(fr, rv, closed=_closed_plus_one)["a"][i0], WM.walk(fr2, rv2, closed=_closed_plus_one)["a"][i0]))
    return bad


def bound(fr) -> list:
    w = WM.walk(fr, syn_rv(fr))
    a, npool, ref = w["a"], w["n_pool"], pd.DatetimeIndex(w["refit_D"])
    bad = ["a вне [%.2f; %.2f] или NaN" % (WM.A_LO, WM.A_HI)] * (not (np.isfinite(a).all() and a.min() >= WM.A_LO and a.max() <= WM.A_HI and 0 < WM.A_LO < WM.A_HI < 1))
    low = npool < WM.N_MIN
    bad += ["a ≠ A0 при n_pool < N_MIN или a = A0 ровно при n_pool ≥ N_MIN"] * (not (np.all(a[low] == WM.A0) and np.all(a[~low] != WM.A0)))
    act = ref >= pd.Timestamp("2020-08-03")
    print("bound: переоценок %d, с δ ≠ 0 в окне (с 2020-08) %d, из них с A0 %d; первая переоценка с n_pool ≥ %d: %s (n_pool %d); a синтетики [%.4f; %.4f]"
          % (len(set(ref)), len(set(ref[act])), len(set(ref[act & low])), WM.N_MIN, ref[~low][0].date(), int(npool[~low][0]), a.min(), a.max()))
    return bad


def iden(fr) -> list:
    df = WM.series(fr, syn_rv(fr))
    F, a, f0, f1 = (df[c].to_numpy(float) for c in ("F", "a", "F0", "F1"))
    r = _rel(F, np.exp((1 - a) * np.log(f0) + a * np.log(f1)))
    bad = ["F ≤ 0 или не конечен"] * (not (np.isfinite(F).all() and (F > 0).all())) + ["тождество: max отн. %.3g" % r] * (r > TOL)
    bad += ["d, t_plus выхода ≠ входу"] * (not (np.array_equal(df["d"].to_numpy(), fr["d"].to_numpy()) and np.array_equal(df["t_plus"].to_numpy(), fr["t_plus"].to_numpy())))
    print("iden: строк %d, тождество max отн. %.2e, F min %.4g" % (len(df), r, F.min()))
    return bad


def guard_chk() -> list:
    try:
        WM.guard(write=False)
        reg = True
    except SystemExit as e:
        reg, msg = False, str(e)
    files = sorted(p.name for p in WM.OUT.rglob("*") if p.is_file()) if WM.OUT.exists() else []
    print("guard: строка в реестре — %s; %s; файлов в W3/M: %d" % (reg, "запуск разрешён" if reg else "отказ: " + msg, len(files)))
    return [] if reg else (["до регистрации в W3/M есть файлы %s" % files] if files else [])


CHECKS = ("nest", "syn", "pit", "bound", "iden", "guard")


def main(argv) -> int:
    names = list(CHECKS) if "--all" in argv else [a for a in argv if a in CHECKS]
    if not names:
        print("укажите --all или проверки из %s" % (CHECKS,))
        return 2
    before, orig, bad = [_sha(p) for p in ARCH], WM.load_rv, {}
    WM.load_rv = _bomb
    try:
        fr = WM.load_f()
        fn = dict(nest=lambda: nest(fr), syn=syn, pit=lambda: pit(fr), bound=lambda: bound(fr), iden=lambda: iden(fr), guard=guard_chk)
        for nm in names:
            bad[nm] = fn[nm]()
            print("%s %s" % (nm, "ok" if not bad[nm] else "FAIL: " + "; ".join(bad[nm])), flush=True)
    finally:
        WM.load_rv = orig
    ro = [str(p.name) for p, a in zip(ARCH, before) if _sha(p) != a]
    print("ro %s" % ("ok" if not ro else "FAIL: изменены " + ", ".join(ro)))
    ok = not ro and not any(bad.values())
    print("wm_chk: %s" % ("ok" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
