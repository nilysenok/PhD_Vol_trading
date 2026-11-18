"""W12-CL, проверки до фиксации (`CARD.md` разд. 7–8; `GATES.md`). Синтетика — `wcl_model` (миры генерируются последовательно; реальная RV прогнозов не питает).
Seeds (`SEEDS.md`): разработка 83010–83019 (RG, восстановление), 83020 (HARQ-мир), 83040 (Монте-Карло), 83050–83052 (PIT, ранние даты, время), 83060 (check). Не 83001, 83002, 83101 (заняты W7).
Запуск: python3 -W ignore -m models_v2.s18.wcl_chk --pre   (сверка входов с реальными данными — `wcl_walk --inputs`; `--check` — `wcl_walk --check`)"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wcl_model as M  # noqa: E402
from models_v2.s18 import wcl_walk as W  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402

SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w12/cl")
TH, BQ = M.TH, M.BQ
TOL = dict(rg_par=0.12, rg_f=0.10, harq_bdq=0.03, harq_f=0.05, mc=5.0, ols=1e-9)   # допуски до прогона (`GATES.md`)


def g_ols() -> tuple:
    rng = np.random.default_rng(83010)
    X = np.column_stack([np.ones(500), rng.standard_normal((500, 5))])
    b = np.array([0.3, 0.5, -0.2, 0.1, 0.0, 0.7])
    b0, s0 = M.ols(X, X @ b)
    y = X @ b + 0.4 * rng.standard_normal(500)
    b1, s1 = M.ols(X, y)
    ref = np.linalg.solve(X.T @ X, X.T @ y)
    e = y - X @ ref
    ok = np.abs(b0 - b).max() < TOL["ols"] and s0 < 1e-18 and np.abs(b1 - ref).max() < TOL["ols"] and abs(s1 - e @ e / 494) < 1e-12
    ok &= abs(M.harq_pred(X[:1], b, 0.2)[0] - np.exp(X[0] @ b + 0.1)) < 1e-12
    return "G1 МНК HARQ: известный ответ (без шума %.1e, с шумом против решения нормальных уравнений %.1e), прогноз exp(f + s²/2): %s" % (np.abs(b0 - b).max(), np.abs(b1 - ref).max(), ok), bool(ok)


def g_rg_rec() -> tuple:
    err, ferr, bad = [], [], 0
    pi = lambda p: p[1] + p[4] * p[2]       # noqa: E731
    for sd in range(83010, 83020):
        r, lx, lh = M.world_rg(np.random.default_rng(sd), 3200)
        rs = np.zeros(3200, bool)
        fit = M.fit_rg(r, lx, rs)
        th = fit["th"]
        err.append([abs(th[i] - TH[i]) for i in (1, 2, 4, 5, 6)] + [abs(np.exp(th[7]) - np.exp(TH[7])), abs(pi(th) - pi(TH))])
        fh, ft = M.rg_forecast(th, M.filt(lx, rs, th, fit["h0"]), lx), M.rg_forecast(TH, lh, lx)
        ferr.append(np.median(np.abs(np.log(fh[200:] / ft[200:]))))
        bad += not fit["ok"]
    mx, fm = np.max(err, 0), max(ferr)
    ok = bool(mx[:5].max() < TOL["rg_par"] and mx[5] < 0.05 and fm < TOL["rg_f"])
    return "G2 RG восстановление (10 миров по 3200): max |Δ| β γ φ τ1 τ2 σ_u² π = %s; прогноз: max медианы |ln F̂/F_true| = %.4f; не сошёлся %d: %s" % (np.round(mx, 3), fm, bad, ok), ok


def g_mc() -> tuple:
    rng, out, ok = np.random.default_rng(83040), [], True
    for k, (th, lhn) in enumerate([(TH.copy(), 0.7), (np.array([0, 0.5, 0.4, 0.1, 0.9, -0.3, 0.15, np.log(0.25)]), 0.7), (np.array([0, 0.5, 0.4, -0.2, 1.1, 0.2, -0.20, np.log(0.10)]), -0.4)]):
        z, u = rng.standard_normal(4_000_000), rng.standard_normal(4_000_000) * np.exp(th[7] / 2)
        x = np.exp(th[3] + th[4] * lhn + th[5] * z + th[6] * (z * z - 1) + u)
        m, se, f = x.mean(), x.std() / 2000.0, float(M.rg_f_formula(th, lhn))
        out.append("мир %d: MC %.5f ± %.5f, формула %.5f (z = %.2f)" % (k, m, se, f, (f - m) / se))
        ok &= abs(f - m) < TOL["mc"] * se and abs(f * np.exp(th[6]) - m) > TOL["mc"] * se and abs(f * np.exp(-0.5 * np.exp(th[7])) - m) > TOL["mc"] * se    # мутанты: без −τ2, без σ_u²/2
    return "G3 RG: E[x_{t+1}] формулой = Монте-Карло (4e6): %s; мутанты без −τ2 и без σ_u²/2 пойманы: %s" % ("; ".join(out), ok), bool(ok)


def g_harq_rec() -> tuple:
    fr, s = M.calendar()
    rv, rq, j = M.world_harq(np.random.default_rng(83020), len(s))
    day = M.table(s, rv, rq, j, np.zeros(len(s)))
    df = W.walk(day, fr.assign(rv=1.0), "harq")
    pos, lq = np.searchsorted(s, pd.DatetimeIndex(fr["d"])), 0.5 * np.log(rq)
    ft = np.exp(BQ[0] + (BQ[1] + BQ[2] * lq[pos]) * np.log(rv[pos]) + BQ[3] * np.log(day["rvw"][pos]) + BQ[4] * np.log(day["rvm"][pos]) + BQ[5] * np.log1p(day["j"][pos]) + 0.5 * 0.35 ** 2)
    a = df["active"].to_numpy()
    fe, bq = float(np.median(np.abs(np.log(df["F"].to_numpy()[a][-500:] / ft[a][-500:])))), float(df["diag"].iloc[-1])
    ok = abs(bq - BQ[2]) < TOL["harq_bdq"] and fe < TOL["harq_f"] and (~a).sum() == 21     # 21 = первые сессии синтетического сегмента после остановки 2022: окно 22 дней не определено → fallback
    return "G4 HARQ-мир: b_dQ последнего месяца %.4f (истина %.2f); медиана |ln F̂/F_true| последние 500 дат %.4f; fallback %d из %d (ожидается 21: окна после остановки): %s" % (bq, BQ[2], fe, (~a).sum(), len(a), ok), bool(ok)


def g_pit() -> tuple:
    res, ok = [], True
    for var in W.VARS:
        day, fr = M.joint(83050)
        base = W.walk(day, fr, var)
        ms = W.month_starts(fr["d"])
        for ds in (pd.Timestamp("2021-06-08"), pd.Timestamp(fr["d"].iloc[ms[72]])):        # середина месяца; первый день месяца (= D)
            alt = W.walk(*M.joint(83050, after=ds), var)
            m = pd.DatetimeIndex(fr["d"]) <= ds
            same = base["F"].to_numpy()[m].tobytes() == alt["F"].to_numpy()[m].tobytes()
            res.append("%s d*=%s: %s" % (var, str(ds)[:10], same))
            ok &= same
        ch = (W.walk(*M.joint(83050, one="2019-05-15"), var)["F"].to_numpy() != base["F"].to_numpy()).any()
        res.append("%s пара пула меняет прогноз: %s" % (var, bool(ch)))
        ok &= bool(ch)
        try:
            W.walk(day, fr, var, lead=1)
            ok, res = False, res + ["%s «закрыто + 1» НЕ отказан" % var]
        except SystemExit:
            res.append("%s «закрыто + 1» отказан" % var)
    return "G5 PIT боевого пути (порча сессий > d*): %s: %s" % ("; ".join(res), ok), bool(ok)


def g_early() -> tuple:
    res, ok = [], True
    for var in W.VARS:
        day, fr = M.joint(83051, start="2017-06-01")
        df = W.walk(day, fr, var)
        a, fb = df["active"].to_numpy(), df["F_fb"].to_numpy()
        first = int(np.argmax(a))
        same = df["F"].to_numpy()[~a].tobytes() == fb[~a].tobytes()
        sess = np.searchsorted(day["date"], df["d"].to_numpy("datetime64[ns]"), side="right")
        npl_ok = bool((df["n_pool"].to_numpy() <= sess).all())
        fin = bool(np.isfinite(df["F"]).all() and (df["F"] > 0).all() and len(df) == WFD.N_D)
        res.append("%s: fallback %d дат (до %s), активно %d, F = S-RCK побитно на fallback %s, пул ≤ сессий ≤ D %s, F > 0 конечен %s" % (var, (~a).sum(), str(df["d"].iloc[first])[:10], a.sum(), same, npl_ok, fin))
        ok &= bool(same and npl_ok and fin and 0 < first < len(df) and a[first:].mean() > 0.95)
    return "G6 ранние даты (история с 2017-06): %s: %s" % ("; ".join(res), ok), bool(ok)


def g_refuse() -> tuple:
    res, ok = [], True
    reg = any(v in set(REG._read(REG.TRIALS)["id"]) for v in W.VARS.values())
    bomb = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("прочитаны данные до отказа"))    # noqa: E731
    tmp = SCR / "refuse"                                    # копия в scratchpad: реестр-пустышка, реестр с id, каталог выходов; атрибуты чужих модулей не подменяются
    (SCR / "refuse" / "empty.csv").write_text("id\n")
    (SCR / "refuse" / "reg.csv").write_text("id\n%s\n" % W.VARS["harq"])
    (SCR / "refuse" / "out").mkdir(parents=True, exist_ok=True)
    (SCR / "refuse" / "out" / (W.VARS["harq"] + ".parquet")).write_bytes(b"x")
    for case, trials, word in (("реестр", tmp / "empty.csv", "реестр"), ("повтор", tmp / "reg.csv", "повторная запись")):
        try:
            W.run("harq", out=tmp / "out", trials=trials, load=bomb)
            ok, res = False, res + [case + ": НЕ отказано"]
        except SystemExit as e:
            res.append("%s: отказ «%s»" % (case, str(e)[:48]))
            ok &= word in str(e)
    ok &= [p.name for p in (tmp / "out").glob("*")] == [W.VARS["harq"] + ".parquet"]
    if not reg:
        ls = lambda: sorted(p.name for p in W.OUT.glob("*")) if W.OUT.exists() else []    # noqa: E731
        before = ls()
        try:
            W.run("rg")
            ok = False
        except SystemExit as e:
            ok &= "реестр" in str(e)
        ok &= before == ls()
        res.append("боевой run до регистрации: отказ, выходов не создано")
    return "G7 отказы run (реестр до данных; повторная запись до данных): %s: %s" % ("; ".join(res), ok), bool(ok)


def g_time() -> tuple:
    day, fr = M.joint(83052)
    t = {}
    for var in W.VARS:
        t0 = time.time()
        df = W.walk(day, fr, var)
        t[var] = time.time() - t0
    return "G8 время прохода 2198 дат, 106 месяцев, 1 поток (синтетика реального размера): HARQ-J %.2f с, RG %.1f с; RG fit_ok нет у %d строк: ok" % (t["harq"], t["rg"], int((~df["fit_ok"]).sum())), True


def pre() -> int:
    bad = 0
    for g in (g_ols, g_rg_rec, g_mc, g_harq_rec, g_pit, g_early, g_refuse, g_time):
        s, ok = g()
        bad += not ok
        print(s, flush=True)
    print("pre: ok" if not bad else "pre: ОТКАЗ %d" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(pre() if "--pre" in sys.argv[1:] else print(__doc__) or 2)
