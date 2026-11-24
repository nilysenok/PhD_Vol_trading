"""AB: миры синтетического допуска и путь выпуска на синтетическом Y (карточка `docs/otchety/harj_struct/DRE/AB/CARD.md` разд. 7–8; гейты `AB/GATES_KB.md`; seeds — `AB/SEEDS.md`).
Статус: DEVELOPMENT. Реальная RV не читается: кадр — `dab_core.frames()` (реальные календарь, F_A, коэффициенты W8-U1 и W15-DRe, склады z1 / E/RV; rv := NaN). Файлов данных этот модуль не читает.
Истина — в классе AB на всех информативных строках (1548): μ_i = F_A,i·e^{ln W_i(a*)}·(ℓ_i ? e^{ln M_i(b*)} : 1), на прочих — F_A,i. Генератор — СОБСТВЕННАЯ реализация (`gen_ln`: θ(a*) по номерам столбцов
z̃₁, z̃₁²/s₁, `ws_model.final`, ветки); не `dab_core`, не `drg_rule` (№ 196); метка ℓ — `drg_syn._lab_i` (булевы маски). Y_i = μ_i·exp(−σ₀²/2 + σ₀ξ_i), σ₀ = 0,5, ξ = `default_rng(seed).standard_normal(2198)`.
Генерация треугольная: ℓ_i по Y_{<i}. Путь выпуска (`path`) — `dab_rule.build` (те же функции, что на реальных данных, № 182 в); показатели — из массивов F, которые вернул `build` (№ 205).
Миры (kind): w0 (a* = b* = 0, μ = RG^syn), wab (0,75; 0,75), wa (0,75; 0), wb (0; 0,75), wc (μ = RG^syn·e^{0,05} на информативных), wabm (−0,5; −0,5).
Сторож seeds: миры отказывают для 50100…50199 без `admit=True` (ставит только `dab_syn_chk.admit` после замка). Оракулы O_a, O_b — 1-D, знают μ и метки мира, не видят Y и ξ; O_ab = μ. Знаменатели долей — по сценарию (№ 198).
API: guard, frame, xi_of, gen_ln, gen, world, path, fixed_point, rg_bad, oracle_1d, cost, price, share, evaluate, evaluate_many, syn."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from models_v2.s18 import dab_core as C  # noqa: E402
from models_v2.s18 import dab_rule as DR  # noqa: E402
from models_v2.s18 import drg_rule as GR  # noqa: E402
from models_v2.s18 import drg_syn as RS  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402

S0, SEEDS_ADMIT, Z1_COLS = KS.S0, (50100, 50199), (1, 4)       # столбцы формы W9 с z1: z̃₁ (1) и z̃₁²/s₁ (4)
KINDS = {"w0": (0.0, 0.0, 0.0), "wab": (0.75, 0.75, 0.0), "wa": (0.75, 0.0, 0.0), "wb": (0.0, 0.75, 0.0), "wc": (0.0, 0.0, 0.05), "wabm": (-0.5, -0.5, 0.0)}   # kind -> (a*, b*, c*)
ORDER, IDS, N_D, N_S, N_INF = tuple(KINDS), DR.IDS, 2198, 918, 1548
B8_MAX, CO_MIN, NZ_MIN, CJ_MIN, N_B8 = 0.50, 0.10, 0.40, 0.40, 5          # пороги допуска (CARD разд. 8), объявлены до счёта
BOUNDS, TIE = (-1.0, 1.0), 1e-12
_feq, _C = DR._feq, {}


def guard(seed: int, admit: bool = False) -> None:
    """Сторож seeds допуска: 50100…50199 без флага `admit=True` — отказ."""
    if SEEDS_ADMIT[0] <= int(seed) <= SEEDS_ADMIT[1] and not admit:
        raise SystemExit("seed %d из диапазона допуска 50100…50199 без admit=True — отказ" % seed)


def frame() -> dict:
    """Кадр: месяцы ядра (Ms), календарь, F_A, S = строки активных месяцев AB вне маски (918), информативные строки (1548) и сведения для проверок."""
    Dw, Dd = C.frames()
    Ms = C.months(Dw, Dd)
    c = Ms[0]["ctx"]
    n, S, inf = c["n"], np.zeros(c["n"], bool), np.zeros(c["n"], bool)
    for mo in Ms:
        if mo["W"] is not None:
            inf[mo["a0"]:mo["b0"]] = mo["W"]["okR"] & mo["D"]["okR"]
        if mo["act"]:
            S[mo["a0"]:mo["b0"]] = c["inf"][mo["a0"]:mo["b0"]]
    d, tp = GR._ns(c["d"]), GR._ns(c["tp"])
    wm = [mo for mo in Ms if mo["W"] is not None]
    am = [mo for mo in Ms if mo["act"]]
    return dict(Ms=Ms, n=n, d=d, tp=tp, FA=np.asarray(c["FA"], np.float64), S=S, inf=inf, inf_core=np.asarray(c["inf"], bool).copy(), n_w=len(wm), n_ab=len(am),
                first_w=d[wm[0]["a0"]] if wm else None, first_ab=d[am[0]["a0"]] if am else None, rv_nan=bool(np.isnan(Dw["rv"]).all() and np.isnan(Dd["rv"]).all()),
                mask_w=d[Dw["masks"]["main"]], mask_d=d[Dd["mask"]], tp_incr=bool((np.diff(tp.view(np.int64)) > 0).all()))


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = frame()
    return _C["D"]


def xi_of(seed: int, n: int = N_D) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n)


def gen_ln(Ms: list, a: float, b: float) -> tuple:
    """(ln W, ln M) по всем строкам — собственная реализация генератора: θ(a) — b̂ W8-U1 месяца с p1, p4 × (1 + a); (1 + b)·θ̂ DRe; N = `ws_model.final` по T своего месяца; 0 вне okR."""
    n = Ms[0]["ctx"]["n"]
    lw, lm = np.zeros(n), np.zeros(n)
    for mo in Ms:
        w, e = mo["W"], mo["D"]
        if w is None:
            continue
        s = slice(mo["a0"], mo["b0"])
        th = np.array(w["th"], float, copy=True)
        for j in Z1_COLS:
            th[j] = (1.0 + a) * th[j]
        o = np.zeros(mo["b0"] - mo["a0"])
        o[w["okR"]] = SM.final(w["QT"] @ th, w["QR"] @ th)[0]
        lw[s] = o
        t = (1.0 + b) * e["th"]
        o = np.zeros(mo["b0"] - mo["a0"])
        o[e["okR"]] = SM.final(e["XT"] @ t, e["XR"] @ t)[0]
        lm[s] = o
    return lw, lm


def gen(D: dict, xi: np.ndarray, a: float = 0.0, b: float = 0.0, c: float = 0.0) -> dict:
    """Треугольная генерация (разд. 7): -> dict(Y, mu, lab, RG) по строкам кадра. ℓ_i по Y_{<i}; RG^gen = F(0, 0) генератора; c ≠ 0: μ = RG^gen·e^{c} на информативных."""
    n, FA, inf = len(xi), D["FA"], D["inf"]
    lw, lm = gen_ln(D["Ms"], a, b)
    lw0, lm0 = gen_ln(D["Ms"], 0.0, 0.0)
    Wa = FA * np.exp(lw)
    De, W0 = Wa * np.exp(lm), FA * np.exp(lw0)
    D0 = W0 * np.exp(lm0)
    noise = np.exp(-0.5 * S0 ** 2 + S0 * xi)
    Y, mu, RG, lab = np.full(n, np.nan), np.empty(n), np.empty(n), np.zeros(n, bool)
    for i in range(n):
        lab[i] = RS._lab_i(D["d"], D["tp"], Y, i)
        if inf[i]:
            RG[i] = D0[i] if lab[i] else W0[i]
            mu[i] = (De[i] if lab[i] else Wa[i]) if c == 0.0 else RG[i] * np.exp(c)
        else:
            RG[i] = mu[i] = FA[i]
        Y[i] = mu[i] * noise[i]
    return dict(Y=Y, mu=mu, lab=lab, RG=RG)


def world(D: dict, kind: str, seed: int, admit: bool = False) -> tuple:
    """(Y, μ, g) мира kind ∈ KINDS."""
    guard(seed, admit)
    if kind not in KINDS:
        raise SystemExit("мир %r ∉ %s" % (kind, sorted(KINDS)))
    g = gen(D, xi_of(seed, D["n"]), *KINDS[kind])
    return g["Y"], g["mu"], g


def path(D: dict, Y: np.ndarray) -> dict:
    """Путь выпуска на синтетическом Y: `dab_rule.build` (метка `drg_rule.labels(Y)`, четыре ряда); RG^syn = F(0, 0) пути."""
    fr = DR.build(D["d"], D["tp"], np.asarray(Y, np.float64), D["Ms"])
    j = fr["AB-j"]
    return dict(fr=fr, top=j["top"].to_numpy(bool), RG=j["RG"].to_numpy(np.float64), W9=j["W9"].to_numpy(np.float64), DRe=j["DRe"].to_numpy(np.float64))


def fixed_point(D: dict, g: dict, P: dict, a: float, b: float, c: float) -> dict:
    """A-FP: метки пути = ℓ, RG^syn = RG^gen, F(a*, b*) пути (`dab_core.path`, все месяцы с коэффициентами активны) = μ — побитно по всем строкам."""
    Ms2 = [dict(mo, act=mo["W"] is not None) for mo in D["Ms"]]
    Fp = C.path(Ms2, P["top"], {mo["k"]: (a, b) for mo in Ms2 if mo["act"]})["F"]
    if c != 0.0:
        Fp = np.where(D["inf"], P["RG"] * np.exp(c), P["RG"])
    return dict(lab=bool(np.array_equal(P["top"], g["lab"])), RG=bool(_feq(P["RG"], g["RG"])), mu=bool(_feq(Fp, g["mu"])))


def rg_bad(fr: dict, RG, S) -> list:
    """A-RG: вне S, при (â, b̂) = (0, 0) (AB-a: â = 0; AB-b: b̂ = 0) и при ĉ = 0 — F = RG^syn побитно; AB-c на S с ĉ ≠ 0 — RG·exp(ĉ) побитно."""
    S, RG, out = np.asarray(S, bool), np.asarray(RG, np.float64), []
    F = {i: fr[i]["F"].to_numpy(np.float64) for i in IDS}
    h = {i: {k: fr[i][k + "_hat"].to_numpy(np.float64) for k in "abc"} for i in IDS}
    keep = {"AB-j": ~S | ((h["AB-j"]["a"] == 0) & (h["AB-j"]["b"] == 0)), "AB-a": ~S | (h["AB-a"]["a"] == 0), "AB-b": ~S | (h["AB-b"]["b"] == 0), "AB-c": ~S | (h["AB-c"]["c"] == 0)}
    out += ["%s вне оценки или с нулевой оценкой ≠ RG^syn" % i for i in IDS if not _feq(F[i][keep[i]], RG[keep[i]])]
    m = ~keep["AB-c"]
    return out + ([] if _feq(F["AB-c"][m], (RG * np.exp(h["AB-c"]["c"]))[m]) else ["AB-c на S ≠ RG·exp(ĉ)"])


def cost(Y, F, S) -> float:
    """Средняя QLIKE на множестве оценки S (Q_S)."""
    S = np.asarray(S, bool)
    return KS.qlike(np.asarray(Y, float)[S], np.asarray(F, float)[S])


def price(q: float, q_base: float) -> float:
    return 100.0 * (q / q_base - 1.0)


def share(q_base: float, q_x: float, q_orc: float) -> float:
    """Доля доступного эффекта (q̄_base − q̄_x)/(q̄_base − q̄_orc), q̄ — среднее по реализациям сценария. Знаменатель ≤ 0 — NaN (провал «эффекта нет»), не деление."""
    den = q_base - q_orc
    return float("nan") if not den > 0 else (q_base - q_x) / den


def _orc_obj(which: str, x: float, rows: list, mu, FA, top, lw0, lm0) -> tuple:
    f = df = 0.0
    for mo, loc, g in rows:
        if which == "a":
            lw, dw = C.ln_w(mo, float(x))
            lnF, d = np.log(FA[g]) + lw[loc] + top[g] * lm0[g], dw[loc]
        else:
            lm, dm = C.ln_m(mo, float(x))
            lnF, d = np.log(FA[g]) + lw0[g] + top[g] * lm[loc], top[g] * dm[loc]
        u = np.log(mu[g]) - lnF
        f, df = f + float(np.sum(np.exp(u) - u - 1.0)), df + float(np.sum((1.0 - np.exp(u)) * d))
    n = sum(len(r[1]) for r in rows)
    return f / n, df / n


def oracle_1d(D: dict, mu, top, which: str) -> tuple:
    """Оракул однокомпонентного класса: F(a_o, 0) или F(0, b_o), x_o = argmin_{[−1; 1]} mean_S e(F; μ), e = μ/F − ln(μ/F) − 1 — L-BFGS-B с аналитическим градиентом и стартами Б10 (0; 1001…1004) + сетка пределов,
    допуски S-RL1; ничья — меньший номер старта. Знает μ и метки мира, не видит Y и ξ. -> (x_o, F на всех строках: RG^syn вне S, оракул на S)."""
    Ms, mu, top = D["Ms"], np.asarray(mu, np.float64), np.asarray(top, bool)
    rows = [(mo, np.flatnonzero(D["inf"][mo["a0"]:mo["b0"]]), mo["a0"] + np.flatnonzero(D["inf"][mo["a0"]:mo["b0"]])) for mo in Ms if mo["act"]]
    lw0, lm0 = gen_ln(Ms, 0.0, 0.0)
    FA, args = D["FA"], (rows, mu, D["FA"], top, lw0, lm0)
    starts = [0.0] + [float(np.clip(np.random.default_rng(1000 + r).normal(0.0, C.SD_START, 2)[0], *BOUNDS)) for r in (1, 2, 3, 4)] + [-1.0, -0.5, 0.5, 1.0]
    best = None
    for x0 in starts:
        x = np.array([x0])
        for _ in range(C.RESTARTS):
            x1 = minimize(lambda v: _orc_obj(which, v[0], *args)[0:2], x, jac=True, method="L-BFGS-B", bounds=[BOUNDS], options=dict(maxiter=C.MAXITER, ftol=0.0, gtol=1e-12)).x
            done, x = bool(np.array_equal(x1, x)), x1
            if done:
                break
        f = _orc_obj(which, x[0], *args)[0]
        best = (f, float(x[0])) if best is None or f < best[0] - TIE else best
    xo = best[1]
    out = np.full(len(mu), np.nan)
    for mo, loc, g in rows:
        if which == "a":
            lnF = np.log(FA[g]) + C.ln_w(mo, xo)[0][loc] + top[g] * lm0[g]
        else:
            lnF = np.log(FA[g]) + lw0[g] + top[g] * C.ln_m(mo, xo)[0][loc]
        out[g] = np.exp(lnF)
    return xo, out


def _months(f):
    return f[f["active"]].drop_duplicates("refit")


def evaluate(D: dict, kind: str, seed: int, admit: bool = False, keep: dict | None = None) -> dict:
    """Одна реализация: мир → путь выпуска → показатели из массивов F, которые вернул `build`; A-FP, A-RG, A-F; оракулы O_a, O_b (мир wab); оценки по месяцам. `keep` (проверки) получает Y, mu, g, P."""
    t0 = time.time()
    a, b, c = KINDS[kind]
    Y, mu, g = world(D, kind, seed, admit)
    P = path(D, Y)
    if keep is not None:
        keep.update(Y=Y, mu=mu, g=g, P=P)
    fr, S, RG = P["fr"], D["S"], P["RG"]
    F = {i: fr[i]["F"].to_numpy(np.float64) for i in IDS}
    q = {"RG": cost(Y, RG, S), **{i[-1]: cost(Y, F[i], S) for i in IDS}}
    ref = dict(d=D["d"], tp=D["tp"], rv=Y, W9=P["W9"], DRe=P["DRe"], RG=RG)
    rec = dict(seed=seed, kind=kind, q=q, q_mu=cost(Y, mu, S), fin=bool(all(np.isfinite(f).all() and (f > 0).all() for f in (*F.values(), RG, mu))),
               rg=rg_bad(fr, RG, S) + DR.series_bad(fr, ref), fp=fixed_point(D, g, P, a, b, c), n_S=int(S.sum()))
    est = {i[-1]: _months(fr[i]) for i in IDS}
    rec["est"] = dict(a=est["j"]["a_hat"].to_numpy(float), b=est["j"]["b_hat"].to_numpy(float), a_a=est["a"]["a_hat"].to_numpy(float), b_b=est["b"]["b_hat"].to_numpy(float), c_c=est["c"]["c_hat"].to_numpy(float))
    if kind == "wab":
        for w in "ab":
            xo, Fo = oracle_1d(D, mu, P["top"], w)
            rec["q_O" + w], rec["x_O" + w] = cost(Y, np.where(S, Fo, RG), S), xo
    rec["sec"] = round(time.time() - t0, 1)
    return rec


def work(task: tuple):
    """Задача процесса: (kind, seed, admit, keep) -> rec или (rec, keep); отказ SystemExit — rec с `error`."""
    kind, seed, admit, keep = task
    try:
        kp = {} if keep else None
        rec = evaluate(_D(), kind, seed, admit, kp)
        return (rec, kp) if keep else rec
    except SystemExit as e:
        return (dict(seed=seed, kind=kind, error=str(e)), None) if keep else dict(seed=seed, kind=kind, error=str(e))


def evaluate_many(tasks: list, procs: int = 1) -> list:
    """Результаты в порядке задач; от числа процессов (≤ 6) не зависят: каждая реализация считается независимо по своему seed."""
    if procs <= 1 or len(tasks) <= 1:
        return [work(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=min(procs, 6, len(tasks))) as ex:
        return list(ex.map(work, tasks, chunksize=1))


def _mq(rs: list, k: str) -> float:
    return float(np.mean([r["q"][k] for r in rs]))


def _common(rs: list, kind: str) -> list:
    """A-F, A-FP, A-RG (A-RG — для w0 и wab; в диагностических мирах печатается как замечание)."""
    bad = ["A-F %s seed %d: F не конечен или ≤ 0" % (kind, r["seed"]) for r in rs if not r["fin"]]
    bad += ["A-FP %s seed %d: %s ≠ генератору" % (kind, r["seed"], [k for k, v in r["fp"].items() if not v]) for r in rs if not all(r["fp"].values())]
    bad += ["A-RG %s seed %d: %s" % (kind, r["seed"], r["rg"][:3]) for r in rs if r["rg"] and kind in ("w0", "wab")]
    return bad + ["S %s seed %d: |S| %d ≠ %d" % (kind, r["seed"], r["n_S"], N_S) for r in rs if r["n_S"] != N_S]


def _w0(rs: list, res: dict) -> list:
    """A-B8 (первые 5) и A-B8w (все) для AB-j к RG^syn; справочно AB-a, AB-b, AB-c; разброс B8 по группам из 5."""
    bad, nb = _common(rs, "w0"), min(N_B8, len(rs))
    for k in "jabc":
        c = np.array([price(r["q"][k], r["q"]["RG"]) for r in rs])
        gm = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0, sd_groups=float(gm.std(ddof=1)) if len(gm) > 1 else 0.0, groups_over=int((gm > B8_MAX).sum()), groups=len(gm))
        res["w0_" + k] = r
        print("%s W0 AB-%s: B8 (%d) = %.3f %% (≤ %.2f); B8w (%d) = %.3f %%; sd %.3f; sd групп %.3f; групп по %d с B8 > %.2f — %d из %d"
              % ("A-B8/A-B8w" if k == "j" else "справочно", k, nb, r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], r["sd_groups"], nb, B8_MAX, r["groups_over"], r["groups"]))
        if k == "j":
            bad += ([] if r["b8"] <= B8_MAX else ["A-B8: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]) + ([] if r["mean_all"] <= B8_MAX else ["A-B8w: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)])
    return bad


def _ident(rs: list, key: str, star: float) -> dict:
    x = np.concatenate([r["est"][key] for r in rs])
    return dict(mean_ratio=float(np.mean(x) / star) if star else float("nan"), sd_ratio=float(np.std(x, ddof=1) / abs(star)) if star and len(x) > 1 else float("nan"), at_bound=float(np.mean(np.abs(x) >= 1.0 - 1e-12)), mean=float(np.mean(x)), n=len(x))


def _wab(rs: list, res: dict) -> list:
    """A-CO, A-NZ, A-CJ на мире согласования; доли по сценарию; идентифицируемость (урок Б10)."""
    bad = _common(rs, "wab")
    q, qm = {k: _mq(rs, k) for k in ("RG", "j", "a", "b", "c")}, float(np.mean([r["q_mu"] for r in rs]))
    qOa, qOb = float(np.mean([r["q_Oa"] for r in rs])), float(np.mean([r["q_Ob"] for r in rs]))
    dav, dco = q["RG"] - qm, min(qOa, qOb) - qm
    co = dco / dav if dav > 0 else float("nan")
    sj, sco = share(q["RG"], q["j"], qm), (min(q["a"], q["b"]) - q["j"]) / dco if dco > 0 else float("nan")
    per_j = [(r["q"]["RG"] - r["q"]["j"]) / dav for r in rs] if dav > 0 else [float("nan")]
    per_c = [(min(r["q"]["a"], r["q"]["b"]) - r["q"]["j"]) / dco for r in rs] if dco > 0 else [float("nan")]
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0       # noqa: E731
    res["wab"] = dict(d_av=dav, d_co=dco, co=co, share_j=sj, share_co=sco, sd_share_j=sd(per_j), sd_share_co=sd(per_c), q=q, q_mu=qm, q_Oa=qOa, q_Ob=qOb, a_o=float(np.mean([r["x_Oa"] for r in rs])), b_o=float(np.mean([r["x_Ob"] for r in rs])),
                      share_a=share(q["RG"], q["a"], qm), share_b=share(q["RG"], q["b"], qm), share_c=share(q["RG"], q["c"], qm), ident_a=_ident(rs, "a", KINDS["wab"][0]), ident_b=_ident(rs, "b", KINDS["wab"][1]))
    w = res["wab"]
    print("A-CO W-ab (%d реализ.): Δ_av %.3e > 0; Δ_co/Δ_av %.3f (≥ %.2f); Δ_co %.3e; оракулы: a_o %.2f, b_o %.2f" % (len(rs), dav, co, CO_MIN, dco, w["a_o"], w["b_o"]))
    print("A-NZ: share_j %.3f (≥ %.2f; sd %.3f), q̄_j %.6f < q̄_RG %.6f; A-CJ: share_co %.3f (≥ %.2f; sd %.3f), q̄_j < min(q̄_a %.6f, q̄_b %.6f); q̄_μ %.6f"
          % (sj, NZ_MIN, w["sd_share_j"], q["j"], q["RG"], sco, CJ_MIN, w["sd_share_co"], q["a"], q["b"], qm))
    print("диагностика: доли к O_ab: AB-a %.3f, AB-b %.3f, AB-c %.3f; идентифицируемость â/a*: среднее %.3f, sd %.3f, на пределах %.3f; b̂/b*: среднее %.3f, sd %.3f, на пределах %.3f"
          % (w["share_a"], w["share_b"], w["share_c"], w["ident_a"]["mean_ratio"], w["ident_a"]["sd_ratio"], w["ident_a"]["at_bound"], w["ident_b"]["mean_ratio"], w["ident_b"]["sd_ratio"], w["ident_b"]["at_bound"]))
    if not dav > 0:
        return bad + ["A-CO: Δ_av = %.3e ≤ 0 (мир не несёт эффекта)" % dav]
    bad += [] if co >= CO_MIN else ["A-CO: Δ_co/Δ_av %.3f < %.2f" % (co, CO_MIN)]
    bad += [] if sj >= NZ_MIN and q["j"] < q["RG"] else ["A-NZ: share_j %.3f < %.2f или q̄_j ≥ q̄_RG" % (sj, NZ_MIN)]
    return bad + ([] if sco >= CJ_MIN and q["j"] < min(q["a"], q["b"]) else ["A-CJ: share_co %.3f < %.2f или q̄_j ≥ min(q̄_a, q̄_b)" % (sco, CJ_MIN)])


def _diag(kind: str):
    def f(rs: list, res: dict) -> list:
        bad, q, qm = _common(rs, kind), {k: _mq(rs, k) for k in ("RG", "j", "a", "b", "c")}, float(np.mean([r["q_mu"] for r in rs]))
        res[kind] = {"share_" + k: share(q["RG"], q[k], qm) for k in "jabc"}
        res[kind].update(share_a_est=_ident(rs, "a", KINDS[kind][0]), share_b_est=_ident(rs, "b", KINDS[kind][1]), neg_a=float(np.mean(np.concatenate([r["est"]["a"] for r in rs]) < 0)), neg_b=float(np.mean(np.concatenate([r["est"]["b"] for r in rs]) < 0)))
        r = res[kind]
        print("диагностика %s (%d реализ.): доли к μ: AB-j %.3f, AB-a %.3f, AB-b %.3f, AB-c %.3f; â/a*: %.3f, b̂/b*: %.3f; доля â < 0: %.3f, b̂ < 0: %.3f"
              % (kind, len(rs), r["share_j"], r["share_a"], r["share_b"], r["share_c"], r["share_a_est"]["mean_ratio"], r["share_b_est"]["mean_ratio"], r["neg_a"], r["neg_b"]))
        return bad
    return f


def syn(cfg: dict, admit: bool = False, procs: int = 1) -> tuple:
    """Все миры cfg (ключи KINDS — кортежи seeds) → (список провалов, результат). Печатает условия и диагностику; отказ реализации (в т. ч. A-KKT) — провал."""
    t0 = time.time()
    tasks = [(k, int(s), admit, False) for k in ORDER for s in cfg.get(k, ())]
    recs, res, bad = evaluate_many(tasks, procs), {}, []
    for k in ORDER:
        rs = [r for r in recs if r["kind"] == k]
        err = [r for r in rs if "error" in r]
        bad += ["отказ %s seed %d: %s" % (k, r["seed"], r["error"][:160]) for r in err]
        res.setdefault("refused", {})[k] = [r["seed"] for r in err]
        rs = [r for r in rs if "error" not in r]
        if rs:
            bad += {"w0": _w0, "wab": _wab}.get(k, _diag(k))(rs, res)       # статистика — по реализациям без отказа (отказ уже провал допуска)
    res["elapsed_sec"], res["n_runs"] = round(time.time() - t0, 1), len(recs)
    print("синтетика: %d реализаций, %.0f с, процессов %d" % (len(recs), res["elapsed_sec"], procs))
    return bad, res
