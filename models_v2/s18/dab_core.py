"""AB (Ж-308; `docs/otchety/harj_struct/DRE/AB/CARD.md`, разд. 2–4, 11 К-А1): модель F(a, b) и оптимизатор Б10 пилота «сила z1 в W9 × сила DRe в RG». Только расчёт.
Статус: DEVELOPMENT / HISTORICAL, разведочный пилот. Колонка rv реальных файлов не читается: rv кадров := NaN, цель Y передаётся явно (`problem`).
Модель: F = F_A·e^{lnW(a)}·e^{I·lnM(b)} на строках выпуска S, иначе RG копией. lnW(a) = N_W(Q·θ(a)), θ(a) — b̂ W8-U1 месяца с p1, p4 × (1 + a) (члены z1: z̃₁, z̃₁²/s₁);
lnM(b) = N_D((1 + b)·X·θ̂_DRe); N = `ws_model.final` (clip по T и ln mean_T e^h, пересчитаны при (a, b) по T своего месяца); I — метка RG (`top`, из `drg_rule.labels`, вызывающий).
Публичное API (массивы по 2198 строкам кадра; Ms — список месяцев `months`):
- `frames() -> (Dw, Dd)`; `coefs(Dw, Dd) -> cf` (b̂ W8-U1 с `src_bad` пустым, θ̂ DRe с sha и постоянством в месяце); `months(Dw, Dd, cf=None) -> Ms`.
- `ln_w(mo, a)`, `ln_m(mo, b)` -> (ln-множитель, производная по a / b) на строках R месяца (0 вне okR); `path(Ms, top, ab=None) -> dict(W, DRe, F, lnW, lnM, doneW, doneD)` — ab: {k: (a, b)} для активных месяцев AB.
- `pair_terms(Ms, P, a, b, top, use_a, use_b) -> (lnF_P, dlnF_P[:, 2])`; `omega(Ms, P, top) -> (ω_a, ω_b, ω_c)`.
- `problem(Ms, k, rv, top) -> pr` (пул месяца k, сторож t⁺ ≤ D); `objective(kind, x, pr) -> (f, grad)`, kind ∈ {"j", "a", "b", "c"}; `kkt(kind, x, pr)`; `fit(kind, pr) -> dict(x, start, f, f_starts, kkt, grad, ...)`.
Оптимизатор — процедура Б10 (`b10_model.fit_full`): L-BFGS-B с пределами, аналитический градиент, старты r = 0…4 (`r_loss.SEEDS`), допуски S-RL1 (`l_model`): FTOL 0, GTOL 1e-12, maxiter 500, ≤ 4 перезапусков из достигнутой точки.
Решение принимается при выполненном условии оптимальности (разд. 4 п. 5); если ни один старт его не выполнил — доводка стартов (корень производной по координатам), затем то же условие; иначе SystemExit."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import brentq, minimize  # noqa: E402

from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import wdr_data as WDD  # noqa: E402
from models_v2.s18 import wdr_walk as DW  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_walk as W  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import wu_walk as UW  # noqa: E402
from models_v2.s18 import wx_walk as WX  # noqa: E402

Z1 = [1, 4]                                       # столбцы формы W9 с z1: z̃₁ (p1) и z̃₁²/s₁ (p4)
LAM_L, MIN_POOL, SD_START = 0.25, RW.MIN_POOL, 0.5
BOUND = {"j": ((-1.0, 1.0), (-1.0, 1.0)), "a": ((-1.0, 1.0),), "b": ((-1.0, 1.0),), "c": ((-0.5, 0.5),)}   # c: `l_model.A_BOUND`
MAXITER, FTOL, GTOL, RESTARTS, TIE, TOL_KKT, DH = 500, 0.0, 1e-12, 4, 1e-12, 1e-8, 1e-9
SWEEPS = 60                                       # доводка: максимум циклов покоординатных корней
DRE_PATH = DW.OUT / "W15-DRe.parquet"
DRE_SHA = "dcc859704b29308d52bb50a19c1118947a5de47d3357dcdb2a12486a139c4b48"


def _rck() -> pd.DataFrame:
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "F"])           # без rv
    if WFD.sha_file(WFD.RCK) != WFD.RCK_SHA or WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT):
        raise SystemExit("rck: sha файла или дат ≠ зафиксированному — отказ")
    return x


def frames() -> tuple:
    """(Dw, Dd): кадр W9 (`wk_walk.build` с заглушкой rv, `wu_walk.over_a`; F0 = F_A) и кадр DR (как `wdr_walk.frame`, F0 = сохранённый W9-U1n); rv := NaN."""
    x = _rck()
    D0 = WK.build(x.assign(rv=1.0)[["d", "t_plus", "rv", "F"]], WKD.load(WKD.OUT))
    Dw = UW.over_a(D0, *UW.load_base(D0))
    Dw = dict(Dw, rv=np.full(len(Dw["d"]), np.nan))
    Dw["x"] = Dw["x"].assign(rv=np.nan)
    st = WDD.get()
    if WFD.sha_file(DW.W9_PATH) != DW.W9_SHA or WDD.store_sha(st) != DW.STORE_SHA:
        raise SystemExit("W9-U1n или склад wdr: sha ≠ зафиксированному — отказ")
    w9 = pd.read_parquet(DW.W9_PATH, columns=["d", "t_plus", "F"])
    d, tp = x["d"].to_numpy("datetime64[ns]"), x["t_plus"].to_numpy("datetime64[ns]")
    if not (np.array_equal(w9["d"].to_numpy("datetime64[ns]"), d) and np.array_equal(w9["t_plus"].to_numpy("datetime64[ns]"), tp)):
        raise SystemExit("W9-U1n: d, t_plus ≠ rck — отказ")
    pos = pd.DatetimeIndex(st["dates"]).get_indexer(pd.DatetimeIndex(x["d"]))
    Z = {k: np.asarray(st[k], float)[pos][:, None] for k in DW.KEYS}
    mask = ~np.isfinite(np.column_stack([Z[k] for k in DW.KEYS])).all(1)
    xr = x.assign(rv=np.nan)[["d", "t_plus", "rv", "F"]]
    Dd = dict(x=xr, d=d, tp=tp, rv=np.full(len(d), np.nan), F0=w9["F"].to_numpy(float), FR=x["F"].to_numpy(float), Z=Z, mask=mask, pos=pos)
    return Dw, Dd


def coefs(Dw: dict, Dd: dict) -> dict:
    """Сохранённые коэффициенты месяцев: w[k] — b̂ W8-U1 (7) или None; d[k] — (p0, p1) DRe или None; bounds — границы месяцев. Отказ: sha, `src_bad`, даты, непостоянство в месяце."""
    src = WX.params_saved(Dw, "wx1n")
    bad = WX.src_bad(Dw, "wx1n", src)
    if bad:
        raise SystemExit("b̂ W8-U1 не воспроизводят ln A W9: %s — отказ" % "; ".join(bad[:3]))
    if WFD.sha_file(DRE_PATH) != DRE_SHA:
        raise SystemExit("W15-DRe: sha ≠ зафиксированному — отказ")
    s = pd.read_parquet(DRE_PATH, columns=["d", "t_plus", "W9", "p0", "p1"])
    if not (np.array_equal(s["d"].to_numpy("datetime64[ns]"), Dw["d"]) and np.array_equal(s["t_plus"].to_numpy("datetime64[ns]"), Dw["tp"])) \
            or s["W9"].to_numpy(float).tobytes() != Dd["F0"].tobytes():
        raise SystemExit("W15-DRe: d, t_plus или W9 ≠ кадру побитно — отказ")
    th, w, dd = s[["p0", "p1"]].to_numpy(float), [], []
    for a, b, r in src:
        if not np.array_equal(th[a:b], np.repeat(th[a:a + 1], b - a, 0), equal_nan=True):
            raise SystemExit("W15-DRe: p0, p1 не постоянны в месяце %d — отказ" % a)
        w.append(np.asarray(r["p"][:7], float) if r["active"] else None)
        dd.append(th[a].copy() if np.isfinite(th[a]).all() else None)
    if [x is None for x in w] != [x is None for x in dd]:
        raise SystemExit("активные месяцы W9 и DRe не совпадают — отказ")
    return dict(w=w, d=dd, bounds=[(a, b) for a, b, _ in src])


def _month(k: int, a: int, b: int, P: np.ndarray, thw, thd, Dw: dict, Dd: dict, ctx: dict) -> dict:
    mo = dict(k=k, a0=a, b0=b, P=P, ctx=ctx, W=None, D=None)
    if thw is not None:
        R, mw, md = np.arange(a, b), Dw["masks"]["main"], Dd["mask"]
        okR, T = ~mw[R], P[~mw[P]]
        QT, QR = W.design(*M.std(Dw["Z"]["main"][T], Dw["Z"]["main"][R[okR]]), "scale")
        mo["W"] = dict(okR=okR, QT=QT, QR=QR, th=thw, gT=QT[:, Z1] @ thw[Z1], gR=QR[:, Z1] @ thw[Z1])
        okD, TD = ~md[R], P[~md[P]]
        XT, XR = M.std(Dd["Z"]["er"][TD], Dd["Z"]["er"][R[okD]])
        mo["D"] = dict(okR=okD, XT=XT, XR=XR, th=thd, kT=XT @ thd, kR=XR @ thd)
    mo["n_inf"] = int(ctx["inf"][P].sum())
    mo["act"] = bool(thw is not None and len(P) >= MIN_POOL and mo["n_inf"] >= MIN_POOL)
    return mo


def months(Dw: dict, Dd: dict, cf: dict | None = None) -> list:
    """Состояния месяцев: пул P (t⁺ ≤ D), T, okR, QT/QR (W), XT/XR (D), коэффициенты, n_inf, act (|P| ≥ 630 и n_inf ≥ 630). Общий `ctx`: mon, inf, lnFA, n."""
    cf = coefs(Dw, Dd) if cf is None else cf
    n, mw, md = len(Dw["d"]), Dw["masks"]["main"], Dd["mask"]
    mon, inf = np.empty(n, int), np.zeros(n, bool)
    for k, (a, b) in enumerate(cf["bounds"]):
        mon[a:b] = k
        if cf["w"][k] is not None:
            inf[a:b] = ~mw[a:b] & ~md[a:b]
    ctx = dict(mon=mon, inf=inf, lnFA=np.log(Dw["F0"]), FA=Dw["F0"], n=n, tp=Dw["tp"], d=Dw["d"], z0=None)
    Ms = []
    for k, (a, b) in enumerate(cf["bounds"]):
        P = np.asarray(RL.pool_of("CK", None, Dw["x"], a), int)
        Ms.append(_month(k, a, b, P, cf["w"][k], cf["d"][k], Dw, Dd, ctx))
    return Ms


def _sm(hT: np.ndarray) -> np.ndarray:
    e = np.exp(hT - hT.max())
    return e / e.sum()


def ln_w(mo: dict, a: float) -> tuple:
    """(ln W_R, d ln W_R / da) на строках R месяца; 0 вне okR и в неактивном месяце. Производная — через реальные обрезку и нормировку (разд. 4 п. 6)."""
    out, der = np.zeros(mo["b0"] - mo["a0"]), np.zeros(mo["b0"] - mo["a0"])
    w = mo["W"]
    if w is None:
        return out, der
    th = np.array(w["th"], float, copy=True)
    th[Z1] = (1.0 + a) * th[Z1]
    hT, hR = w["QT"] @ th, w["QR"] @ th
    out[w["okR"]] = SM.final(hT, hR)[0]
    dc = np.where(hR > hT.max(), w["gT"][hT.argmax()], np.where(hR < hT.min(), w["gT"][hT.argmin()], w["gR"]))
    der[w["okR"]] = dc - _sm(hT) @ w["gT"]
    return out, der


def ln_m(mo: dict, b: float) -> tuple:
    """(ln M_R, d ln M_R / db): h = X·(1 + b)θ̂; производная = clip(k⁰_R; min_T k⁰, max_T k⁰) − Σ softmax(h_T)·k⁰_T (при b = −1 — правая)."""
    out, der = np.zeros(mo["b0"] - mo["a0"]), np.zeros(mo["b0"] - mo["a0"])
    d = mo["D"]
    if d is None:
        return out, der
    t = (1.0 + b) * d["th"]
    hT, hR = d["XT"] @ t, d["XR"] @ t
    out[d["okR"]] = SM.final(hT, hR)[0]
    der[d["okR"]] = np.clip(d["kR"], d["kT"].min(), d["kT"].max()) - _sm(hT) @ d["kT"]
    return out, der


def _zero(Ms: list) -> tuple:
    """(lnW, lnM) в нейтральной точке по всем строкам (кэш в ctx): константы неинформативных строк."""
    ctx = Ms[0]["ctx"]
    if ctx["z0"] is None:
        lw, lm = np.zeros(ctx["n"]), np.zeros(ctx["n"])
        for mo in Ms:
            lw[mo["a0"]:mo["b0"]], lm[mo["a0"]:mo["b0"]] = ln_w(mo, 0.0)[0], ln_m(mo, 0.0)[0]
        ctx["z0"] = (lw, lm)
    return ctx["z0"]


def path(Ms: list, top: np.ndarray, ab: dict | None = None) -> dict:
    """Прогноз по всем строкам: W = F_A·e^{lnW} на строках W9 (иначе F_A), DRe = W·e^{lnM} на строках DR (иначе W), F = DRe при I = 1, иначе W. (a, b) месяца — ab[k] для act-месяцев,
    иначе (0, 0); неинформативные строки (маска) — при (0, 0): RG копией."""
    ctx, ab = Ms[0]["ctx"], ab or {}
    lw, lm, dW, dD = np.zeros(ctx["n"]), np.zeros(ctx["n"]), np.zeros(ctx["n"], bool), np.zeros(ctx["n"], bool)
    for mo in Ms:
        s, a_, b_ = slice(mo["a0"], mo["b0"]), *(ab[mo["k"]] if mo["act"] and mo["k"] in ab else (0.0, 0.0))
        if mo["W"] is None:
            continue
        inf = ctx["inf"][s]
        lw[s], lm[s] = ln_w(mo, a_)[0], ln_m(mo, b_)[0]
        if a_ != 0:
            lw[s] = np.where(inf, lw[s], ln_w(mo, 0.0)[0])
        if b_ != 0:
            lm[s] = np.where(inf, lm[s], ln_m(mo, 0.0)[0])
        dW[s], dD[s] = mo["W"]["okR"], mo["D"]["okR"]
    Wa = np.where(dW, ctx["FA"] * np.exp(lw), ctx["FA"])
    De = np.where(dD, Wa * np.exp(lm), Wa)
    return dict(W=Wa, DRe=De, F=np.where(top, De, Wa), lnW=lw, lnM=lm, doneW=dW, doneD=dD)


def pair_terms(Ms: list, P, a: float, b: float, top: np.ndarray, use_a: bool = True, use_b: bool = True) -> tuple:
    """(ln F_P, dlnF_P[:, (a, b)]) пар пула P по их месяцам (класс № 146): информативная пара — F_A·e^{lnW(a) + I·lnM(b)} с состояниями, коэффициентами и T своего месяца;
    прочие — RG(0, 0) константой. use_a / use_b = False — соответствующий множитель в нейтральной точке (константа), производная 0."""
    c, P = Ms[0]["ctx"], np.asarray(P, int)
    lw0, lm0 = _zero(Ms)
    lnF, dF = c["lnFA"][P] + lw0[P] + top[P] * lm0[P], np.zeros((len(P), 2))
    pos = np.full(c["n"], -1)
    pos[P] = np.arange(len(P))
    for k in np.unique(c["mon"][P[c["inf"][P]]]):
        mo = Ms[k]
        r = np.flatnonzero(c["inf"][mo["a0"]:mo["b0"]] & (pos[mo["a0"]:mo["b0"]] >= 0))
        g, ip = mo["a0"] + r, pos[mo["a0"] + r]
        if use_a:
            lw, dw = ln_w(mo, a)
            lnF[ip], dF[ip, 0] = lnF[ip] + lw[r] - lw0[g], dw[r]
        if use_b:
            lm, dm = ln_m(mo, b)
            lnF[ip], dF[ip, 1] = lnF[ip] + top[g] * (lm[r] - lm0[g]), top[g] * dm[r]
    return lnF, dF


def omega(Ms: list, P, top: np.ndarray) -> tuple:
    """(ω_a, ω_b, ω_c): ω_a² = mean_P (∂lnF/∂a|₀)², ω_b² = mean_P (I·∂lnM/∂b|₀)² (нули у неинформативных и I = 0), ω_c² = n_inf / |P|. Без RV."""
    dF = pair_terms(Ms, P, 0.0, 0.0, top)[1]
    return float(np.sqrt(np.mean(dF[:, 0] ** 2))), float(np.sqrt(np.mean(dF[:, 1] ** 2))), float(np.sqrt(Ms[0]["ctx"]["inf"][np.asarray(P, int)].sum() / len(P)))


def problem(Ms: list, k: int, rv: np.ndarray, top: np.ndarray) -> dict:
    """Задача месяца k: пул P_k (t⁺ ≤ D_k — иначе отказ), RV пар (rv — цель Y или реальная), метки, ω по P_k."""
    mo, c = Ms[k], Ms[0]["ctx"]
    P = mo["P"]
    if len(P) and c["tp"][P].max() > c["d"][mo["a0"]]:
        raise SystemExit("пул содержит пару с t⁺ > D — отказ")
    if not (np.isfinite(rv[P]).all() and (rv[P] > 0).all()):
        raise SystemExit("цель пула не конечна или ≤ 0 — отказ")
    return dict(Ms=Ms, k=k, P=P, top=np.asarray(top, bool), lnrv=np.log(rv[P]), inf=c["inf"][P].astype(float), om=omega(Ms, P, top))


def _w(kind: str, om: tuple) -> np.ndarray:
    return np.array({"j": om[:2], "a": om[:1], "b": om[1:2], "c": om[2:]}[kind], float)


def objective(kind: str, x, pr: dict) -> tuple:
    """f = mean_P [RV/F − ln(RV/F) − 1] + λ_L Σ (ω x)², градиент: mean_P (1 − RV/F)·∂lnF/∂x + 2 λ_L ω² x. kind: j (a, b), a (b ≡ 0), b (a ≡ 0), c (F = RG·e^{c} на информативных)."""
    x = np.asarray(x, float)
    a, b = {"j": (x[0], x[-1]), "a": (x[0], 0.0), "b": (0.0, x[0]), "c": (0.0, 0.0)}[kind]
    lnF, dF = pair_terms(pr["Ms"], pr["P"], a, b, pr["top"], kind in ("j", "a"), kind in ("j", "b"))
    G = {"j": dF, "a": dF[:, :1], "b": dF[:, 1:], "c": pr["inf"][:, None]}[kind]
    if kind == "c":
        lnF = lnF + x[0] * pr["inf"]
    u = pr["lnrv"] - lnF
    w = _w(kind, pr["om"])
    f = float(np.mean(np.exp(u) - u - 1.0) + LAM_L * np.sum((w * x) ** 2))
    return f, np.mean((1.0 - np.exp(u))[:, None] * G, axis=0) + 2.0 * LAM_L * w ** 2 * x


def _bounds(kind: str, om: tuple) -> list:
    return [(0.0, 0.0) if wi == 0.0 else bd for bd, wi in zip(BOUND[kind], _w(kind, om))]      # ω = 0 → параметр закреплён в 0 (правило Б10)


def kkt(kind: str, x, pr: dict, bnd: list | None = None) -> tuple:
    """Условие оптимальности с пределами (разд. 4 п. 5) -> (ok, метка grad / kink / bound). Внутренняя координата: |∂f| ≤ 1e-8 либо излом (∂f слева ≤ 1e-8, справа ≥ −1e-8; односторонние
    производные — аналитический градиент в x ∓ 1e-9); на нижнем пределе ∂f ≥ −1e-8, на верхнем ∂f ≤ 1e-8; закреплённая координата — условий нет."""
    x, bnd = np.asarray(x, float), bnd or _bounds(kind, pr["om"])
    g, lab = objective(kind, x, pr)[1], "grad"
    for i, (lo, hi) in enumerate(bnd):
        e = np.eye(len(x))[i] * DH
        if lo == hi:
            lab = "bound"
        elif x[i] <= lo + 1e-12 or x[i] >= hi - 1e-12:
            if (g[i] < -TOL_KKT) if x[i] <= lo + 1e-12 else (g[i] > TOL_KKT):
                return False, "bound"
            lab = "bound"
        elif abs(g[i]) > TOL_KKT:
            if not (objective(kind, x - e, pr)[1][i] <= TOL_KKT and objective(kind, x + e, pr)[1][i] >= -TOL_KKT):
                return False, "kink"
            lab = lab if lab == "bound" else "kink"
    return True, lab


def _start(kind: str, r: int, bnd: list) -> np.ndarray:
    z = np.zeros(2) if r == 0 else np.random.default_rng(1000 + r).normal(0.0, SD_START, 2)      # старты Б10 (`b10_model._b0`)
    z = {"j": z, "a": z[:1], "b": z[1:], "c": z[:1]}[kind]
    return np.array([min(max(v, lo), hi) for v, (lo, hi) in zip(z, bnd)])


def _lbfgs(kind: str, x0: np.ndarray, bnd: list, pr: dict) -> np.ndarray:
    x = x0
    for _ in range(RESTARTS):      # перезапуск из достигнутой точки сбрасывает приближение гессиана (S-RL1, № 201)
        x1 = minimize(lambda v: objective(kind, v, pr), x, jac=True, method="L-BFGS-B", bounds=bnd, options=dict(maxiter=MAXITER, ftol=FTOL, gtol=GTOL)).x
        done, x = bool(np.array_equal(x1, x)), x1
        if done:
            break
    return x


def _coord_root(kind: str, x: np.ndarray, i: int, lo: float, hi: float, pr: dict) -> np.ndarray:
    """Корень производной по координате i (остальные закреплены): скобка удвоением шага от 1e-7 против знака ∂f_i, затем `brentq`; нет смены знака до предела — точка на пределе.
    Излом по a (производная меняет знак скачком) берётся как смена знака."""
    def g(t):
        y = x.copy()
        y[i] = t
        return objective(kind, y, pr)[1][i]
    t0 = x[i]
    g0 = g(t0)
    if g0 == 0.0:
        return x
    sgn, s, y = (-1.0 if g0 > 0 else 1.0), 1e-7, x.copy()
    while True:
        t = min(max(t0 + sgn * s, lo), hi)
        if g(t) * g0 <= 0.0:
            break
        if t in (lo, hi):
            y[i] = t
            return y
        s *= 2.0
    y[i] = brentq(g, min(t0, t), max(t0, t), xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=200) if t != t0 else t0
    return y


def _polish(kind: str, x0: np.ndarray, bnd: list, pr: dict) -> np.ndarray:
    """Доводка: циклы покоординатных корней производной (≤ SWEEPS) до выполнения `kkt` либо до неподвижной точки."""
    x = np.array(x0, float)
    for _ in range(SWEEPS):
        xs = x.copy()
        for i, (lo, hi) in enumerate(bnd):
            if lo != hi:
                x = _coord_root(kind, x, i, lo, hi, pr)
        if kkt(kind, x, pr, bnd)[0] or np.array_equal(x, xs):
            break
    return x


def _run(kind: str, r: int, x: np.ndarray, bnd: list, pr: dict) -> dict:
    f, g = objective(kind, x, pr)
    return dict(r=r, x=x, f=f, g=g, kkt=kkt(kind, x, pr, bnd))


def fit(kind: str, pr: dict) -> dict:
    """Б10: старты r ∈ `RL.SEEDS`; итог — минимум цели среди стартов, прошедших `kkt` (ничья в 1e-12 — меньший r). Если ни один не прошёл — доводка (↺ CARD разд. 4 п. 5):
    каждый старт доводится покоординатно (`_polish`), условие проверяется заново тем же `kkt`; ни один не прошёл и после — SystemExit.
    -> dict(x, start, f, f_starts, kkt, grad, ok_starts, x_starts, polished)."""
    bnd, runs = _bounds(kind, pr["om"]), []
    for r in RL.SEEDS:
        runs.append(_run(kind, r, _lbfgs(kind, _start(kind, r, bnd), bnd, pr), bnd, pr))
    for polished in (False, True):      # второй круг — доводка, только если ни один старт первого круга не прошёл `kkt`
        if polished:
            runs = [_run(kind, q["r"], _polish(kind, q["x"], bnd, pr), bnd, pr) for q in runs]
        ok = [q for q in runs if q["kkt"][0]]
        if ok:
            break
    if not ok:
        raise SystemExit("AB fit %s, месяц %d: ни один старт не выполнил условие оптимальности (max |∇f| %s) — отказ" % (kind, pr["k"], [float(np.max(np.abs(q["g"]))) for q in runs]))
    best = ok[0]
    for q in ok[1:]:
        if q["f"] < best["f"] - TIE:
            best = q
    return dict(x=best["x"], start=best["r"], f=best["f"], f_starts=[q["f"] for q in runs], kkt=best["kkt"][1], grad=best["g"], ok_starts=[q["kkt"][0] for q in runs], x_starts=[q["x"] for q in runs], polished=polished)
