"""W12-AG, проход переоценок (карточка `docs/otchety/harj_struct/W12/AG/CARD.md`, разд. 3–8; отличие — `W12/AG/DIFF.md`): обучаемая контекстная агрегация M10 во входном состоянии HAR-J канала C S-RCK.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD (после регистрации). Реальная RV t⁺ читается только в `run` после `w1_reg.require`; кадр проверок и синтетики несёт rv = NaN до подстановки цели мира.
Граф: бары дня s ≤ d 18:40 → q_k, признаки → score s_a (`wag_model`) → w = n·softmax → Ṽ_s → окна 1/5/22 → ΔH_d = Σ_k b^{K1}_{k,d}(ln Ṽ_k − ln RV_k) → C = C_S-RCK·e^{ΔH} →
X1 = B_mix^{1−π}·C^π (π пересчитывается PIT над новым C, `cm_layers.layers`) → W5 = X1·e^{βg} → F. Колонка F_fr = F_S-RCK·e^{π⁰ΔH} (π, β выпуска S-RCK) — уровень обучения.
Протокол: переоценка a — месяц включения (первый месяц окна M с ≥ 630 закрытыми парами, `r_walk.MIN_POOL`), далее первые торговые дни месяцев `SCHED`; пул — закрытые пары t⁺ ≤ D
(`r_loss.pool_of("CK")`, сторож); сетка Λ = {a = 0; 1e-2; 1e-3; 1e-4} (`LAMS`); блоки V₁…V₃ по 126 последних пар пула, T_b — пары раньше V_b (`r_walk.blocks`);
G_{λ,b} = mean_{V_b}[ℓ(Y, F_fr(â_{λ,b})) − ℓ(Y, F⁰)] (обычная QLIKE уровня F_fr); правило — `decide` = логика `r_walk.decide(G, "blocks")` (≥ 2 выигрыша из 3, ничья — больший λ, нет допущенных — a = 0);
финал — подгонка на всём пуле. Детерминировано (L-BFGS-B от a = 0), seeds процедуры нет. До включения и при a = 0 — F = S-RCK (копия: ΔH = 0 ⇒ C = C_S-RCK).
Ряды (`VARS`): ag1 — W12-AG1 (main, контекст и положение); age — W12-AGe (abl, w ≡ 1 тем же кодом; = S-RCK); agp — W12-AGp (ctrl, только положение); ago — W12-AGo (ctrl, порядок соседей разрушен).
API: `VARS`, `OUT`, `RCK`, `RCK_SHA`, `SCHED`; `frame(Y=None, prep=None, x_rv=None) -> dict`; `refit_bounds(Fr)`; `pool(Fr, a)`; `choose(Fr, P, mode)`; `fit_refit(Fr, a, b, mode)`;
`walk(Fr, var, positions=None) -> [(a, b, dict)]`; `assemble(Fr, var, parts, layers=True) -> DataFrame`; `run(var)` — только после регистрации; отказ при существующем выходе.
Запуск: python3 -W ignore -m models_v2.s18.wag_walk --run ag1|age|agp|ago (только после регистрации)"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import hashlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import cm_layers as CL  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wag_data as WD  # noqa: E402
from models_v2.s18 import wag_model as WM  # noqa: E402

ROOT = WD.ROOT
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
RCK_SHA = "97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81"
K1_SRC = (ROOT / "data/fwd/models/k1.parquet", ROOT / "data/fwd/models/new/k1.parquet")
ARCH_END = pd.Timestamp("2026-02-27")
OUT = ROOT / "data/regen/harj_struct/W12/AG"
VARS = {"ag1": dict(id="W12-AG1", mode="main"), "age": dict(id="W12-AGe", mode="eq"), "agp": dict(id="W12-AGp", mode="pos"), "ago": dict(id="W12-AGo", mode="ord")}
SCHED, NB = tuple(range(1, 13)), RW.NB      # помесячно, как R и все ряды канала C (`CARD.md` разд. 6: проход ≈ 15 с)
LAMS = (1e-2, 1e-3, 1e-4)      # сетка гребня по масштабу a (`CARD.md` разд. 5; калибровка разработки — seeds 73800…73814; сетка R (1e-1…1e-3) отвергнута: R²_shape 0,36–0,41)
_C: dict = {}


def _sha(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _base():
    """Окно M (`cm_layers.inputs`: x, gap) с rv := NaN, сохранённый S-RCK (C, F, π) и коэффициенты K1 дня d. Реальная RV t⁺ сюда не попадает."""
    if "base" not in _C:
        x, gap = CL.inputs()
        x = x.copy()
        x["rv"] = np.nan
        if _sha(RCK) != RCK_SHA:
            raise SystemExit("rck.parquet: sha ≠ %s" % RCK_SHA[:12])
        r = pd.read_parquet(RCK, columns=["d", "t_plus", "C", "F", "pi", "active"])
        if not (r["d"].to_numpy() == x["d"].to_numpy()).all() or not (r["t_plus"].to_numpy() == x["t_plus"].to_numpy()).all():
            raise SystemExit("rck и окно M: даты расходятся")
        cols = ["d", "target_date", "b0", "b_d", "b_w", "b_m", "b_J", "s2", "sigma2"]
        ka, kn = (pd.read_parquet(p, columns=cols) for p in K1_SRC)
        k = pd.concat([ka[ka["target_date"] <= ARCH_END], kn], ignore_index=True)
        k = x[["d"]].merge(k, on="d", how="left")
        if k["b_d"].isna().any() or not np.array_equal(k["sigma2"].to_numpy(float), x["K1"].to_numpy(float)):
            raise SystemExit("k1: нет коэффициентов или sigma2 ≠ K1 окна M")
        _C["base"] = (x, gap, r, k)
    return _C["base"]


def tensors(prep: dict, x: pd.DataFrame, r: pd.DataFrame, k: pd.DataFrame) -> dict:
    i, I5, I22 = WD.windows(prep["days"], prep["seg"], x["d"])
    rq = prep["rvq"]
    lnq = np.where(prep["M"] & (prep["Q"] > 0), np.log(np.where(prep["Q"] > 0, prep["Q"], 1.0)), -np.inf)
    t = lambda a, dt=WM.DT: torch.as_tensor(np.asarray(a), dtype=dt)
    perm = WM.perm_index(prep["n"], prep["days"])
    return dict(S=len(prep["days"]), M=t(prep["M"], torch.bool), lnq=t(lnq), n=t(prep["n"].astype(float)), perm=perm,
                Z={"main": t(WM.design(prep["X"])), "ord": t(WM.design(prep["X"], perm))},
                i=t(i, torch.long), I5=t(I5, torch.long), I22=t(I22, torch.long), bd=t(k["b_d"]), bw=t(k["b_w"]), bm=t(k["b_m"]),
                lrd=t(np.log(rq[i])), lrw=t(np.log(rq[I5].mean(1))), lrm=t(np.log(rq[I22].mean(1))), lnF0=t(np.log(r["F"].to_numpy(float))), pi0=t(r["pi"]))


def frame(Y=None, prep=None, x_rv=None) -> dict:
    """Кадр прохода. Y — цель пар (синтетика или реальная в `run`); x_rv — rv кадра для слоёв X1/W5 (по умолчанию = Y)."""
    x, gap, r, k = _base()
    prep = WD.load() if prep is None else prep
    key = ("T", prep.get("key", id(prep)))
    if key not in _C:
        _C.clear() if len(_C) > 4 else None
        _C["base"] = (x, gap, r, k)
        _C[key] = tensors(prep, x, r, k)
    xs = x.copy()
    Yv = np.full(len(x), np.nan) if Y is None else np.asarray(Y, float).copy()
    xs["rv"] = Yv if x_rv is None else np.asarray(x_rv, float)
    return dict(x=xs, gap=gap, d=pd.DatetimeIndex(x["d"]), tp=np.asarray(x["t_plus"], "datetime64[ns]"), CR=r["C"].to_numpy(float), F0=r["F"].to_numpy(float),
                pi0=r["pi"].to_numpy(float), k1=k, prep=prep, T=_C[key], Y=Yv, Yt=torch.as_tensor(Yv, dtype=WM.DT))


def pool(Fr, a: int) -> np.ndarray:
    P = RL.pool_of("CK", None, Fr["x"], a)
    if len(P) and not (Fr["tp"][P] <= np.datetime64(Fr["d"][a])).all():
        raise SystemExit("сторож: в пуле пара с t⁺ > D")
    return P


def refit_bounds(Fr) -> list:
    """[(a, b)]: до включения — (0, a_incl) без подгонки; далее переоценки — месяц включения и первые дни месяцев SCHED после него."""
    xd = Fr["d"]
    ms = YA.month_starts(xd)
    inc = next(a for a in ms if len(pool(Fr, a)) >= RW.MIN_POOL)
    pos = [inc] + [a for a in ms if a > inc and xd[a].month in SCHED]
    return [(0, inc)] + list(zip(pos, pos[1:] + [len(xd)]))


def zkey(mode: str) -> str:
    return "ord" if mode == "ord" else "main"


def decide(G: dict) -> tuple:
    """Правило `r_walk.decide(G, "blocks")` для сетки `LAMS` (там сетка зашита как `r_loss.GRID`): w_λ = #{b: G < 0}; допуск w ≥ 2 (`r_walk.MIN_W`); нет допущенных — 0.0 (a = 0);
    иначе λ* = argmax w, ничья — больший λ. Равенство логике `r_walk.decide` — `wag_chk --pre decide` (случайные G при сопоставлении сеток по порядку)."""
    w = {lam: sum(g < 0 for g in G[lam]) for lam in LAMS}
    ok = [lam for lam in LAMS if w[lam] >= RW.MIN_W]
    return (max(l for l in ok if w[l] == max(w[k] for k in ok)) if ok else 0.0), w


def choose(Fr, P, mode: str) -> tuple:
    """Блоки `r_walk.blocks`; G — обычная QLIKE уровня F_fr на V_b; правило — `decide` (логика `r_walk.decide(G, "blocks")`)."""
    T, Z, G = Fr["T"], Fr["T"]["Z"][zkey(mode)], {lam: [] for lam in LAMS}
    for Tb, Vb in RW.blocks(np.asarray(P), NB):
        st, sv = WM.Sub(T, Tb, Z), WM.Sub(T, Vb, Z)
        Y, lf0, pi = Fr["Y"][Vb], np.log(Fr["F0"][Vb]), Fr["pi0"][Vb]
        base = float(RL.ell(Y, lf0).mean())
        for lam in LAMS:
            a, _ = WM.fit(st, Fr["Yt"], lam, mode)
            G[lam].append(float(RL.ell(Y, lf0 + pi * WM.predict(a, sv)).mean()) - base)
    lam, w = decide(G)
    return lam, w, G


def _diag(a, Fr, rows, mode: str) -> dict:
    """Веса дней d строк `rows`: ln(Ṽ_d/RV_d), n_eff = n²/Σw², KL = (1/n)Σ w ln w, max w, доля последнего часа (6 баров) в Ṽ и в RV."""
    T = Fr["T"]
    di = T["i"][torch.as_tensor(rows, dtype=torch.long)].numpy()
    sub = WM.Sub(T, rows, T["Z"][zkey(mode)])
    w_all = WM.weights(a, sub)
    pos = {int(d): j for j, d in enumerate(sub.days.numpy())}
    w = w_all[[pos[int(d)] for d in di]]
    M, Q, n = T["M"].numpy()[di], np.exp(T["lnq"].numpy()[di]), T["n"].numpy()[di]
    last = M & (np.arange(53)[None, :] >= (n[:, None] - 6))
    V = (w * Q).sum(1)
    lw = np.where(M & (w > 0), np.log(np.where(w > 0, w, 1.0)), 0.0)
    return dict(lnV_d=np.log(V / Q.sum(1)), neff=n ** 2 / (w ** 2).sum(1), kl=(w * lw).sum(1) / n, wmax=w.max(1), close_V=(w * Q * last).sum(1) / V, close_RV=(Q * last).sum(1) / Q.sum(1))


def fit_refit(Fr, a: int, b: int, mode: str) -> dict:
    nan, rows = float("nan"), np.arange(a, b)
    out = dict(active=False, lam=nan, w=(nan,) * len(LAMS), G=np.full((len(LAMS), NB), nan), n_train=0, a=np.zeros(WM.NA), dh=np.zeros(b - a), dh_ord=None, diag=None, secs=0.0, nit=0)
    if a == 0:
        return out
    t0 = time.time()
    P = pool(Fr, a)
    out.update(active=True, n_train=len(P))
    if mode == "eq":
        out.update(lam=0.0)
        return out
    lam, w, G = choose(Fr, P, mode)
    out.update(lam=lam, w=tuple(w[k] for k in LAMS))
    for i, k in enumerate(LAMS):
        out["G"][i] = G[k]
    if lam > 0.0:
        Z = Fr["T"]["Z"][zkey(mode)]
        av, res = WM.fit(WM.Sub(Fr["T"], P, Z), Fr["Yt"], lam, mode)
        out.update(a=av, nit=int(res.nit), dh=WM.predict(av, WM.Sub(Fr["T"], rows, Z)), diag=_diag(av, Fr, rows, mode))
        if mode == "main":       # вмешательство при фиксированных a: соседи переставлены (диагностика, не ряд)
            out["dh_ord"] = WM.predict(av, WM.Sub(Fr["T"], rows, Fr["T"]["Z"]["ord"]))
    out["secs"] = time.time() - t0
    return out


def walk(Fr, var: str, positions=None, log: bool = False) -> list:
    mode, out = VARS[var]["mode"], []
    for a, b in refit_bounds(Fr):
        if positions is not None and a not in positions:
            continue
        res = fit_refit(Fr, a, b, mode)
        if log:
            print("%s %s: пар %d, λ* %s, w %s, %.1f с" % (var, Fr["d"][a].date(), res["n_train"], res["lam"], res["w"], res["secs"]), flush=True)
        out.append((a, b, res))
    return out


def assemble(Fr, var: str, parts: list, layers: bool = True) -> pd.DataFrame:
    n = len(Fr["d"])
    dh, act, lam, ntr = np.zeros(n), np.zeros(n, bool), np.full(n, np.nan), np.zeros(n, int)
    w, G, A = np.full((n, len(LAMS)), np.nan), np.full((n, len(LAMS) * NB), np.nan), np.zeros((n, WM.NA))
    dg = {k: np.full(n, np.nan) for k in ("lnV_d", "neff", "kl", "wmax", "close_V", "close_RV")}
    dho, rr = np.full(n, np.nan), np.full(n, np.datetime64("NaT"), "datetime64[ns]")
    for a, b, r in parts:
        dh[a:b], act[a:b], lam[a:b], ntr[a:b], w[a:b], G[a:b], A[a:b] = r["dh"], r["active"], r["lam"], r["n_train"], np.asarray(r["w"], float), r["G"].ravel(), r["a"]
        rr[a:b] = np.datetime64(Fr["d"][a]) if r["active"] else np.datetime64("NaT")
        if r["diag"] is not None:
            for k in dg:
                dg[k][a:b] = r["diag"][k]
        if r["dh_ord"] is not None:
            dho[a:b] = r["dh_ord"]
    C = Fr["CR"] * np.exp(dh)
    df = pd.DataFrame(dict(d=Fr["d"].to_numpy(), t_plus=Fr["tp"], rv=Fr["Y"], C_R=Fr["CR"], C=C, F0=Fr["F0"], pi0=Fr["pi0"], dH=dh, F_fr=Fr["F0"] * np.exp(Fr["pi0"] * dh)))
    if layers:
        lay = CL.layers(Fr["x"], C, Fr["gap"])
        df["X1"], df["F"], df["pi"], df["beta_gap"] = lay["X1_V"].to_numpy(), lay["F"].to_numpy(), lay["pi"].to_numpy(), lay["beta_gap"].to_numpy()
    df["active"], df["lam"], df["n_train"], df["refit_AG"] = act, lam, ntr, rr
    for i, lam in enumerate(LAMS):
        df["w_%g" % lam] = w[:, i]
        for bb in range(NB):
            df["G_%g_b%d" % (lam, bb + 1)] = G[:, i * NB + bb]
    for j in range(WM.NA):
        df["a%d" % j] = A[:, j]
    for k, v in dg.items():
        df[k] = v
    if VARS[var]["mode"] == "main":
        df["dH_ordfix"] = dho
    return df


def real_rv() -> np.ndarray:
    """Реальная RV t⁺ окна M — только для `run` после регистрации."""
    from models_v2.s16 import x1_w3_core as C
    x = C.load()
    if not (x["d"].to_numpy() == _base()[0]["d"].to_numpy()).all():
        raise SystemExit("окно M: даты расходятся")
    return x["rv"].to_numpy(float)


def run(var: str) -> pd.DataFrame:
    if var not in VARS:
        raise SystemExit("неизвестный вариант %r" % var)
    REG.require("AG", VARS[var]["id"])          # сторож «реестр до прогона» — до чтения данных
    p = OUT / ("%s.parquet" % VARS[var]["id"])
    if p.exists():
        raise SystemExit("%s существует — повторная запись отказана" % p)
    Fr = frame(real_rv())
    df = assemble(Fr, var, walk(Fr, var, log=True))
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("F не конечен или ≤ 0 — запись отказана")
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / ("%s.parquet.tmp" % VARS[var]["id"])
    df.to_parquet(tmp, index=False)
    tmp.replace(p)
    return df


if __name__ == "__main__":
    if "--run" in sys.argv:
        v, t0 = sys.argv[sys.argv.index("--run") + 1], time.time()
        print("%s: записано %d строк, %.0f с" % (v, len(run(v)), time.time() - t0))
    else:
        raise SystemExit("укажите --run ag1|age|agp|ago (только после регистрации); проверки — wag_chk")
