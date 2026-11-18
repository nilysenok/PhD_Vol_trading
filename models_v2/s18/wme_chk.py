"""W12-ME, проверки до расчёта и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W12/ME/CARD.md` разд. 7; гейты `W12/ME/GATES.md`; seeds — `W12/ME/SEEDS.md`). Образец — `wz_chk` (его код не меняется).
Только синтетика: реальные календарь, входы памяти (RV, J сессий ≤ d), K1, cfg8, C-K, выпущенные π, β и F⁰ = S-RCK; цель t⁺ — синтетическая (`wme_syn`), реальная RV t⁺ не читается ни одной проверкой.
Внутренние проверки сверяют путь `wme_model` / `wme_walk` с **независимой** записью (numpy, структурная форма ln F, свои фильтры и окна из дневного ряда), а не с той же функцией (классы № 195, 196).
- `--pre` (seeds разработки 74030…74034): inputs, nest (вложение θ = 0 ⇒ S-RCK, H ≡ K1, 𝓜_K, окна), indep (numpy-запись), grad (autograd против разностей; мутант оторванной нормировки; нули градиента в θ = 0),
  pit (боевой `fit_month`: порча будущего, мутанты «закрыто + 1», «стандартизация по всей выборке», «лаг из завтрашней сессии»), scan (`w1_guard.team_scan("ME")`), reg (REG.json по правилам `w1_reg_w2`).
- `--smoke` — тот же код условий допуска на seeds разработки (74100…74149, 74200…74219, 74300…74309, 74400…74409); проверка исполнимости, **не допуск**, ничего не пишет.
- `--lock-test` — замок и единственность допуска на временных путях scratchpad `w12/me/lock/`; боевые `W12/ME/ADMIT.*` не трогаются.
- `--admit` — **один запуск после фиксации**: при `ADMIT.lock` или `ADMIT.json` — отказ до расчёта; без подключения W12 (команда ME) в таблице волн — отказ до расчёта; иначе замок (`"v": "wme-lock-1"`: время, seeds, sha файлов и отдельно замыкания)
  до первого расчёта, не снимается; затем `--pre` + условия на seeds 65000…; результат — `ADMIT.json`. До замка — сверка с эталоном `FREEZE.json` по каждому файлу `FILES_FIX` и замыкания отдельно;
  нет эталона или любое расхождение — отказ, ничего не записано (класс № 192).
- `--freeze` — эталон sha при фиксации (запускает координатор): `FREEZE.json` (`"v": "wme-freeze-1"`: время, sha файлов `FILES_FIX` и отдельно замыкания импортов, вкл. ленивые `a_feat`, `wk_syn`);
  повторная запись или запись при `ADMIT.*` — отказ.
Условия допуска (обязательные): A-B8 (ME1, ME1a: среднее c_s по 5 нулевым ≤ 0,50 %), A-B8w (то же по 50), A-NZ (ME1, мир памяти: доля оракула ≥ 0,40 и q̄ < q̄_F⁰), A-MV (ME1: движение фильтров и отличие от ME1a), A-F, всё из `--pre`.
Диагностика (печать, не условие): A-SH, мир «верен HAR-J», стресс, ME1u.
Запуск: python3 -W ignore -m models_v2.s18.wme_chk --pre | --smoke | --lock-test | --freeze | --admit"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from models_v2.s18 import cm_model as CM  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w1_reg_w2 as RW2  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wme_data as MD  # noqa: E402
from models_v2.s18 import wme_model as M  # noqa: E402
from models_v2.s18 import wme_syn as SY  # noqa: E402
from models_v2.s18 import wme_walk as W  # noqa: E402

ROOT = MD.ROOT
OUTD = ROOT / "docs/otchety/harj_struct/W12/ME"
ADMIT, LOCK = OUTD / "ADMIT.json", OUTD / "ADMIT.lock"
FREEZE = OUTD / "FREEZE.json"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w12/me")
assert SCR == MD.SCR
B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.25
MV_ON, MV_MOVE, MV_LOGIT, MV_SD = 0.25, 0.50, 0.05, 0.002
TOL_NEST, TOL_IND, TOL_FD, MUT_FD = 1e-12, 1e-10, 1e-6, 1e-3
PRE_TH, PRE_GRAD, PRE_PIT, PRE_CORR, PRE_MUT = 74030, 74031, 74032, 74033, 74034
_ADM = [s for s in range(65000, 66000) if s != 65536]
CFG = {
    "admit": dict(null=tuple(range(65000, 65050)), mem=tuple(range(65100, 65120)), har=tuple(range(65200, 65210)), stress=tuple(range(65300, 65310))),
    "smoke": dict(null=tuple(range(74100, 74150)), mem=tuple(range(74200, 74220)), har=tuple(range(74300, 74310)), stress=tuple(range(74400, 74410))),
    "lock": dict(null=(74500, 74501), mem=(74510,), har=(74520,), stress=(74530,)),
}
assert all(s in _ADM for v in CFG["admit"].values() for s in v)
N_B8, N_U = 5, 5
MAIN, TWO = "ME1", ("ME1", "ME1a")
ROLES = {"W12-ME1": "main", "W12-ME1a": "abl", "W12-ME1u": "ctrl"}
FILES_FIX = ["models_v2/s18/%s.py" % m for m in ("wme_data", "wme_model", "wme_walk", "wme_syn", "wme_chk")] + \
            ["docs/otchety/harj_struct/W12/ME/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "GATES.md", "SEEDS.md", "RISKS.md")]
_C = {}


def _F():
    if "F" not in _C:
        from models_v2.s18 import a_feat as AF
        _C["F"] = AF.build_sber()
    return _C["F"]


def _T() -> tuple:
    if "T" not in _C:
        _C["T"] = MD.tables()
    return _C["T"]


def _I():
    if "I" not in _C:
        _C["I"] = MD.build(_F(), *_T())
    return _C["I"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name)) -> dict:
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK, WFD.FEAT, ROOT / "data/fwd/models/k1.parquet", ROOT / "data/fwd/models/new/k1.parquet", ROOT / "data/fwd/models/cfg8.parquet",
          ROOT / "data/fwd/models/new/cfg8.parquet", ROOT / "data/regen/harj_deep/E1/x1.parquet", ROOT / "data/fwd/models/new/x1.parquet", ROOT / "data/regen/harj_x1/W5/w5g.parquet"]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W12/ME существуют"] = str(MD.OUT.exists())
    return out


def closure() -> dict:
    base = ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, ROOT): _sha(ROOT / os.path.relpath(f, ROOT)) for f in fs}
    out.update({os.path.relpath(p, ROOT): _sha(p) for p in (WFD.RCK, WFD.FEAT)})
    return out


def connected() -> bool:
    return "W12" in GU.WAVE_TEAMS and "ME" in tuple(GU.WAVE_TEAMS["W12"])


# ---------- независимая запись (numpy, структурная форма) ----------

def _tabs() -> dict:
    if "tabs" in _C:
        return _C["tabs"]
    k1, cfg, rck, feat = _T()
    full = pd.read_parquet(WFD.RCK, columns=["d", "beta_gap", "refit_date"])
    w5 = pd.read_parquet(ROOT / "data/regen/harj_x1/W5/w5g.parquet", columns=["d", "gap"])
    x1 = pd.concat([pd.read_parquet(ROOT / p, columns=["d", "M"]) for p in ("data/regen/harj_deep/E1/x1.parquet", "data/fwd/models/new/x1.parquet")]).set_index("d")
    dd = pd.DatetimeIndex(rck["d"])
    F = _F()
    k, c, f = k1.set_index("d").reindex(dd), cfg.set_index("d").reindex(dd), feat.reindex(dd)
    on = (w5["gap"].to_numpy() == 1) & full["refit_date"].notna().to_numpy()
    _C["tabs"] = dict(r=F.dates.get_indexer(dd), pos=F.pos[F.dates.get_indexer(dd)], rv=F.rv, j=F.j, rv_w=F.rv_w, rv_m=F.rv_m, s2=k["sigma2"].to_numpy(float),
                      bw=k["b_w"].to_numpy(float), bm=k["b_m"].to_numpy(float), w=c["w"].to_numpy(float), m=(c["G"] - c["w"] * c["ell"]).to_numpy(float),
                      lnB=np.log(x1["M"].reindex(dd).to_numpy(float)), bg=np.where(on, full["beta_gap"].to_numpy(float), 0.0), pi=rck["pi"].to_numpy(float),
                      th=rck[list(MD.TH_R)].to_numpy(float), Hc=f["Hc"].to_numpy(float), Hp=f["Hp"].to_numpy(float), sc=f["sc"].to_numpy(float), sp=f["sp"].to_numpy(float),
                      zc=np.log(f["c"].to_numpy(float) / f["c_m"].to_numpy(float)), zp=np.log(f["p"].to_numpy(float) / f["p_m"].to_numpy(float)), F0=rck["F"].to_numpy(float))
    return _C["tabs"]


def _np_filters(th) -> tuple:
    a5, a22, c = np.asarray(th[7:12]), np.asarray(th[12:16]), np.asarray(th[16:19])
    k5 = np.exp(a5) / np.exp(a5).sum()
    nb = np.array([5, 5, 5, 7])
    om = nb * np.exp(a22) / (nb * np.exp(a22)).sum()
    k22 = np.array([om[0] / 5] * 5 + [om[1] / 5] * 5 + [om[2] / 5] * 5 + [om[3] / 7] * 7)
    return k5, k22, c


def np_lnf(th, var: str, stats=None, sel=None) -> np.ndarray:
    """Независимая запись: окна из дневного ряда по строкам сессий, структурная форма ln F = (1 − π) ln B + π ln(cfg8'·𝓜_K(cfg8')) + β·g."""
    T = _tabs()
    sel = np.arange(len(T["r"])) if sel is None else np.asarray(sel)
    r, pos, rv, j = T["r"][sel], T["pos"][sel], T["rv"], T["j"]
    if var == "ME1u":
        u = np.column_stack([np.log(rv[r - l]) for l in range(22)] + [np.log1p(j[r - l]) for l in range(5)])
        u = (u - stats[0]) / stats[1]
        W_, c_, v_, b_ = th[:216].reshape(8, 27), th[216:224], th[224:232], th[232]
        lnH = b_ + np.tanh(u @ W_.T + c_) @ v_
    else:
        th = np.where(np.arange(19) >= 7, 0.0, th) if var == "ME1a" else np.asarray(th)
        k5, k22, c = _np_filters(th)
        Mw = sum(k5[l] * rv[r - l] for l in range(5))
        Mw0 = sum(rv[r - l] for l in range(5)) / 5.0
        mm = lambda rows, k: sum(k[l] * rv[rows - l] for l in range(22))
        av = np.stack([pos >= 22 * m + 21 for m in range(3)], 1)
        tap = np.stack([np.where(av[:, m], mm(np.maximum(r - 22 * m, 21), k22), 0.0) for m in range(3)], 1)
        tap0 = np.stack([np.where(av[:, m], mm(np.maximum(r - 22 * m, 21), np.full(22, 1 / 22)), 0.0) for m in range(3)], 1)
        e = np.exp(c - c.max()) * av
        Mq = (e / e.sum(1, keepdims=True) * tap).sum(1)
        Jw = sum(k5[l] * j[r - l] for l in range(5))
        d = th[:7]
        dh = (d[0] + d[1] * np.log(rv[r]) + (T["bw"][sel] + d[2]) * np.log(Mw) - T["bw"][sel] * np.log(Mw0) + (T["bm"][sel] + d[3]) * np.log(tap[:, 0]) - T["bm"][sel] * np.log(tap0[:, 0])
              + d[4] * np.log1p(j[r]) + d[5] * np.log1p(Jw) + d[6] * (np.log(Mq) - np.log(tap0[:, 0])))
        lnH = np.log(T["s2"][sel]) + dh
    w = T["w"][sel]
    lc8 = (1 - w) * lnH + w * T["lnB"][sel] + T["m"][sel]
    t = T["th"][sel]
    ec = t[:, 0] * (np.log(T["Hc"][sel]) - np.log(T["sc"][sel]) - lc8) + t[:, 2] + t[:, 4] * T["zc"][sel]
    ep = t[:, 1] * (np.log(T["Hp"][sel]) - np.log(T["sp"][sel]) - lc8) + t[:, 3] + t[:, 5] * T["zp"][sel]
    lmk = np.log(1 + T["sc"][sel] * np.expm1(ec) + T["sp"][sel] * np.expm1(ep))
    return (1 - T["pi"][sel]) * T["lnB"][sel] + T["pi"][sel] * (lc8 + lmk) + T["bg"][sel]


def _rand_th(rng, var: str) -> np.ndarray:
    if var == "ME1u":
        return rng.normal(0.0, 0.3, M.NP_U)
    th = np.concatenate([np.clip(rng.normal(0.0, 0.3, 7), -1, 1), rng.normal(0.0, 1.0, 12)])
    return th


# ---------- проверки ----------

def k_inputs() -> list:
    I, bad = _I(), []
    ms = W.months(I)
    act = [(a, b) for a, b in ms if len(W.pool(I, a)) >= W.MIN_POOL]
    nd = sum(b - a for a, b in act)
    print("inputs: пар %d; месяцев %d, активных %d (с %s), активных дат %d; отводы квартала 1/2 у %d/%d пар; доля J_d = 0 %.3f"
          % (len(I.d), len(ms), len(act), str(I.d[act[0][0]])[:10], nd, int(I.ok[:, 1].sum()), int(I.ok[:, 2].sum()), float(np.mean(I.jl[:, 0] == 0))))
    bad += [] if (len(I.d), len(ms), len(act), nd, str(I.d[act[0][0]])[:10]) == (2198, 106, 75, 1549, "2020-08-03") else ["число пар / месяцев / активных ≠ 2198 / 106 / 75 / 1549 с 2020-08-03"]
    return bad


def k_nest() -> list:
    I, T, bad = _I(), _tabs(), []
    V = M.View(I, None, np.arange(len(I.d)))
    out = {}
    for var in TWO:
        z = torch.zeros(M.NP, dtype=torch.float64)
        out["%s: max |Δh(0)|" % var] = float(torch.max(torch.abs(M.dh(z, V, var))))
        out["%s: max |F(0)/F_RCK − 1|" % var] = float(np.max(np.abs(np.exp(M.lnf(z, V, var).numpy()) / I.F0 - 1.0)))
    out["ln 𝓜_K(cfg8) против ln(C_RCK/cfg8)"] = float(np.max(np.abs(V.mk0.numpy() - (I.lnc_rck - I.lnc8))))
    data = CM.Data(rv=np.ones(len(I.d)), c8=np.exp(I.lnc8), Hc=T["Hc"], Hp=T["Hp"], sc=T["sc"], sp=T["sp"], su=np.ones(len(I.d)), zc=T["zc"], zp=T["zp"], labc=np.ones(len(I.d)), labp=np.ones(len(I.d)))
    mk = np.empty(len(I.d))
    for key in np.unique(I.thr, axis=0):
        s = np.flatnonzero((I.thr == key).all(1))
        mk[s] = np.log(CM.forward(torch.as_tensor(key), data.view(s), "CK")["M"].numpy())
    out["ln 𝓜_K: wme_model.lnmk против cm_model.forward (θ_R по месяцам)"] = float(np.max(np.abs(mk - V.mk0.numpy())))
    r = I.sess_row
    out["M_w(0) против rv_w (отн.)"] = float(np.max(np.abs(np.exp(V.mw0.numpy()) / T["rv_w"][r] - 1)))
    out["M_m(0) против rv_m (отн.)"] = float(np.max(np.abs(np.exp(V.mm0.numpy()) / T["rv_m"][r] - 1)))
    out["структурная форма ln F(0) против ln F_RCK"] = float(np.max(np.abs(np_lnf(np.zeros(M.NP), "ME1") - np.log(T["F0"]))))
    for k, v in out.items():
        print("nest: %s = %.2e" % (k, v))
        bad += [] if v <= TOL_NEST else ["nest %s = %.2e > %.0e" % (k, v, TOL_NEST)]
    bad += [] if out["ME1: max |Δh(0)|"] == 0.0 and out["ME1a: max |Δh(0)|"] == 0.0 else ["Δh(0) не точный ноль"]
    return bad


def k_indep() -> list:
    I, bad = _I(), []
    rng = np.random.default_rng(PRE_TH)
    for var in M.VARS:
        for i in range(3):
            th = _rand_th(rng, var)
            sel = np.arange(len(I.d))
            st = M.stats_of(I, np.arange(900)) if var == "ME1u" else None
            V = M.View(I, None, sel, st)
            a = M.lnf(torch.as_tensor(th), V, var).numpy()
            b = np_lnf(th, var, st)
            e = float(np.max(np.abs(a - b)))
            print("indep: %s, θ №%d: max |ln F torch − ln F numpy| = %.2e; sd(ln F − ln F_RCK) = %.3f" % (var, i, e, float(np.std(a - I.lnf_rck))))
            bad += [] if e <= TOL_IND else ["indep %s №%d: %.2e > %.0e" % (var, i, e, TOL_IND)]
    return bad


def _fd(fun, x, h=1e-6) -> np.ndarray:
    g = np.empty(len(x))
    for i in range(len(x)):
        e = np.zeros(len(x))
        e[i] = h
        g[i] = (fun(x + e) - fun(x - e)) / (2 * h)
    return g


def _grad(th, V, var, lam=1e-3) -> tuple:
    v = torch.as_tensor(th).clone().requires_grad_(True)
    f = M.loss(v, V, var, lam)
    f.backward()
    return float(f), v.grad.numpy().copy()


def k_grad() -> list:
    I, bad = _I(), []
    Y = SY.null(I, PRE_GRAD)
    sel = np.arange(900)
    rng = np.random.default_rng(PRE_GRAD)
    for var, idx in (("ME1", np.arange(M.NP)), ("ME1a", np.arange(7)), ("ME1u", rng.choice(M.NP_U, 25, replace=False))):
        V = M.View(I, Y, sel, M.stats_of(I, sel) if var == "ME1u" else None)
        th = _rand_th(rng, var)
        if var == "ME1a":
            th[7:] = 0.0
        g = _grad(th, V, var)[1]

        def fun(x):
            full = th.copy()
            full[idx] = x
            return float(M.loss(torch.as_tensor(full), V, var, 1e-3))
        fd = _fd(fun, th[idx])
        e = float(np.max(np.abs(g[idx] - fd) / np.maximum(np.abs(fd), 1e-8)))
        print("grad: %s — autograd против центральных разностей (%d компонент): max отн. %.2e" % (var, len(idx), e))
        bad += [] if e <= TOL_FD else ["grad %s: %.2e > %.0e" % (var, e, TOL_FD)]
    V = M.View(I, Y, sel)
    th = _rand_th(rng, "ME1")
    orig = M.filters

    def detached(a5, a22):
        k5 = torch.exp(a5) / torch.exp(a5).sum().detach()
        return k5, orig(a5, a22)[1]
    M.filters = detached
    try:
        g = _grad(th, V, "ME1")[1]
        fd = _fd(lambda x: float(M.loss(torch.as_tensor(np.concatenate([th[:7], x, th[12:]])), V, "ME1", 1e-3)), th[7:12])
    finally:
        M.filters = orig
    e = float(np.max(np.abs(g[7:12] - fd) / np.maximum(np.abs(fd), 1e-8)))
    print("grad: мутант «оторванная нормировка softmax недели» — расхождение %.2e (ловится, если > %.0e)" % (e, MUT_FD))
    bad += [] if e > MUT_FD else ["мутант оторванной нормировки не пойман"]
    g0 = _grad(np.zeros(M.NP), V, "ME1", 0.1)[1]
    zero = [M.names("ME1")[i] for i in range(M.NP) if g0[i] == 0.0]
    print("gate: в θ = 0 (K1) нулевые компоненты градиента ME1: %s; |∂L/∂δ_q| = %.2e, |∂L/∂δ_Jw| = %.2e, min |∂L/∂a5| = %.2e, min |∂L/∂a22| = %.2e"
          % (zero or "нет", abs(g0[6]), abs(g0[5]), float(np.min(np.abs(g0[7:12]))), float(np.min(np.abs(g0[12:16])))))
    bad += [] if set(zero) <= {"c_0", "c_1", "c_2"} and g0[6] != 0.0 and g0[5] != 0.0 else ["gate: нулевой градиент вне c или нулевой gate δ_q/δ_Jw при ненулевой ветви"]
    return bad


def _corrupt_I(day) -> object:
    return MD.build(MD.corrupt_after(_F(), day, np.random.default_rng(PRE_CORR)), *_T())


def _shift_F(F):
    """Мутант «лаг из завтрашней сессии»: значение строки s — сессия s + 1 (вход дня d знает RV, J сессии t⁺); сдвиг индексом, без переноса."""
    import copy
    G = copy.copy(F)
    G.rv, G.j = np.append(F.rv[1:], F.rv[-1]), np.append(F.j[1:], F.j[-1])
    return G


def k_pit() -> list:
    I, bad = _I(), []
    Y = SY.null(I, PRE_PIT)
    ms = W.months(I)
    starts = [a for a, b in ms]
    picks = [next(a for a in starts if str(I.d[a]) >= "2020-08-03"), next(a for a in starts if str(I.d[a]) >= "2023-06-01")]
    for var in M.VARS:
        for a in picks:
            b = dict(ms)[a]
            D, P, days = I.d[a], W.pool(I, a), np.arange(a, b)
            r0 = W.fit_month(I, Y, P, days, var)
            Y2 = np.where(I.tp > D, Y * np.exp(np.random.default_rng(PRE_CORR).normal(0, 1, len(Y))), Y)
            r1 = W.fit_month(_corrupt_I(D), Y2, P, days, var)
            same = r0["theta"].tobytes() == r1["theta"].tobytes() and r0["lam"] == r1["lam"] and r0["lnF"][0] == r1["lnF"][0]
            k = len(days) // 2
            r2 = W.fit_month(_corrupt_I(I.d[days[k]]), Y2, P, days, var)
            same_k = r0["lnF"][k] == r2["lnF"][k] and r0["lnF"][:k + 1].tobytes() == r2["lnF"][:k + 1].tobytes()
            print("pit %s %s: θ, λ*, прогноз дня D при порче сессий > D и целей t⁺ > D — побитно %s; прогнозы дней ≤ d_k при порче сессий > d_k — побитно %s (λ* %s)"
                  % (var, str(D)[:10], same, same_k, r0["lam"]))
            bad += [] if same and same_k else ["pit %s %s" % (var, str(D)[:10])]
    a = picks[1]
    b, D = dict(ms)[a], I.d[a]
    P, days = W.pool(I, a), np.arange(a, dict(ms)[a])
    nxt = int(np.flatnonzero(I.tp > D)[0])
    try:
        W.fit_month(I, Y, np.append(P, nxt), days, "ME1")
        bad.append("мутант «закрыто + 1» не отказан")
    except SystemExit as e:
        print("pit: мутант «закрыто + 1» (пара t⁺ = %s в пуле D = %s) отказан: %s" % (str(I.tp[nxt])[:10], str(D)[:10], e))
    allv = np.arange(len(I.d))
    mut = lambda I_, Y_, sel, fitsel, var: M.View(I_, Y_, sel, M.stats_of(I_, allv))
    r0 = W.fit_month(I, Y, P, days, "ME1u", view=mut)
    r1 = W.fit_month(_corrupt_I(D), Y, P, days, "ME1u", view=mut)
    caught = r0["theta"].tobytes() != r1["theta"].tobytes()
    print("pit: мутант «стандартизация ME1u по всей выборке» — θ меняется от порчи будущего (пойман): %s" % caught)
    bad += [] if caught else ["мутант полновыборочной стандартизации не пойман"]
    th = _rand_th(np.random.default_rng(PRE_MUT), "ME1")
    for D_ in (I.d[picks[0]], D):
        dD = np.flatnonzero(I.d == D_)
        Fc = MD.corrupt_after(_F(), D_, np.random.default_rng(PRE_CORR))
        lf = lambda I_: M.lnf(torch.as_tensor(th), M.View(I_, None, dD), "ME1").numpy()
        honest = lf(I).tobytes() == lf(MD.build(Fc, *_T())).tobytes()
        caught = lf(MD.build(_shift_F(_F()), *_T())).tobytes() != lf(MD.build(_shift_F(Fc), *_T())).tobytes()
        print("pit %s: прогноз дня D при фиксированном случайном θ (ME1) — честный путь не меняется от порчи сессий > D: %s; мутант «лаг из завтрашней сессии» меняется (пойман): %s"
              % (str(D_)[:10], honest, caught))
        bad += [] if honest and caught else ["прогноз при фиксированном θ: честный %s, мутант пойман %s (%s)" % (honest, caught, str(D_)[:10])]
    a0 = picks[0]
    P0, days0, D0 = W.pool(I, a0), np.arange(a0, dict(ms)[a0]), I.d[a0]
    r0 = W.fit_month(MD.build(_shift_F(_F()), *_T()), Y, P0, days0, "ME1")
    r1 = W.fit_month(MD.build(_shift_F(MD.corrupt_after(_F(), D0, np.random.default_rng(PRE_CORR))), *_T()), Y, P0, days0, "ME1")
    caught = r0["lnF"][0] != r1["lnF"][0] or r0["theta"].tobytes() != r1["theta"].tobytes()
    print("pit: мутант «лаг из завтрашней сессии» на боевом fit_month %s (λ* %s) — прогноз дня D или θ меняется от порчи сессий > D (пойман): %s" % (str(D0)[:10], r0["lam"], caught))
    bad += [] if caught or r0["lam"] == 0.0 else ["мутант завтрашней сессии не пойман на боевом пути"]
    return bad


def k_scan() -> list:
    b = GU.team_scan("ME")
    print("scan: w1_guard.team_scan(\"ME\") — нарушений %d" % len(b))
    return b


def k_reg() -> list:
    p = OUTD / "REG.json"
    if not p.exists():
        return ["нет REG.json"]
    m = json.loads(p.read_text(encoding="utf-8"))
    bad = [] if m.get("team") == "ME" and m.get("card_sha256") == _sha(OUTD / "CARD.md") else ["REG.json: team ≠ ME или card_sha256 ≠ sha256 CARD.md"]
    try:
        rows, _, _, roles = RW2.rows_roles(m, _sha(p), "ME")
        got = {r[0]: (roles.get(r[0]) if isinstance(roles.get(r[0]), str) else roles.get(r[0], {}).get("role", "main")) for r in rows}
        bad += [] if got == ROLES else ["роли REG.json %s ≠ %s" % (got, ROLES)]
        print("reg: строки %s; роли %s" % ([r[0] for r in rows], got))
    except SystemExit as e:
        bad.append("REG.json по правилам w1_reg_w2: %s" % e)
    return bad


CHECKS = dict(inputs=k_inputs, nest=k_nest, indep=k_indep, grad=k_grad, pit=k_pit, scan=k_scan, reg=k_reg)


# ---------- синтетика допуска ----------

def _series(Y, var: str) -> tuple:
    I = _I()
    parts = W.walk(I, Y, var)
    return W.assemble(I, Y, var, parts), parts


def _q(Y, F, a) -> float:
    return KS.qlike(Y[a], F[a])


def _null(cfg: dict, res: dict) -> list:
    I, bad = _I(), []
    cost = {v: [] for v in M.VARS}
    for i, s in enumerate(cfg["null"]):
        Y = SY.null(I, s)
        for v in M.VARS:
            if v == "ME1u" and i >= N_U:
                continue
            df, _ = _series(Y, v)
            a, F = df["active"].to_numpy(), df["F"].to_numpy()
            cost[v].append(100.0 * (_q(Y, F, a) / _q(Y, I.F0, a) - 1.0))
            bad += [] if np.isfinite(F).all() and (F > 0).all() else ["A-F %s: нулевой мир seed %d" % (v, s)]
    for v, c in cost.items():
        c = np.array(c)
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else float("nan"),
                 sd5=float(c.std(ddof=1) / np.sqrt(nb)) if len(c) > 1 else float("nan"), first5_over=int((c[:nb] > B8_MAX).sum()), groups=len(g), groups_over=int((g > B8_MAX).sum()),
                 group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = r
        tag = "A-B8/A-B8w" if v in TWO else "справочно"
        print("%s %s: B8 (первые %d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f, sd среднего 5 %.3f; из первых 5 > %.2f — %d; групп по 5 > %.2f — %d из %d [%.3f; %.3f]"
              % (tag, v, nb, r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], r["sd5"], B8_MAX, r["first5_over"], B8_MAX, r["groups_over"], r["groups"], r["group_min"], r["group_max"]), flush=True)
        if v in TWO:
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 %s: %.3f %% > %.2f %%" % (v, r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w %s: %.3f %% > %.2f %%" % (v, r["mean_all"], B8_MAX)]
    return bad


def _world(cfg: dict, wn: str, res: dict) -> list:
    I, bad = _I(), []
    orc = SY.oracle(I, wn)
    lo = np.log(orc / I.F0)
    acc = {v: dict(q=[], q0=[], qo=[], sh=[], sdr=[], on=[], move=[], dif=[]) for v in M.VARS}
    lnF1 = {}
    for i, s in enumerate(cfg[wn]):
        Y = SY.WORLDS[wn](I, s)
        for v in M.VARS:
            if v == "ME1u" and (i >= N_U or wn in ("har", "stress")):
                continue
            df, parts = _series(Y, v)
            a, F = df["active"].to_numpy(), df["F"].to_numpy()
            bad += [] if np.isfinite(F).all() and (F > 0).all() else ["A-F %s: мир %s seed %d" % (v, wn, s)]
            la = np.log(F / I.F0)[a]
            A = acc[v]
            A["q"].append(_q(Y, F, a))
            A["q0"].append(_q(Y, I.F0, a))
            A["qo"].append(_q(Y, orc, a))
            if np.var(lo[a]) > 0:
                A["sh"].append(1.0 - float(np.var(la - lo[a])) / float(np.var(lo[a])))
                A["sdr"].append(float(np.std(la)) / float(np.std(lo[a])))
            act = [r for _, _, r in parts if r["active"]]
            on = [r for r in act if not r["theta0"]]
            A["on"].append(len(on) / max(len(act), 1))
            A["move"].append(np.mean([np.max(np.abs(r["theta"][7:19])) >= MV_LOGIT for r in on]) if on and v != "ME1u" else 0.0)
            lnF1[(v, s)] = np.log(F)
        if "ME1" in M.VARS and ("ME1", s) in lnF1 and ("ME1a", s) in lnF1:
            a = df["active"].to_numpy()
            acc["ME1"]["dif"].append(float(np.std((lnF1[("ME1", s)] - lnF1[("ME1a", s)])[a])))
    for v in M.VARS:
        A = acc[v]
        if not A["q"]:
            continue
        mv, m0, mo = float(np.mean(A["q"])), float(np.mean(A["q0"])), float(np.mean(A["qo"]))
        share = (m0 - mv) / (m0 - mo) if m0 != mo else float("nan")
        r = dict(n=len(A["q"]), q_F0=m0, q_orc=mo, q=mv, share_oracle=share, vs_F0_pct=100 * (mv / m0 - 1), orc_gain_pct=100 * (1 - mo / m0),
                 r2_shape=float(np.mean(A["sh"])) if A["sh"] else float("nan"), sd_ratio_min=float(np.min(A["sdr"])) if A["sdr"] else float("nan"),
                 months_on=float(np.mean(A["on"])), moved=float(np.mean(A["move"])), sd_me1_me1a=float(np.mean(A["dif"])) if A["dif"] else float("nan"))
        res["%s_%s" % (wn, v)] = r
        cond = wn == "mem" and v == MAIN
        print("%s [%s] %s (реализаций %d): доля оракула %.3f; к F⁰ %+.3f %% (оракул %+.3f %%); R²_shape %.3f (min sd-доля %.3f); месяцев θ ≠ 0 %.2f, из них с движением логитов %.2f; sd(ln F_ME1 − ln F_ME1a) %.4f"
              % ("A-NZ/A-MV" if cond else "диагностика", wn, v, r["n"], share, r["vs_F0_pct"], -r["orc_gain_pct"], r["r2_shape"], r["sd_ratio_min"], r["months_on"], r["moved"], r["sd_me1_me1a"]), flush=True)
        if cond:
            bad += [] if share >= NZ_MIN and mv < m0 else ["A-NZ ME1: доля %.3f < %.2f или не лучше F⁰" % (share, NZ_MIN)]
            bad += [] if r["months_on"] >= MV_ON and r["moved"] >= MV_MOVE and r["sd_me1_me1a"] >= MV_SD else ["A-MV ME1: θ ≠ 0 %.2f, движение %.2f, sd %.4f" % (r["months_on"], r["moved"], r["sd_me1_me1a"])]
    return bad


def syn(cfg: dict) -> tuple:
    res = {}
    bad = _null(cfg, res) + _world(cfg, "mem", res) + _world(cfg, "har", res) + _world(cfg, "stress", res)
    return bad, res


def _pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        t0 = time.time()
        b = f()
        out[k] = b
        print("%s: %s (%.0f с)" % (k, "ok" if not b else "FAIL " + "; ".join(b), time.time() - t0), flush=True)
    return out


def _shas() -> dict:
    return {"files": {f: _sha(ROOT / f) for f in FILES_FIX}, "closure": closure()}


def _frozen() -> dict:
    """sha для эталона и его сверки: `_shas()` после импорта ленивых зависимостей (`a_feat` из `_F`, `wk_syn` из `wme_walk.check`) — замыкание одинаково при `--freeze` и при `--admit` до замка."""
    from models_v2.s18 import a_feat, wk_syn  # noqa: F401
    return _shas()


def freeze_diff(path: Path = FREEZE) -> list:
    """Расхождения текущих sha с эталоном: каждый файл `FILES_FIX` и каждый файл замыкания сверяются отдельно (без слияния словарей, № 192); нет эталона — расхождение."""
    if not path.exists():
        return ["нет %s (эталон пишет `--freeze` при фиксации)" % path.name]
    fr = json.loads(path.read_text(encoding="utf-8"))
    if fr.get("v") != "wme-freeze-1" or set(fr.get("sha256", {})) != {"files", "closure"} or list(fr["sha256"]["files"]) != FILES_FIX:
        return ["%s: формат ≠ wme-freeze-1 или список файлов ≠ FILES_FIX" % path.name]
    cur, bad = _frozen(), []
    for part in ("files", "closure"):
        old, new = fr["sha256"][part], cur[part]
        bad += ["%s: %s %s" % (part, k, "нет в текущем дереве" if k not in new else "sha изменён") for k in old if new.get(k) != old[k]]
        bad += ["%s: %s нет в эталоне" % (part, k) for k in new if k not in old]
    return bad


def freeze(path: Path = FREEZE) -> int:
    """Эталон sha при фиксации; один раз, до допуска."""
    if path.exists() or (path.parent / ADMIT.name).exists() or (path.parent / LOCK.name).exists():
        raise SystemExit("%s или ADMIT.* уже есть — эталон один и пишется до допуска, отказ" % path.name)
    s = _frozen()
    miss = [f for f in FILES_FIX if s["files"][f] == "нет"]
    if miss:
        raise SystemExit("нет файлов фиксации %s — эталон не пишется" % miss)
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(json.dumps({"v": "wme-freeze-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sha256": s}, ensure_ascii=False, indent=1))
    print("эталон %s записан: файлов %d, замыкание %d" % (path.name, len(s["files"]), len(s["closure"])))
    return 0


def admit(cfg: dict, out: Path, lock: Path, pre=None) -> int:
    """Единственный допуск: отказ до расчёта при замке, результате или без подключения W12 (команда ME); боевой путь (`out == ADMIT`) — отказ до замка при отсутствии
    `FREEZE.json` или расхождении sha с ним; замок — до первого расчёта, не снимается. `pre` — подмена набора проверок (только `--lock-test`)."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if pre is None and not connected():
        raise SystemExit("W12 (команда ME) не подключена в таблице волн — допуск отказан до расчёта, замок не пишется")
    moved = freeze_diff(out.with_name(FREEZE.name)) if out == ADMIT else []
    if moved:
        raise SystemExit("sha кода/файлов ≠ эталону FREEZE.json (%d: %s) — допуск отказан до замка, ничего не записано" % (len(moved), "; ".join(moved[:10])))
    lock.write_text(json.dumps({"v": "wme-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg)
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name)) == before
    ok = ro and not any(bad.values())
    rec = {"v": "wme-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
           "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("только чтение: %s; записан %s; admit: %s" % (ro, out.name, "ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def lock_test() -> list:
    d = SCR / "lock"
    d.mkdir(parents=True, exist_ok=True)
    out, lock, bad = d / "ADMIT.json", d / "ADMIT.lock", []
    for p in (out, lock):
        if p.exists():
            p.unlink()
    order = []
    rc = admit(CFG["lock"], out, lock, pre=lambda: order.append(lock.exists()) or {})
    rec, lk = json.loads(out.read_text(encoding="utf-8")), json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    sep = set(lk["sha256"]) == {"files", "closure"} and all(f in lk["sha256"]["files"] for f in FILES_FIX) and "models_v2/s18/cm_model.py" in lk["sha256"]["closure"]
    bad += [] if lk["v"] == "wme-lock-1" and lk["seeds"]["null"] == [74500, 74501] and sep else ["содержимое замка (files и closure раздельно)"]
    bad += [] if rec["v"] == "wme-admit-1" and "null_ME1" in rec["result"] and "mem_ME1" in rec["result"] and lock.stat().st_mtime <= out.stat().st_mtime else ["содержимое результата или порядок записи"]
    for what in ("замок и результат", "только замок"):
        if what == "только замок":
            out.unlink()
        b0 = out.exists()
        try:
            admit(CFG["lock"], out, lock, pre=lambda: bad.append("расчёт начат при существующем %s" % what) or {})
            bad.append("повтор при существующем %s не отказан" % what)
        except SystemExit as e:
            print("lock-test: повтор при существующем %s отказан до расчёта: %s" % (what, e))
        bad += [] if out.exists() == b0 else ["повтор изменил наличие результата (%s)" % what]
    for p in (out, lock):
        if p.exists():
            p.unlink()
    lock2, out2 = d / "ADMIT2.lock", d / "ADMIT2.json"

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    try:
        admit(CFG["lock"], out2, lock2, pre=boom)
    except RuntimeError:
        pass
    bad += [] if lock2.exists() and not out2.exists() else ["исключение в середине: замок снят или записан результат"]
    try:
        admit(CFG["lock"], out2, lock2, pre=lambda: bad.append("расчёт после исключения") or {})
        bad.append("повтор после исключения не отказан")
    except SystemExit:
        print("lock-test: после исключения замок остался, результата нет, повтор отказан: True")
    lock2.unlink()
    print("lock-test: первый допуск rc %d; замок до расчёта %s; подключение W12/ME в таблице волн: %s; боевые %s, %s существуют: %s"
          % (rc, order == [True], connected(), ADMIT.name, LOCK.name, ADMIT.exists() or LOCK.exists()))
    return bad + (["боевой ADMIT.* существует"] if ADMIT.exists() or LOCK.exists() else [])


def main(argv) -> int:
    mode = next((m for m in ("pre", "smoke", "lock-test", "admit", "freeze") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    if mode == "freeze":
        return freeze()
    if mode == "admit":
        return admit(CFG["admit"], ADMIT, LOCK)
    before = snapshot()
    t0 = time.time()
    if mode == "pre":
        bad = _pre()
    elif mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds разработки, не допуск): %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in CFG[mode].items()})
        bad = {"syn": syn(CFG[mode])[0]}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha rck, feat, K1, cfg8, X1, W5-G, реестров и документов W12/ME кроме ADMIT.*; выходов W12/ME нет) до и после равны: %s; %.0f с" % (ro, time.time() - t0))
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
