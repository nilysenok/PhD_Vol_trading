"""W12-AG, проверки до расчёта и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W12/AG/CARD.md`, разд. 10–11; гейты `W12/AG/GATES.md`; seeds — `W12/AG/SEEDS.md`). Образец — `wx_chk`.
Только синтетика над S-RCK: реальные бары M10, календарь, F⁰ = S-RCK (C_R, π⁰), коэффициенты K1; цель Y мира (`wag_syn`). Кадр `wag_walk.frame` несёт rv = NaN до подстановки Y.
Реальная RV t⁺ читается в одном месте — `nest` (пересчёт сохранённого S-RCK слоями над C_R при ΔH ≡ 0: абляция = S-RCK) и в `iso` (яд-сверка, что синтетический прогон от неё не зависит); новых рядов на ней нет.
- `--reg` — грамматика REG.json (`w1_reg_w2.rows_roles`, команда AG): 1 main, abl с kind, ≤ 2 ctrl.
- `--pre` (seeds разработки 73100…73104): rv, nest, mask, feat, pit, grad, causal, decide, iso, starts, scan.
- `--smoke` — код условий допуска на seeds разработки (`CFG["smoke"]`); исполнимость и точность, **не допуск**; ничего не пишет.
- `--lock-test` — замок и единственность допуска на путях scratchpad `w12/ag/lock/`; боевые `W12/AG/ADMIT.*` не трогаются.
- `--admit` — один запуск координатора после фиксации: при `ADMIT.lock`/`ADMIT.json` — отказ до расчёта; без строки W12/AG в таблице волн — отказ до расчёта; замок (`"v": "wag-lock-1"`) до первого расчёта.
Условия допуска (обязательные; проверяется процедура W12-AG1, контроли — той же процедурой):
  A-B8: средняя цена W12-AG1 (выпуск F_fr при π, β S-RCK) к F⁰ = S-RCK на активных датах по первым 5 нулевым мирам ≤ 0,50 %;  A-B8w: то же по всем нулевым мирам ≤ 0,50 %;
  A-B8L (сопоставимая версия, отличие названо): выпуск F со слоями X1/W5, пересчитанными по Y мира, к абляции того же мира (слои над C_R по тому же Y), среднее по всем нулевым ≤ 0,50 %;
  A-NZ: положительный мир — доля выигрыша оракула (F* = F⁰·e^{g*}) у F_fr по средним QLIKE ≥ 0,40 и QLIKE(F_fr) < QLIKE(F⁰);
  A-SH0: там же min по реализациям sd(g)/sd(g*) ≥ 0,25, g = ln F_fr/F⁰ (обнуление поправки — провал);  A-F: F и F_fr > 0 и конечны во всех прогонах; плюс всё из `--pre`.
  Диагностика (не условие): A-SH — R²_shape = 1 − Var(g − g*)/Var(g*) ≥ 0,50 (обязательной была до smoke 2 разработки — `CARD.md` разд. 14 п. 5); A-MECH — доли W12-AGp и W12-AGo
  в положительном мире; A-SIMPLE — мир позиционной агрегации (AG1 и AGp); A-STRESS — нулевой мир σ₀ = 0,8; доля у F со слоями.
Запуск: python3 -W ignore -m models_v2.s18.wag_chk --reg | --pre | --smoke | --lock-test | --admit"""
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

from models_v2.s18 import cm_layers as CL  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w1_reg_w2 as RW2  # noqa: E402
from models_v2.s18 import wag_data as WD  # noqa: E402
from models_v2.s18 import wag_model as WM  # noqa: E402
from models_v2.s18 import wag_syn as SY  # noqa: E402
from models_v2.s18 import wag_walk as W  # noqa: E402

ROOT = WD.ROOT
OUTD = ROOT / "docs/otchety/harj_struct/W12/AG"
ADMIT, LOCK = OUTD / "ADMIT.json", OUTD / "ADMIT.lock"
SCR = WD.SCR
B8_MAX, NZ_MIN, SH_MIN, SD_MIN, N_B8 = 0.50, 0.40, 0.50, 0.25, 5
PRE_NULL, PRE_POS, PRE_PIT, PRE_START, PRE_SIMPLE = 73100, 73101, 73102, 73103, 73104
CFG = {
    "admit": dict(null=tuple(range(63000, 63020)), pos=tuple(range(63100, 63110)), simple=tuple(range(63200, 63205)), stress=tuple(range(63300, 63305))),
    "smoke": dict(null=tuple(range(73110, 73130)), pos=tuple(range(73200, 73210)), simple=tuple(range(73300, 73305)), stress=tuple(range(73400, 73405))),
    "lock": dict(null=(73500, 73501), pos=(73510,), simple=(73520,), stress=(73530,)),
}
FILES_FIX = ["models_v2/s18/%s.py" % m for m in ("wag_data", "wag_model", "wag_syn", "wag_walk", "wag_chk")] + \
            ["docs/otchety/harj_struct/W12/AG/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "GATES.md", "SEEDS.md", "RISKS.md")]
TOL = 1e-12
_NAIVE: dict = {}


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name)) -> dict:
    fs = [REG.CKPT, REG.TRIALS, W.RCK, *W.K1_SRC, ROOT / "data/regen/harj_deep/E1/x1.parquet", ROOT / "data/regen/harj_x1/W5/w5g.parquet"]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W12/AG существуют"] = str(W.OUT.exists())
    return out


def closure() -> dict:
    base = ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, ROOT): _sha(f) for f in fs}
    for p in (W.RCK, *W.K1_SRC, ROOT / "data/iss_check/bars_10m_full/SBER.parquet", ROOT / "data/fwd/sber_m10/SBER_m10_fwd.parquet"):
        out[os.path.relpath(p, ROOT)] = _sha(p)
    return out


def _shas() -> dict:
    return {"files": {f: _sha(ROOT / f) for f in FILES_FIX}, "closure": closure()}


# ---------------------------------------------------------------- прогоны миров

def run_world(Y, var: str, layers: bool = True) -> tuple:
    Fr = W.frame(Y)
    return Fr, W.assemble(Fr, var, W.walk(Fr, var), layers)


def _act(df: pd.DataFrame) -> np.ndarray:
    return df["active"].to_numpy(bool)


def _fin(df: pd.DataFrame) -> bool:
    cols = [c for c in ("F", "F_fr") if c in df]
    return all(np.isfinite(df[c]).all() and (df[c] > 0).all() for c in cols)


def _null(cfg: dict, res: dict) -> list:
    bad, c_fr, c_l = [], [], []
    for sd in cfg["null"]:
        Fr0 = W.frame()
        Y = SY.null(Fr0, sd)
        Fr, df = run_world(Y, "ag1")
        a = _act(df)
        Fe = CL.layers(Fr["x"], Fr["CR"], Fr["gap"])["F"].to_numpy()          # абляция того же мира: слои над C_R по Y
        c_fr.append(100.0 * (SY.qlike(Y[a], df["F_fr"][a]) / SY.qlike(Y[a], Fr["F0"][a]) - 1.0))
        c_l.append(100.0 * (SY.qlike(Y[a], df["F"][a]) / SY.qlike(Y[a], Fe[a]) - 1.0))
        bad += [] if _fin(df) else ["F не конечен или ≤ 0 (нуль, seed %d)" % sd]
        print("  нуль %d: c_fr %.3f %%, c_L %.3f %%, месяцев с a ≠ 0: %d" % (sd, c_fr[-1], c_l[-1], int((df.loc[a, "lam"] > 0).groupby(df.loc[a, "refit_AG"]).first().sum())), flush=True)
    c, cl = np.array(c_fr), np.array(c_l)
    nb = min(N_B8, len(c))
    g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
    r = dict(b8=float(c[:nb].mean()), b8_seeds=list(cfg["null"][:nb]), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else float("nan"),
             b8L=float(cl.mean()), sdL=float(cl.std(ddof=1)) if len(cl) > 1 else float("nan"), groups=[round(float(x), 4) for x in g], per_seed=[round(float(x), 6) for x in c],
             per_seed_L=[round(float(x), 6) for x in cl])
    res["null"] = r
    print("A-B8 (seeds %d…%d) = %.3f %% (≤ %.2f); A-B8w среднее по %d = %.3f %% (sd %.3f); A-B8L среднее по %d = %.3f %% (sd %.3f); группы по 5 (не условие): %s"
          % (cfg["null"][0], cfg["null"][nb - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], len(cl), r["b8L"], r["sdL"], r["groups"]))
    bad += [] if r["b8"] <= B8_MAX else ["A-B8: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
    bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    bad += [] if r["b8L"] <= B8_MAX else ["A-B8L: %.3f %% > %.2f %%" % (r["b8L"], B8_MAX)]
    return bad


def _world(cfg: dict, wn: str, gen, a_true, vars_: tuple, res: dict, cond: bool) -> list:
    bad = []
    Fr0 = W.frame()
    gs = SY.truth(Fr0, a_true)
    q0, qo = [], []
    q = {v: [] for v in vars_}
    ql, sh, sdr = [], [], []
    for sd in cfg[wn]:
        Y = gen(Fr0, sd)
        for v in vars_:
            Fr, df = run_world(Y, v, layers=(v == "ag1"))
            a = _act(df)
            q[v].append(SY.qlike(Y[a], df["F_fr"][a]))
            bad += [] if _fin(df) else ["%s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]
            if v == "ag1":
                g, o = np.log(df["F_fr"].to_numpy() / Fr["F0"])[a], gs[a]
                sh.append(1.0 - float(np.var(g - o)) / float(np.var(o)))
                sdr.append(float(np.std(g)) / float(np.std(o)))
                ql.append(SY.qlike(Y[a], df["F"][a]))
        q0.append(SY.qlike(Y[a], Fr0["F0"][a]))
        qo.append(SY.qlike(Y[a], (Fr0["F0"] * np.exp(gs))[a]))
    m0, mo = float(np.mean(q0)), float(np.mean(qo))
    out = dict(seeds=[cfg[wn][0], cfg[wn][-1]], q_F0=m0, q_orc=mo, r2_shape=float(np.mean(sh)), r2_shape_min=float(np.min(sh)), sd_ratio_min=float(np.min(sdr)),
               share_F_layers=(m0 - float(np.mean(ql))) / (m0 - mo))
    for v in vars_:
        mv = float(np.mean(q[v]))
        out["share_" + v], out["q_" + v], out["vs_F0_pct_" + v] = (m0 - mv) / (m0 - mo), mv, 100 * (mv / m0 - 1)
    res[wn] = out
    print("%s [%s]: доли оракула %s; R²_shape %.3f (min %.3f); min sd(g)/sd(g*) %.3f; доля F со слоями %.3f; оракул к F⁰ %.2f %%"
          % ("A-NZ/A-SH" if cond else "диагностика", wn, {v: round(out["share_" + v], 3) for v in vars_}, out["r2_shape"], out["r2_shape_min"], out["sd_ratio_min"], out["share_F_layers"],
             100 * (mo / m0 - 1)), flush=True)
    if cond:
        bad += [] if out["share_ag1"] >= NZ_MIN and out["q_ag1"] < m0 else ["A-NZ: доля %.3f < %.2f или не лучше F⁰" % (out["share_ag1"], NZ_MIN)]
        bad += [] if out["sd_ratio_min"] >= SD_MIN else ["A-SH0: min sd-доля %.3f < %.2f (обнуление поправки)" % (out["sd_ratio_min"], SD_MIN)]
        print("A-SH (диагностика с 17.11 18:20, `CARD.md` разд. 14 п. 5): R²_shape %.3f %s %.2f" % (out["r2_shape"], "≥" if out["r2_shape"] >= SH_MIN else "<", SH_MIN))
    return bad


def _stress(cfg: dict, res: dict) -> list:
    c, bad = [], []
    for sd in cfg["stress"]:
        Fr0 = W.frame()
        Y = SY.stress(Fr0, sd)
        _, df = run_world(Y, "ag1", layers=False)
        a = _act(df)
        c.append(100.0 * (SY.qlike(Y[a], df["F_fr"][a]) / SY.qlike(Y[a], Fr0["F0"][a]) - 1.0))
        bad += [] if _fin(df) else ["F не конечен (стресс, seed %d)" % sd]
    res["stress"] = dict(mean=float(np.mean(c)), per_seed=[round(float(x), 6) for x in c])
    print("A-STRESS (диагностика, σ₀ = %.1f): средняя цена %.3f %% по %d" % (SY.S_STRESS, np.mean(c), len(c)))
    return bad


def syn(cfg: dict) -> tuple:
    res, t0 = {}, time.time()
    bad = _null(cfg, res)
    bad += _world(cfg, "pos", SY.positive, SY.A_POS, ("ag1", "agp", "ago"), res, True)
    bad += _world(cfg, "simple", SY.simple, SY.A_SIMPLE, ("ag1", "agp"), res, False)
    bad += _stress(cfg, res)
    res["secs"] = time.time() - t0
    print("синтетика: %.0f с" % res["secs"])
    return bad, res


# ---------------------------------------------------------------- проверки --pre

def k_rv() -> list:
    """RV из q_tk (Σq = RV), окна, K1 по сохранённым коэффициентам; состав дней окна M."""
    p, (x, _, r, k) = WD.load(), W._base()
    i, I5, I22 = WD.windows(p["days"], p["seg"], x["d"])
    rq = p["rvq"]
    out = {"Σq/RV (все дни склада)": p["rel_rvq"], "RV_w по Σq / daily.rv_w (окно M)": float(np.max(np.abs(rq[I5].mean(1) / p["rv_w"][i] - 1))),
           "RV_m по Σq / daily.rv_m (окно M)": float(np.max(np.abs(rq[I22].mean(1) / p["rv_m"][i] - 1)))}
    f = k["b0"] + k["b_d"] * np.log(rq[i]) + k["b_w"] * np.log(rq[I5].mean(1)) + k["b_m"] * np.log(rq[I22].mean(1)) + k["b_J"] * np.log1p(p["j"][i]) + k["s2"] / 2
    out["K1 = exp(b·x + s²/2) по Σq / k1.sigma2"] = float(np.max(np.abs(np.exp(f.to_numpy()) / k["sigma2"].to_numpy() - 1)))
    bad = []
    for kk, v in out.items():
        print("rv: %s: %.2e" % (kk, v))
        bad += [] if v <= TOL else ["%s %.2e" % (kk, v)]
    n = p["n"][i]
    first = p["SL"][i, 0]
    print("rv: окно M — дней по числу баров %s; первый бар не 10:00: %d дн.; первый бар — open-к-close внутри бара; ночной гэп в RV не входит (daily.intraday_returns)"
          % (dict(zip(*np.unique(n, return_counts=True))), int((first != 0).sum())))
    return bad


def k_nest() -> list:
    """w ≡ 1 (abl): ΔH ≡ 0, F_fr = F⁰ и C = C_R побитно (синтетика); слои над C_R по реальной RV = сохранённый S-RCK (≤ 1e-12); a = 0 в режиме main: |ΔH| ≤ 1e-12."""
    bad = []
    Fr0 = W.frame()
    Y = SY.null(Fr0, PRE_NULL)
    Fr, df = run_world(Y, "age", layers=False)
    ok = (df["dH"].to_numpy() == 0).all() and np.array_equal(df["F_fr"].to_numpy(), Fr["F0"]) and np.array_equal(df["C"].to_numpy(), Fr["CR"])
    print("nest: W12-AGe (w ≡ 1): ΔH ≡ 0, F_fr = F⁰, C = C_R побитно на 2198 датах: %s" % ok)
    bad += [] if ok else ["AGe ≠ S-RCK побитно"]
    rv = W.real_rv()
    x = W._base()[0].copy()
    x["rv"] = rv
    lay = CL.layers(x, Fr["CR"], Fr["gap"])
    rck = pd.read_parquet(W.RCK, columns=["F", "pi", "beta_gap"])
    e = float(np.max(np.abs(lay["F"].to_numpy() / rck["F"].to_numpy() - 1)))
    same = np.array_equal(lay["F"].to_numpy(), rck["F"].to_numpy())
    print("nest: слои X1/W5 над C_R (ΔH ≡ 0) по реальной RV = сохранённый S-RCK: max отн. %.2e, побитно %s (пересчёт сохранённого ряда, новых рядов нет)" % (e, same))
    bad += [] if e <= TOL else ["слои над C_R ≠ S-RCK (%.2e)" % e]
    rows = np.arange(len(Fr["d"]))
    dh0 = WM.predict(np.zeros(WM.NA), WM.Sub(Fr["T"], rows, Fr["T"]["Z"]["main"]))
    print("nest: a = 0 в режиме main: max |ΔH| = %.2e (округление LSE)" % np.abs(dh0).max())
    bad += [] if np.abs(dh0).max() <= TOL else ["a = 0: |ΔH| %.2e" % np.abs(dh0).max()]
    return bad


def k_mask() -> list:
    """mean w = 1 по присутствующим барам; при равных score w ≡ 1; мусор в маске не меняет Ṽ; LSE устойчив при |s| ~ 1e3."""
    Fr, bad = W.frame(), []
    rows = np.arange(0, len(Fr["d"]), 7)
    sub = WM.Sub(Fr["T"], rows, Fr["T"]["Z"]["main"])
    a = np.random.default_rng(PRE_START).normal(0, 0.5, WM.NA)
    w = WM.weights(a, sub)
    M, n = sub.M.numpy(), sub.n.numpy()
    e1 = float(np.max(np.abs(w.sum(1) / n - 1)))
    w0 = WM.weights(np.zeros(WM.NA), sub)
    e0 = float(np.max(np.abs(w0[M] - 1)))
    lnv = WM.log_vtilde(WM.scores(torch.as_tensor(a), sub), sub).numpy()
    Zj = sub.Z.clone()
    Zj[~sub.M] = 1e6 * torch.randn(int((~sub.M).sum()), WM.NA, dtype=WM.DT)
    lqj = sub.lnq.clone()
    lqj[~sub.M] = 50.0
    sub.Z, sub.lnq = Zj, lqj
    lnvj = WM.log_vtilde(WM.scores(torch.as_tensor(a), sub), sub).numpy()
    sub.lnq = torch.where(sub.M, lqj, torch.tensor(-np.inf, dtype=WM.DT))
    big = WM.log_vtilde(WM.scores(torch.as_tensor(a * 1e3), sub), sub).numpy()
    q = np.exp(sub.lnq.numpy())
    stab = bool(np.isfinite(big).all() and (np.exp(big) <= n * q.max(1) * (1 + 1e-12)).all())
    print("mask: max |mean w − 1| %.2e; равные score: max |w − 1| %.2e; мусор в маске (Z ~ 1e6, ln q = 50): Ṽ побитно тот же %s; |s| ~ 1e3: Ṽ конечен и ≤ n·max q %s"
          % (e1, e0, np.array_equal(lnv, lnvj), stab))
    bad += [] if e1 <= TOL else ["mean w ≠ 1 (%.2e)" % e1]
    bad += [] if e0 <= 1e-15 else ["равные score: w ≠ 1 (%.2e)" % e0]
    bad += [] if np.array_equal(lnv, lnvj) else ["мусор в маске меняет Ṽ"]
    bad += [] if stab else ["LSE неустойчив"]
    return bad


def _feat_naive(p: dict, s: int, lag0: bool = False) -> np.ndarray:
    """Независимый расчёт e_k дня s циклом: профиль — доля r²_j/RV по ≤ 250 прошлым сессиям, где слот есть (≥ 20 наблюдений и > 0; иначе среднее годных слотов дня; нет годных — 1), уровень — среднее 22 прошлых RV.
    lag0 — мутант «с днём s» (профиль и уровень включают сам день)."""
    Q, M, SL, rv = p["Q"], p["M"], p["SL"], p["rvq"]
    if "_share" not in _NAIVE:
        sh, pr = np.zeros((len(Q), 53)), np.zeros((len(Q), 53), bool)
        for t in range(len(Q)):
            for k in range(int(p["n"][t])):
                sh[t, SL[t, k]], pr[t, SL[t, k]] = Q[t, k] / Q[t].sum(), True
        _NAIVE["_share"] = (sh, pr)
    sh, pr = _NAIVE["_share"]
    top = s if lag0 else s - 1
    slots = SL[s][M[s]]
    pb = []
    for j in slots:
        hist = sh[np.flatnonzero(pr[: top + 1, j])[-250:], j]
        pb.append(np.mean(hist) if len(hist) >= 20 and np.mean(hist) > 0 else np.nan)
    pb = np.array(pb)
    good = ~np.isnan(pb)
    pb = np.where(good, pb, pb[good].mean()) if good.any() else np.ones(len(pb))
    L = rv[max(0, top + 1 - 22):top + 1].mean()
    return L * pb / pb.sum()


def k_feat() -> list:
    p, bad = WD.load(), []
    x = W._base()[0]
    i = WD.windows(p["days"], p["seg"], x["d"])[0]
    days = np.random.default_rng(PRE_PIT).choice(np.arange(i.min() - 21, len(p["days"])), 25, replace=False)
    e = max(float(np.max(np.abs(p["E"][s][p["M"][s]] / _feat_naive(p, s) - 1))) for s in days)
    em = min(float(np.max(np.abs(p["E"][s][p["M"][s]] / _feat_naive(p, s, lag0=True) - 1))) for s in days)
    print("feat: e_k склада = независимый цикл (профиль лаг 1, уровень 22 прошлых) на 25 днях: max отн. %.2e; мутант «профиль и уровень с днём s»: min отн. %.2e (должен > 1e-6)" % (e, em))
    bad += [] if e <= 1e-10 else ["признаки ≠ независимой формуле (%.2e)" % e]
    bad += [] if em > 1e-6 else ["мутант «с днём s» не отличим"]
    return bad


def k_pit() -> list:
    """Порча баров (цены) и целей после D: признаки дней ≤ D, a, λ*, G, ΔH и F_fr на d ≤ D не меняются (боевой `wag_walk.walk` на переоценке D)."""
    bad = []
    Fr0 = W.frame()
    Y = SY.positive(Fr0, PRE_POS)
    xd = Fr0["d"]
    a = next(aa for aa, _ in W.refit_bounds(Fr0) if xd[aa] >= pd.Timestamp("2023-01-01"))
    D = xd[a]
    Fr = W.frame(Y)
    r1 = W.walk(Fr, "ag1", positions=[a])[0][2]
    src = WD.Src()
    bars = src.bars("SBER", WD.LAST_SESSION)
    pc = WD.prepare(WD.corrupt_after(bars, D, PRE_PIT), src.index_days(WD.LAST_SESSION))
    Yc = Y.copy()
    late = Fr["tp"] > np.datetime64(D)
    Yc[late] *= np.random.default_rng(PRE_PIT).uniform(0.2, 5.0, int(late.sum()))
    Frc = W.frame(Yc, prep=pc)
    r2 = W.walk(Frc, "ag1", positions=[a])[0][2]
    di = WD.windows(pc["days"], pc["seg"], [D])[0][0]
    fe = bool(np.array_equal(pc["X"][: di + 1], WD.load()["X"][: di + 1]))
    same = np.array_equal(r1["a"], r2["a"]) and r1["lam"] == r2["lam"] and np.array_equal(r1["G"], r2["G"]) and r1["dh"][0] == r2["dh"][0]
    print("pit: D = %s; признаки дней ≤ D побитно %s; a, λ*, G и ΔH дня D побитно %s (λ* %s); целей с t⁺ > D испорчено %d" % (D.date(), fe, same, r1["lam"], int(late.sum())))
    bad += [] if fe else ["признаки дней ≤ D зависят от баров после D"]
    bad += [] if same else ["подгонка/прогноз на D зависят от данных после D"]
    Frm = dict(Fr, x=Fr["x"].copy())
    Frm["x"].loc[Frm["x"].index[a], "t_plus"] = D            # мутант «закрыто + 1»: пара дня D объявлена закрытой к D
    try:
        W.pool(Frm, a)
        bad.append("сторож пула не поймал пару с t⁺ > D")
    except SystemExit as e:
        print("pit: мутант «закрыто + 1» (пара дня D в пуле D) — сторож: %s" % e)
    return bad


def _mut_lnv(s, sub):
    """Мутант: знаменатель LSE(s) отцеплен от графа."""
    return torch.log(sub.n) + torch.logsumexp(s + sub.lnq, 1) - torch.logsumexp(s, 1).detach()


def k_grad() -> list:
    bad = []
    Fr0 = W.frame()
    Fr = W.frame(SY.positive(Fr0, PRE_POS))
    P = W.pool(Fr, len(Fr["d"]) - 1)[-300:]
    sub = WM.Sub(Fr["T"], P, Fr["T"]["Z"]["main"])
    a0 = torch.as_tensor(np.random.default_rng(PRE_START).normal(0, 0.3, WM.NA), dtype=WM.DT)

    def grad(fn):
        a = a0.clone().requires_grad_(True)
        fn(a).backward()
        return a.grad.numpy()
    f = lambda a: WM.objective(a, sub, Fr["Yt"], 1e-2)
    g = grad(f)
    h, fd = 1e-6, np.zeros(WM.NA)
    for j in range(WM.NA):
        e = torch.zeros(WM.NA, dtype=WM.DT)
        e[j] = h
        with torch.no_grad():
            fd[j] = (float(f(a0 + e)) - float(f(a0 - e))) / (2 * h)
    rel = float(np.max(np.abs(g - fd)) / np.max(np.abs(fd)))
    orig = WM.log_vtilde
    WM.log_vtilde = _mut_lnv
    try:
        gm = grad(f)
    finally:
        WM.log_vtilde = orig
    relm = float(np.max(np.abs(gm - fd)) / np.max(np.abs(fd)))
    print("grad: автоград конечной QLIKE (через softmax и HAR-J-часть) против численного: отн. %.2e (≤ 1e-6); мутант «знаменатель отцеплен»: %.2e (должен > 1e-3)" % (rel, relm))
    bad += [] if rel <= 1e-6 else ["градиент ≠ численному (%.2e)" % rel]
    bad += [] if relm > 1e-3 else ["мутант detach не отличим (%.2e)" % relm]
    return bad


def k_causal() -> list:
    """Порча признаков баров > k дня не меняет строки Z ≤ k (main); контроль порядка: собственные столбцы (лаг 0, положение) = main, лаги — значения других баров того же дня."""
    p, bad = WD.load(), []
    s = int(np.flatnonzero(p["n"] == 53)[-10])
    X = p["X"][s:s + 1].copy()
    Z = WM.design(X)
    k = 20
    Xc = X.copy()
    Xc[:, :, k + 1:] += np.random.default_rng(PRE_PIT).normal(0, 1, Xc[:, :, k + 1:].shape)
    Zc = WM.design(Xc)
    c1 = np.array_equal(Z[:, : k + 1], Zc[:, : k + 1])
    perm = WM.perm_index(p["n"][s:s + 1], p["days"][s:s + 1])
    Zo = WM.design(X, perm)
    own = list(range(3)) + list(range(9, 12))
    c2 = np.array_equal(Zo[..., own], Z[..., own])
    vals = set(np.round(X[0, :3].T.ravel(), 12)) | {0.0}
    c3 = all(round(v, 12) in vals for v in Zo[0, :, 3:9].ravel())
    c4 = not np.array_equal(Zo[..., 3:9], Z[..., 3:9])
    print("causal: бары > k не меняют Z ≤ k: %s; контроль порядка — собственные столбцы = main: %s; лаги из баров того же дня: %s; лаги изменены: %s" % (c1, c2, c3, c4))
    return [m for ok, m in ((c1, "причинность"), (c2, "собственные признаки в контроле порядка"), (c3, "лаги не из дня"), (c4, "перестановка не меняет лаги")) if not ok]


def k_decide() -> list:
    """Правило прохода `wag_walk.decide` (сетка `wag_walk.LAMS`): известные ответы и совпадение с `r_walk.decide(·, "blocks")` на 2000 случайных G при сопоставлении сеток по порядку убывания."""
    L, R = W.LAMS, RL.GRID
    if not (list(L) == sorted(L, reverse=True) and list(R) == sorted(R, reverse=True)):
        return ["сетки не по убыванию"]
    cases = [({L[0]: [-1, -1, -1], L[1]: [-1, -1, -1], L[2]: [-1, -1, -1]}, L[0]), ({L[0]: [1, 1, -1], L[1]: [1, 1, 1], L[2]: [-1, -1, 1]}, L[2]),
             ({L[0]: [1, 1, 1], L[1]: [1, -1, 1], L[2]: [1, 1, 1]}, 0.0), ({L[0]: [-1, -1, 1], L[1]: [-1, -1, -1], L[2]: [-1, -1, -1]}, L[1])]
    got = [W.decide(G)[0] for G, _ in cases]
    ok1 = got == [e for _, e in cases]
    rng, mp, ok2 = np.random.default_rng(PRE_START), dict(zip(R, L)), True
    for _ in range(2000):
        g = rng.normal(0, 1, (3, 3))
        r0 = RW.decide({R[i]: list(g[i]) for i in range(3)}, "blocks")[0]
        ok2 &= W.decide({L[i]: list(g[i]) for i in range(3)})[0] == (0.0 if r0 == 0.0 else mp[r0])
    print("decide: известные ответы (все выигрыши — больший λ; 2 из 3 — допуск; ничья по w — больший; нет — a = 0): %s %s; = r_walk.decide на 2000 случайных G: %s" % (ok1, got, ok2))
    return [] if ok1 and ok2 else ["правило выбора λ"]


def k_iso() -> list:
    """Синтетический прогон при rv кадра = реальная RV и при rv = NaN побитно одинаков (цель мира подставляется до слоёв и потерь)."""
    Fr0 = W.frame()
    Y = SY.null(Fr0, PRE_NULL)
    _, d1 = run_world(Y, "ag1")
    base = W._C["base"]
    x = base[0].copy()
    x["rv"] = W.real_rv()
    W._C["base"] = (x,) + base[1:]
    try:
        _, d2 = run_world(Y, "ag1")
    finally:
        W._C["base"] = base
    ok = d1.equals(d2)
    print("iso: rv кадра — NaN-яд против реальной RV: синтетический прогон AG1 побитно одинаков %s" % ok)
    return [] if ok else ["синтетика зависит от реальной RV"]


def k_starts() -> list:
    """Чувствительность к старту (диагностика + условие сходимости): 3 случайных старта против a = 0 на последнем пуле положительного мира."""
    Fr0 = W.frame()
    Fr = W.frame(SY.positive(Fr0, PRE_POS))
    a_ = len(Fr["d"]) - 1
    sub = WM.Sub(Fr["T"], W.pool(Fr, a_), Fr["T"]["Z"]["main"])
    a0, r0 = WM.fit(sub, Fr["Yt"], 1e-3)
    rng = np.random.default_rng(PRE_START)
    out = []
    for _ in range(3):
        a1, r1 = WM.fit(sub, Fr["Yt"], 1e-3, start=rng.normal(0, 0.5, WM.NA))
        out.append((r1.fun - r0.fun, float(np.max(np.abs(a1 - a0)))))
    print("starts: старт 0 — цель %.8f, итераций %d, %s; случайные старты: Δцели %s, max|Δa| %s" % (r0.fun, r0.nit, r0.message, ["%.1e" % o[0] for o in out], ["%.1e" % o[1] for o in out]))
    return [] if all(o[0] >= -1e-8 for o in out) and r0.success else ["старт 0 не достиг минимума случайных стартов или не сошёлся"]


def connected() -> bool:
    return "W12" in RW2.WAVE_TEAMS and "AG" in tuple(RW2.WAVE_TEAMS["W12"])


def k_scan() -> list:
    if not connected():
        return ["W12/AG нет в таблице волн — скан невозможен"]
    b = GU.team_scan("AG")
    print("scan: w1_guard.team_scan(AG): %s" % (b or "пусто"))
    return b


def k_reg() -> list:
    reg = OUTD / "REG.json"
    m = json.loads(reg.read_text(encoding="utf-8"))
    try:
        rows, _, _, roles = RW2.rows_roles(m, _sha(reg), "AG")
    except SystemExit as e:
        return [str(e)]
    rl = [r.get("role", "main") for r in m["rows"]]
    ids = [r[0] for r in rows]
    ok = rl.count("main") == 1 and rl.count("abl") == 1 and rl.count("ctrl") <= 2 and len(rows) <= 4 and set(ids) == {v["id"] for v in W.VARS.values()}
    print("reg: строк %d %s; роли %s; ids = VARS прохода: %s; card_sha256 = CARD.md: %s" % (len(rows), ids, rl, ok, m.get("card_sha256") == _sha(OUTD / "CARD.md")))
    return [] if ok else ["роли или id REG.json"]


CHECKS = dict(rv=k_rv, nest=k_nest, mask=k_mask, feat=k_feat, pit=k_pit, grad=k_grad, causal=k_causal, decide=k_decide, iso=k_iso, starts=k_starts, scan=k_scan)


def _pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        t0 = time.time()
        b = f()
        out[k] = b
        print("%s: %s (%.1f с)" % (k, "ok" if not b else "FAIL " + "; ".join(b), time.time() - t0), flush=True)
    return out


# ---------------------------------------------------------------- допуск и замок

def admit(cfg: dict, out: Path, lock: Path, pre=None) -> int:
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if pre is None and not connected():
        raise SystemExit("W12/AG не подключена в таблице волн — допуск отказан до расчёта, замок не пишется")
    lock.write_text(json.dumps({"v": "wag-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg)
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name)) == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестров, S-RCK, K1, X1, W5-G и документов W12/AG кроме ADMIT.*; выходов W12/AG нет) до и после равны: %s" % ro)
    rec = {"v": "wag-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
           "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s" % out.name)
    print("admit: %s" % ("ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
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
    bad += [] if lk["v"] == "wag-lock-1" and lk["seeds"]["null"] == [73500, 73501] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if rec["v"] == "wag-admit-1" and "null" in rec["result"] and lock.stat().st_mtime <= out.stat().st_mtime else ["содержимое результата или порядок записи"]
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
        print("lock-test: после исключения в середине замок остался, результата нет, повтор отказан: True")
    lock2.unlink()
    print("lock-test: первый допуск rc %d; замок до расчёта %s; боевые %s, %s существуют: %s" % (rc, order == [True], ADMIT.name, LOCK.name, ADMIT.exists() or LOCK.exists()))
    return bad + (["боевой ADMIT.* существует"] if ADMIT.exists() or LOCK.exists() else [])


def main(argv) -> int:
    mode = next((m for m in ("reg", "pre", "smoke", "lock-test", "admit") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    if mode == "admit":
        return admit(CFG["admit"], ADMIT, LOCK)
    before = snapshot()
    if mode == "reg":
        bad = {"reg": k_reg()}
    elif mode == "pre":
        bad = _pre()
    elif mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds разработки, не допуск): %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in CFG[mode].items()})
        bad = {"syn": syn(CFG[mode])[0]}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестров, S-RCK, K1, X1, W5-G и документов W12/AG кроме ADMIT.*; выходов W12/AG нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
