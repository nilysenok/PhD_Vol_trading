"""W12-AG, исправленная проверка `wag-pos-fix-1` (Ж-292; спецификация `docs/otchety/harj_struct/W12/AG/AUDIT_ADMIT.md` разд. 7): согласованный синтетический мир и его оценка.
Статус: DEVELOPMENT. Модель AG, обучение, сетка, правило, сила сигнала, σ₀, слои X1/W5 — прежние (`wag_{data,model,syn,walk}` и `cm_layers` импортируются без правки).
Образец — S-AC `ac_world.generate` (`S_AC_SPEC.md` разд. 3.1): истина — неподвижная точка рабочей рекурсии, Пикар тем же `cm_layers.layers` до побитной остановки.
- `generate(c, z)`: F⁽ᵏ⁺¹⁾ = 𝓛(F⁽ᵏ⁾·Z, C).F от F⁰ = S-RCK, побитная остановка ≤ `KMAX`, иначе стоп -> dict(F, Y, z, pi, beta, refit, iters). Реальная RV не участвует: rv кадра := Y.
- `frame_w(Y)`: кадр прохода `wag_walk.frame(Y)` с уровнем мира F⁰_w := 𝓛(Y, C_R).F, π⁰_w := 𝓛(Y, C_R).π вместо колонок rck (только синтетика; на реальной RV — тождество, `--pre nest`).
- `run_rep(world, seed, vars_)`: генерация, кадр, проход и выпуск (`wag_walk.walk`, `assemble(layers=True)`); `series(rep)` — ряды оценки на активных датах; `q_rep(rep)` — QLIKE и диагностики.
- Ряды оценки: база F_e = 𝓛(Y, C_R).F; выпуск F_AG = 𝓛(Y, C_R·e^{ΔH(â)}).F; оракул F* (= 𝓛(Y, C*).F побитно). Один Y, один `cm_layers.layers`, одни активные даты (d ≥ 2020-08-03).
- `share(q_e, q_ag, g_bar)`: средние QLIKE по повторам, затем отношение; знаменатель — ḡ из ключа настроечного набора (`FIX/TUNE.json`), не по повтору.
Seeds (`SETS`, Ж-292 п. 3): dev 98000–98199, proverka 98200–98299, tune 98300–98399, valid 98500–98999 (только при флаге, который ставит `wag_fix_chk --admit` после замка). Прочие — отказ.
API: `V`, `SPEC`, `SETS`, `KMAX`, `ACT0`, `CALLS`, `set_valid_flag`, `seed_set`, `z_of`, `base`, `dh_star`, `c_star`, `lay`, `generate`, `frame_w`, `run_rep`, `series`, `q_rep`, `g_rep`, `g_only`, `share`, `nz`, `lower90`, `e_of`."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

from models_v2.s18 import cm_layers as CL  # noqa: E402
from models_v2.s18 import wag_model as WM  # noqa: E402
from models_v2.s18 import wag_syn as SY  # noqa: E402
from models_v2.s18 import wag_walk as W  # noqa: E402

V = "wag-pos-fix-1"
KMAX = 400
ACT0 = pd.Timestamp("2020-08-03")
SETS = {"dev": (98000, 98199), "proverka": (98200, 98299), "tune": (98300, 98399), "valid": (98500, 98999)}
WORLD_A = {"pos": SY.A_POS, "simple": SY.A_SIMPLE, "null": None}
CALLS: list = []
_flag = {"valid": False}
_C: dict = {}

SPEC = {
    "v": V,
    "source": "docs/otchety/harj_struct/W12/AG/AUDIT_ADMIT.md разд. 7; Ж-292; задание docs/zadaniya/2026-11-17_w12_agfix_zadanie.md",
    "truth": "F* — неподвижная точка F*_d = L(Y, C*).F_d, Y = F*·Z, Z = exp(eps), eps ~ N(-s0^2/2, s0^2), s0 = 0.5 (wag_syn._eps, default_rng(seed)); C* = C_R·exp(dH(a*)) на 2198 датах "
             "(dH* = wag_model.predict(a*, все строки, Z main)); a* = wag_syn.A_POS (pos), wag_syn.A_SIMPLE (simple), C* = C_R (null'); Пикар от F0 = S-RCK тем же cm_layers.layers до побитной остановки, <= 400",
    "level": "кадр прохода в мире: F0 := L(Y, C_R).F, pi0 := L(Y, C_R).pi (numpy и тензоры lnF0, pi0); wag_walk.frame не правится; обучение AG не меняется (уровень F_fr над собственной базой мира)",
    "series": {"F_e": "L(Y, C_R).F", "F_AG": "L(Y, C_R·exp(dH(a_hat))).F = wag_walk.assemble(layers=True).F", "F_star": "F* (= L(Y, C*).F побитно)"},
    "active": "d >= 2020-08-03 (= active прохода AG1); одни даты для всех рядов",
    "qlike": "q(Y, F) = mean_act[Y/F - ln(Y/F) - 1] (wag_syn.qlike)",
    "g_bar": "mean_r[q(Y_r, F_e,r) - q(Y_r, F*_r)] по настроечному набору (TUNE.json), на конечном F",
    "share": "(mean_r q(Y_r, F_e,r) - mean_r q(Y_r, F_AG,r)) / g_bar_tune: средние QLIKE по повторам, затем отношение; знаменатель — g_bar из TUNE.json, не по повтору",
    "conditions": {"A-NZ'": "share >= 0.40 и mean_r q_AG < mean_r q_e (pos)",
                   "A-SH0'": "min_r sd_act(ln F_AG/F_e) / sd_act(ln F*/F_e) >= 0.25 (pos)",
                   "A-B8L'": "mean_r 100·(q(Y, F_AG)/q(Y, F_e) - 1) <= 0.50 по 20 повторам согласованного нулевого мира (C* = C_R)",
                   "A-F'": "F и F_fr > 0 и конечны во всех прогонах", "pre": "все проверки wag_fix_chk --pre ok"},
    "tune": {"seeds": [98300, 98399], "g_reps": 100, "share_reps": 20,
             "go": "g_bar > 0 и g_bar - t(0.95; R-1)·sd_r/sqrt(R) > 0 (двусторонние 90 %, R = g_reps); иначе стоп: мир негоден, сигнал не усиливается",
             "R_rule": "R_pos = min(100, max(10, ceil((sd_r(share_r) / 0.03)^2))), share_r = (q_e,r - q_AG,r)/g_bar_tune по share_reps повторам"},
    "valid": {"pos": "98500 … 98500 + R_pos - 1 (ag1; agp и ago — первые 10, A-MECH)", "null": [98600, 98619], "simple": [98700, 98704], "mech_reps": 10},
    "dev_use": {"probe": [98000, 98001], "pre": [98010, 98014], "time": [98020, 98022], "lock_test": [98190, 98192], "mutants": "те же, что --pre"},
    "diagnostics": ["share по средним QLIKE со знаменателем проверочного набора", "share по e(F) = mean_act[F*/F - ln(F*/F) - 1]", "share на уровне F_fr (AC-M4, не решает)",
                    "R2_shape на выпуске", "A-MECH (agp, ago)", "A-SIMPLE (ag1, agp)", "B8 буквальный в нулевом мире' (F_fr к F0_w)", "лучше/хуже F_e по повторам"],
    "thresholds": {"NZ_MIN": 0.40, "SD_MIN": 0.25, "B8_MAX": 0.50, "SD_TARGET": 0.03, "R_MIN": 10, "R_MAX": 100},
}
NZ_MIN, SD_MIN, B8_MAX = 0.40, 0.25, 0.50


def set_valid_flag(on: bool) -> None:
    """Только `wag_fix_chk.admit` после записи замка и сверки SPEC/TUNE."""
    _flag["valid"] = bool(on)


def seed_set(seed: int) -> str:
    for k, (lo, hi) in SETS.items():
        if lo <= int(seed) <= hi:
            return k
    raise SystemExit("wag_fix: seed %d вне наборов Ж-292 %s — отказ" % (seed, SETS))


def z_of(seed: int, s0: float = SY.S0) -> np.ndarray:
    s = seed_set(seed)
    if s == "valid" and not _flag["valid"]:
        raise SystemExit("wag_fix: проверочный набор 98500–98999 — только из --admit после замка")
    CALLS.append((s, int(seed)))
    return np.exp(SY._eps(len(base()["F0"]), int(seed), s0))


def base() -> dict:
    """Кадр без цели (rv = NaN): окно M, gap, C_R, F⁰ и π⁰ S-RCK, тензоры склада."""
    if "Fr0" not in _C:
        _C["Fr0"] = W.frame()
    return _C["Fr0"]


def dh_star(a) -> np.ndarray:
    Fr0 = base()
    return WM.predict(np.asarray(a, float), WM.Sub(Fr0["T"], np.arange(len(Fr0["d"])), Fr0["T"]["Z"]["main"]))


def c_star(world: str) -> np.ndarray:
    a = WORLD_A[world]
    cr = base()["CR"]
    return cr.copy() if a is None else cr * np.exp(dh_star(a))


def lay(y, c) -> pd.DataFrame:
    x = base()["x"].copy()
    x["rv"] = np.asarray(y, float)
    return CL.layers(x, np.asarray(c, float), base()["gap"])


def generate(c, z, kmax: int = KMAX) -> dict:
    """Пикар до побитной остановки (F⁽ᵏ⁺¹⁾ == F⁽ᵏ⁾); начало — F⁰ = S-RCK. Не сошёлся за kmax — стоп."""
    z = np.asarray(z, float)
    f = base()["F0"].copy()
    for k in range(1, kmax + 1):
        L = lay(f * z, c)
        fn = L["F"].to_numpy(float)
        if (fn == f).all():
            return dict(F=f, Y=f * z, z=z, pi=L["pi"].to_numpy(float), beta=L["beta_gap"].to_numpy(float), refit=L["refit_date"].to_numpy(), iters=k)
        f = fn
    raise SystemExit("wag_fix: итерация Пикара не сошлась за %d шагов" % kmax)


def frame_w(Y) -> dict:
    """Кадр прохода с уровнем собственной базы мира: F⁰_w, π⁰_w := 𝓛(Y, C_R) (тот же x кадра, rv = Y)."""
    Fr = W.frame(Y)
    L = CL.layers(Fr["x"], Fr["CR"], Fr["gap"])
    f0, p0 = L["F"].to_numpy(float), L["pi"].to_numpy(float)
    T = dict(Fr["T"], lnF0=torch.as_tensor(np.log(f0), dtype=WM.DT), pi0=torch.as_tensor(p0, dtype=WM.DT))
    return dict(Fr, F0=f0, pi0=p0, T=T, beta0=L["beta_gap"].to_numpy(float))


def run_rep(world: str, seed: int, vars_=("ag1",), s0: float = SY.S0) -> dict:
    gen = generate(c_star(world), z_of(seed, s0))
    Fw = frame_w(gen["Y"])
    dfs = {v: W.assemble(Fw, v, W.walk(Fw, v), layers=True) for v in vars_}
    return dict(world=world, seed=int(seed), gen=gen, Fw=Fw, dfs=dfs)


def series(rep: dict) -> dict:
    """Ряды оценки (один Y, одни активные даты). F_<v> — выпуск варианта v; F_fr — уровень обучения (диагностика)."""
    Fw, df = rep["Fw"], rep["dfs"]["ag1"]
    act = np.asarray(Fw["d"] >= ACT0)
    out = dict(Y=rep["gen"]["Y"], act=act, F_e=Fw["F0"], F_star=rep["gen"]["F"], F_AG=df["F"].to_numpy(float), F_fr=df["F_fr"].to_numpy(float), F0_w=Fw["F0"])
    for v, d in rep["dfs"].items():
        out["F_" + v] = d["F"].to_numpy(float)
    return out


def e_of(fstar, f, act) -> float:
    r = np.asarray(fstar, float)[act] / np.asarray(f, float)[act]
    return float(np.mean(r - np.log(r) - 1.0))


def q_rep(rep: dict) -> dict:
    s = series(rep)
    a, Y = s["act"], s["Y"]
    q = {k: SY.qlike(Y[a], s[k][a]) for k in ("F_e", "F_star", "F_AG", "F_fr") + tuple("F_" + v for v in rep["dfs"])}
    g, gs = np.log(s["F_AG"] / s["F_e"])[a], np.log(s["F_star"] / s["F_e"])[a]
    fin = all(np.isfinite(d[c]).all() and (d[c] > 0).all() for d in rep["dfs"].values() for c in ("F", "F_fr"))
    out = dict(seed=rep["seed"], world=rep["world"], iters=rep["gen"]["iters"], n_act=int(a.sum()), q=q, fin=bool(fin),
               act_eq=bool(all(np.array_equal(d["active"].to_numpy(bool), a) for d in rep["dfs"].values())),
               e={k: e_of(s["F_star"], s[k], a) for k in ("F_e", "F_AG", "F_fr")}, sd_ratio=float(np.std(g) / np.std(gs)) if np.std(gs) > 0 else float("nan"),
               r2_shape=1.0 - float(np.var(g - gs) / np.var(gs)) if np.var(gs) > 0 else float("nan"),
               c_L=100.0 * (q["F_AG"] / q["F_e"] - 1.0), c_fr=100.0 * (q["F_fr"] / q["F_e"] - 1.0), months_a=int((rep["dfs"]["ag1"].loc[a, "lam"] > 0).groupby(rep["dfs"]["ag1"].loc[a, "refit_AG"]).first().sum()))
    return out


def g_rep(qr: dict) -> float:
    """Доступный эффект повтора на конечном F: q(Y, F_e) − q(Y, F*) (оба — выпуск после слоёв)."""
    return qr["q"]["F_e"] - qr["q"]["F_star"]


def g_only(world: str, seed: int) -> dict:
    """Только генерация и база (без прохода AG) — для ḡ настроечного набора; те же ряды и даты, что `q_rep`."""
    gen = generate(c_star(world), z_of(seed))
    fe = lay(gen["Y"], base()["CR"])["F"].to_numpy(float)
    a, Y = np.asarray(base()["d"] >= ACT0), gen["Y"]
    q = {"F_e": SY.qlike(Y[a], fe[a]), "F_star": SY.qlike(Y[a], gen["F"][a])}
    return dict(seed=int(seed), world=world, iters=gen["iters"], q=q, e_e=e_of(gen["F"], fe, a))


def share(q_e, q_ag, g_bar: float) -> float:
    """(q̄_e − q̄_AG)/ḡ: средние по повторам, затем отношение; ḡ — из ключа настроечного набора."""
    return (float(np.mean(q_e)) - float(np.mean(q_ag))) / float(g_bar)


def nz(qs: list, g_bar: float) -> dict:
    """A-NZ′ и A-SH0′ по повторам `q_rep` положительного мира (`SPEC["conditions"]`); знаменатель — ḡ ключа настроечного набора, не по повтору."""
    qe, qa, qst = ([q["q"][k] for q in qs] for k in ("F_e", "F_AG", "F_star"))
    sh = share(qe, qa, g_bar)
    out = dict(share=sh, q_e=float(np.mean(qe)), q_AG=float(np.mean(qa)), q_star=float(np.mean(qst)), g_bar_tune=float(g_bar), g_bar_valid=float(np.mean(qe) - np.mean(qst)),
               sd_ratio_min=float(min(q["sd_ratio"] for q in qs)), n=len(qs))
    out["nz_ok"] = bool(sh >= NZ_MIN and out["q_AG"] < out["q_e"])
    out["sh0_ok"] = bool(out["sd_ratio_min"] >= SD_MIN)
    return out


def lower90(x) -> float:
    x = np.asarray(x, float)
    return float(x.mean() - stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
