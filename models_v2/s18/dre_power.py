"""DRe (Ж-301 п. 4, Ж-302 п. 2; `docs/zadaniya/2026-11-20_dre_paket.md`, раздел K): точность и мощность перспективной проверки DRe и горизонт первого формального вывода — по сохранённым рядам 2198 дат, без переобучения.
Статус: справочный расчёт для заранее закреплённого критерия (`DRE/KRITERII.md`); σ и уровни потерь — история 2018–2026 (изученная), не новые даты.
Разности (плюс — DRe лучше): H1 = L(W9-U1n) − L(DRe); H2 = L(DRr) − L(DRe); D^b = L(W9) − L(DRe) − 0,03·L(b), b ∈ {K2, K3}; D̄ = L(W9) − L(DRe) − 0,03·(L(K2) + L(K3))/2.
Процедуры не копируются: DM / Ньюи–Уэст / лаг / бутстрап — `a_eval_stat` (`sigma_lr`, `nw_lag`, `stat_idx`, `idx_for`, `boot_ci`). `sb_idx` — тот же стационарный бутстрап для длины m ≠ N (при m = N побитно `stat_idx`).
Публичное API:
- `load(ps=None) -> dict(L, tp, act, inputs, root, ps)`: ряды как `w15_eval.load("DR")`; активные даты DRe — непрерывный хвост (иначе отказ).
- `compute(ps=None) -> dict(df, inputs, root, nh)`: таблица в длинном виде (`key, kind, sample, claim, scen, alpha, n, value, mcse, note`); до возврата — сверка σ_LR и полуширины с `DRE_HIST_T3.csv` и (hi − lo)/2 с `DRE_HIST_T1.csv` (12 знаков), иначе SystemExit.
- `texts(res) -> {"DRE_POWER.csv": текст}`; `render(df) -> {блок: markdown}`; `fill(doc, blocks) -> текст` (блоки `<!-- dre_power:имя -->…<!-- /dre_power:имя -->` в `KRITERII.md`).
- `write(ps=None)`: всё считается и проверяется до первой записи; CSV с иным содержимым или непустой блок документа с иным содержимым — отказ; `check(ps=None) -> list` — только читает.
CLI: `python3 -W ignore -m models_v2.s18.dre_power --write | --check`."""
from __future__ import annotations

import io
import math
import re
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_tab as T
from models_v2.s18 import w15_eval as E

V = "dre-power-1"
OUT, CSV_NAME, DOC_NAME = "docs/otchety/harj_struct/DRE", "DRE_POWER.csv", "KRITERII.md"
STATUS = "справочный расчёт для критерия перспективной проверки; σ и уровни — сохранённые ряды 2018-01-04…2026-11-10 (изученная история), не новые даты"
DRE, DRR, W9, DAY = "W15-DRe", "W15-DRr", "W9-U1n", E.DAY
THR, POW, A_RULE, STEP, CAP, CAP_SEARCH = 0.03, 0.80, 0.85, 50, 1500, 6000
R_SIM, SEED_SIM, BLOCK = 2000, 20261120, S.MEAN_BLOCK
NS_AN = (50, 100, 150, 250, 375, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000, 7500, 10000)
NS_SIM = (100, 250, 500, 750, 1000, 1500, 2500)
EFF = {"decl": (-0.885, -0.304), "half": (-0.4425, -0.152), "zero": (0.0, 0.0)}      # Δ % H1, H2: исторический (потолок) / половина / нуль
A_LIST = (0.85, 3.0, 4.0, 5.0)
SAMPLES = ("act", "act_noday", "all", "all_noday")
SIM_SAMPLES = ("act", "act_noday")
COLS = ("H1", "H2", "GK2", "GK3", "Gavg")
OWN = ("dre_power.py", "a_eval_stat.py", "w15_eval.py")
ND = NormalDist()
Z95 = ND.inv_cdf(0.95)


def load(ps: C.Paths | None = None) -> dict:
    ps = ps or C.Paths(wave=E.WAVE)
    if not E.avail("DR", ps, C.read_cp(ps.ckpt)):
        raise SystemExit("нет ключа S.W15.DR.eval или каталога рядов DR — расчёт не строится")
    inp = E.load("DR", ps)
    ls = dict(T.losses(inp["rv"], inp["F"]), **inp.get("L", {}))
    tp = pd.DatetimeIndex(inp["tp"])
    if len(tp) != 2198 or str(tp[0].date()) != "2018-01-04" or str(tp[-1].date()) != "2026-11-10" or int((tp == DAY).sum()) != 1:
        raise SystemExit("D_M не те: нужны 2198 дат 2018-01-04…2026-11-10 с одной 24.02.2022")
    act = np.asarray(inp["F"][DRE] != inp["F"][W9])
    i0 = int(np.argmax(act))
    if not (act.any() and act[i0:].all() and not act[:i0].any()):
        raise SystemExit("активные даты DRe — не непрерывный хвост от первой активной даты")
    L = {k: np.asarray(ls[k], float) for k in (DRE, DRR, W9, "K2", "K3")}
    return dict(L=L, tp=tp, act=act, inputs=dict(inp["inputs"]), root=ps.root, ps=ps)


def columns(L: dict) -> tuple:
    h1 = L[W9] - L[DRE]
    c = {"H1": h1, "H2": L[DRR] - L[DRE], "GK2": h1 - THR * L["K2"], "GK3": h1 - THR * L["K3"], "Gavg": h1 - THR * 0.5 * (L["K2"] + L["K3"])}
    base = {"H1": L[W9], "H2": L[DRR], "GK2": L["K2"], "GK3": L["K3"], "Gavg": 0.5 * (L["K2"] + L["K3"])}
    return c, base


def masks(tp, act) -> dict:
    day = np.asarray(tp == DAY)
    return {"act": act, "act_noday": act & ~day, "all": np.ones(len(tp), bool), "all_noday": ~day}


def sb_idx(N: int, m: int, R: int = R_SIM, block: int = BLOCK, seed: int = SEED_SIM) -> np.ndarray:
    """Стационарный бутстрап длины m из ряда длины N (по кругу) — порядок вызовов ГСЧ как в `S.stat_idx`; при m = N — сам `S.stat_idx`."""
    if m == N:
        return S.stat_idx(N, R, block, seed)
    rng = np.random.default_rng(seed)
    idx = np.empty((R, m), np.int32)
    idx[:, 0] = rng.integers(0, N, R)
    for t in range(1, m):
        new = rng.random(R) < 1.0 / block
        idx[:, t] = np.where(new, rng.integers(0, N, R), (idx[:, t - 1] + 1) % N)
    return idx


def power_an(mu: float, sig: float, n: int, alpha: float, s: int = 1) -> float:
    """Односторонний тест «s·E d > 0» с HAC-ошибкой σ_LR/√n, нормальная точка: Φ(s·μ√n/σ − z_{1−α})."""
    return float(ND.cdf(s * mu * math.sqrt(n) / sig - ND.inv_cdf(1 - alpha)))


def n_req(mu: float, sig: float, alpha: float, s: int = 1) -> float:
    if not s * mu > 0:
        return float("nan")
    return float(math.ceil(((ND.inv_cdf(1 - alpha) + ND.inv_cdf(POW)) * sig / abs(mu)) ** 2))


def hw(sig: float, n: int, q: float) -> float:
    return 100.0 * Z95 * sig / math.sqrt(n) / q


def sim(cc: dict, n: int, names=COLS) -> dict:
    """R повторов длины n стационарным бутстрапом центрированных разностей; на повтор — среднее m0 и HAC-ошибка σ_LR(лаг nw_lag(n))/√n (= знаменатель `dm_nw`)."""
    N = len(next(iter(cc.values())))
    idx, lag = sb_idx(N, n), S.nw_lag(n)
    out = {}
    for c in names:
        X = cc[c][idx]
        out[c] = (X.mean(axis=1), np.array([S.sigma_lr(r, lag) for r in X]) / math.sqrt(n))
        for i in range(3):                       # сторож: p этого пути = p_one `S.dm_nw` (d = X, модель = 0)
            if abs(float(pvals(out[c][0][i:i + 1], out[c][1][i:i + 1], 0.0)[0]) - S.dm_nw(X[i], np.zeros(n), lag)["p_one"]) > 1e-12:
                raise SystemExit("p моделирования ≠ dm_nw — отказ")
    return out


def pvals(m0, se, mu: float, s: int = 1) -> np.ndarray:
    z = np.where(se > 0, s * (m0 + mu) / np.where(se > 0, se, 1.0), np.nan)
    return np.where(np.isfinite(z), 0.5 * np.vectorize(math.erfc)(z / math.sqrt(2.0)), 1.0)


class Ctx:
    """σ, уровни и центрированные разности одной выборки."""

    def __init__(self, c: dict, base: dict, m: np.ndarray):
        self.n = int(m.sum())
        self.lag = S.nw_lag(self.n)
        self.x = {k: c[k][m] for k in COLS}
        self.q = {k: float(base[k][m].mean()) for k in COLS}
        self.sig = {k: S.sigma_lr(self.x[k], self.lag) for k in COLS}
        self.cc = {k: self.x[k] - self.x[k].mean() for k in COLS}
        self.qmax = max(self.q["GK2"], self.q["GK3"])

    def mu(self, col: str, eff: float = 0.0, A: float | None = None) -> float:
        """Сдвиг разности: H1/H2 — по Δ % (минус — DRe лучше); D^b, D̄ — по истинной добавке A п.п."""
        if A is not None:
            return (A / 100.0 - THR) * self.q[col]
        return -eff / 100.0 * self.q[col]


def claims(cx: Ctx) -> list:
    """(claim, колонка, знак, α, сценарий, μ): H1 при 0,05; H2 и G+ при 0,025 (первый шаг Холма) и 0,05; G− средним D̄ при 0,05 (основной) и по b при 0,025 (Бонферрони, объявлен в GATES_K)."""
    out = []
    for sc, (e1, e2) in EFF.items():
        out.append(("H1", "H1", 1, 0.05, sc, cx.mu("H1", e1)))
        out += [("H2", "H2", 1, a, sc, cx.mu("H2", e2)) for a in (0.025, 0.05)]
    for A in A_LIST[1:]:
        out += [("Gplus_" + b, "G" + b, 1, a, "A%g" % A, cx.mu("G" + b, A=A)) for b in ("K2", "K3") for a in (0.025, 0.05)]
    out += [("Gminus_avg", "Gavg", -1, 0.05, "A%g" % A, cx.mu("Gavg", A=A)) for A in (0.85, 3.0)]
    out += [("Gminus_" + b, "G" + b, -1, 0.025, "A0.85", cx.mu("G" + b, A=0.85)) for b in ("K2", "K3")]
    return out


def _row(rows: list, kind, sample, claim, scen, alpha, n, value, mcse=np.nan, note=""):
    rows.append(dict(key="%s|%s|%s|%s|%s|%s" % (kind, sample, claim, scen, "" if alpha != alpha else "%g" % alpha, n), kind=kind, sample=sample, claim=claim, scen=scen,
                     alpha=alpha, n=n, value=float(value), mcse=float(mcse), note=note))


def recon(L: dict, root: Path, rows: list) -> None:
    """Пункт 1: (hi − lo)/2 бутстрапа T1 (0,84) против 1,6449·σ_LR/√n (T3, 0,875) — разложение по шагам."""
    d, qb = L[DRE] - L[W9], float(L[W9].mean())
    n = len(d)
    t1 = pd.read_csv(Path(root) / OUT / "DRE_HIST_T1.csv", comment="#")
    r = t1[t1["base"] == W9].iloc[0]
    ci = S.boot_ci(L[DRE], L[W9], S.idx_for(n))
    if "%.12g" % ci["lo90"] != "%.12g" % r["lo90_pct"] or "%.12g" % ci["hi90"] != "%.12g" % r["hi90_pct"]:
        raise SystemExit("интервал бутстрапа ≠ DRE_HIST_T1.csv — отказ до записи")
    bm = d[S.idx_for(n)].mean(axis=1)
    u = d - d.mean()
    g = np.array([float((u * np.roll(u, -k)).sum()) / n for k in range(n)])
    k = np.arange(1, n)
    v_sb = (g[0] + 2.0 * np.sum((1 - k / n) * (1 - 1.0 / BLOCK) ** k * g[1:])) / n
    vals = [("hw_t1_percentile", (ci["hi90"] - ci["lo90"]) / 2, "(hi − lo)/2 перцентильного 90 % интервала T1"),
            ("ci_center_shift", (ci["hi90"] + ci["lo90"]) / 2 - ci["delta_pct"], "центр интервала − точка Δ, п.п."),
            ("hw_boot_sd", 100 * Z95 * float(bm.std(ddof=1)) / qb, "1,6449·sd бутстрап-средних (форма распределения снята)"),
            ("hw_sb_theory", 100 * Z95 * math.sqrt(v_sb) / qb, "теория стационарного бутстрапа: веса (1 − 1/20)^k на всех лагах, круговые γ"),
            ("var_ratio_theory_emp", v_sb / float(bm.var(ddof=1)) - 1, "теория / эмпирика бутстрапа − 1 (ошибка Монте-Карло B = 10 000)"),
            ("lagterm_nw8", float(2 * np.sum((1 - k[:8] / 9) * g[1:9]) / g[0]), "2Σ(1 − k/9)ρ_k, k = 1…8: поправка NW к γ0"),
            ("lagterm_sb_1_8", float(2 * np.sum((1 - k[:8] / n) * (1 - 1.0 / BLOCK) ** k[:8] * g[1:9]) / g[0]), "2Σ(1 − k/n)(1 − 1/20)^k ρ_k, k = 1…8: поправка бутстрапа"),
            ("lagterm_sb_9_n", float(2 * np.sum((1 - k[8:] / n) * (1 - 1.0 / BLOCK) ** k[8:] * g[9:]) / g[0]), "то же, k = 9…n − 1")]
    vals += [("hw_nw_lag%d" % lg, 100 * Z95 * S.sigma_lr(d, lg) / math.sqrt(n) / qb, "1,6449·σ_LR(NW, лаг %d)/√n/Q_W9" % lg) for lg in (0, 5, 8, 20, 40)]
    for nm, v, note in vals:
        _row(rows, "recon", "all", "H1", nm, np.nan, n, v, note=note)


def tie_t3(cxs: dict, root: Path) -> None:
    t3 = pd.read_csv(Path(root) / OUT / "DRE_HIST_T3.csv", comment="#")
    for smp, lab in (("all", "2198 дат"), ("all_noday", "без 24.02.2022 (2197)")):
        for col, pair in (("H1", "DRe−W9-U1n"), ("H2", "DRe−W15-DRr")):
            r = t3[(t3["pair"] == pair) & (t3["sample"] == lab)].iloc[0]
            cx = cxs[smp]
            for a, b in ((cx.sig[col], r["sigma_lr"]), (hw(cx.sig[col], cx.n, cx.q[col]), r["halfwidth90_pct"])):
                if "%.12g" % a != "%.12g" % float(b):
                    raise SystemExit("%s %s: %.12g ≠ DRE_HIST_T3.csv %.12g — отказ до записи" % (pair, lab, a, float(b)))


def _search(cx: Ctx, col: str, s: int, alpha: float, mu: float, union: tuple | None = None) -> tuple:
    """N_H по правилу GATES_K: наименьшее кратное 50 с мощностью ≥ 0,80 аналитически и моделированием."""
    if union:
        na = min(n_req(cx.mu(c, A=A_RULE), cx.sig[c], alpha, s) for c in union)
    else:
        na = n_req(mu, cx.sig[col], alpha, s)
    n = int(math.ceil(na / STEP) * STEP)
    while n <= CAP_SEARCH:
        r = sim(cx.cc, n, union or (col,))
        rej = np.zeros(R_SIM, bool)
        for c in (union or (col,)):
            rej |= pvals(*r[c], cx.mu(c, A=A_RULE) if union else mu, s) < alpha
        if rej.mean() >= POW:
            return int(math.ceil(na)), n, float(rej.mean())
        n += STEP
    return int(math.ceil(na)), -1, float("nan")


def horizon(cxs: dict, spy: float, rows: list) -> int:
    nh = None
    for var, smp, col, alpha, un in (("main", "act", "Gavg", 0.05, None), ("noday", "act_noday", "Gavg", 0.05, None),
                                     ("bonf", "act", "Gavg", 0.025, ("GK2", "GK3")), ("all", "all", "Gavg", 0.05, None)):
        cx = cxs[smp]
        na, ns, pw = _search(cx, col, -1, alpha, cx.mu(col, A=A_RULE), un)
        if var == "main":
            nh = ns
        for nm, v in (("n_analytic", na), ("N_H", ns), ("sim_power_at_N_H", pw), ("years_at_N_H", ns / spy if ns > 0 else np.nan), ("over_cap", float(ns > CAP or ns < 0))):
            _row(rows, "horizon", smp, "Gminus_avg" if un is None else "Gminus_bonf", var + ":" + nm, alpha, 0, v,
                 note="правило: кратное %d, мощность ≥ %.2f аналитически и моделированием при A = %g п.п.; лет — при %.1f сессиях в год" % (STEP, POW, A_RULE, spy))
    if nh is None or nh < 0:
        raise SystemExit("горизонт не найден до %d пар — вопрос владельцу" % CAP_SEARCH)
    return nh


def _procedure(cx: Ctx, n: int, rows: list) -> None:
    """Совместно по одному бутстрапу: H1 → (Холм из двух: H2, цель достигнута [IU: обе D^b]); цель не достигнута — D̄ при 0,05."""
    r = sim(cx.cc, n)
    hist = (-100 * cx.x["H1"].mean() / cx.q["H1"], -100 * cx.x["H2"].mean() / cx.q["H2"])
    sc = {"null": (0.0, 0.0), "decl": EFF["decl"], "half": EFF["half"], "hist_act": hist}
    sc.update({"goalA%g" % A: (-A * cx.qmax / cx.q["H1"], EFF["decl"][1]) for A in (3.0, 4.0, 5.0)})
    for nm, (e1, e2) in sc.items():
        m1 = cx.mu("H1", e1)
        mu = {"H1": m1, "H2": cx.mu("H2", e2), "GK2": m1 - THR * cx.q["GK2"], "GK3": m1 - THR * cx.q["GK3"], "Gavg": m1 - THR * cx.q["Gavg"]}
        p = {c: pvals(*r[c], mu[c]) for c in ("H1", "H2", "GK2", "GK3")}
        pg, pm = np.maximum(p["GK2"], p["GK3"]), pvals(*r["Gavg"], mu["Gavg"], -1)
        h1 = p["H1"] < 0.05
        lo, hi = np.minimum(p["H2"], pg), np.maximum(p["H2"], pg)
        first = h1 & (lo < 0.025)
        both = first & (hi < 0.05)
        h2 = (first & (p["H2"] <= pg)) | both
        gp = (first & (pg < p["H2"])) | both
        gm = pm < 0.05
        A2, A3 = 100 * m1 / cx.q["GK2"], 100 * m1 / cx.q["GK3"]
        note = "Δ1 = %s %%, Δ2 = %s %%, A_K2 = %s п.п., A_K3 = %s п.п." % tuple(("%.4g" % (x + 0.0)).replace(".", ",").replace("-", "−") for x in (e1, e2, A2, A3))
        for k, v in (("P_H1", h1), ("P_H2", h2), ("P_goal_yes", gp), ("P_goal_no", gm), ("P_goal_undet", ~gp & ~gm), ("P_contra", gp & gm)):
            _row(rows, "procedure", "act", k, nm, 0.05, n, v.mean(), math.sqrt(v.mean() * (1 - v.mean()) / R_SIM), note)


def compute(ps: C.Paths | None = None) -> dict:
    data = load(ps)
    c, base = columns(data["L"])
    mk = masks(data["tp"], data["act"])
    cxs = {s: Ctx(c, base, mk[s]) for s in SAMPLES}
    tie_t3(cxs, data["root"])
    rows: list = []
    recon(data["L"], data["root"], rows)
    yrs = pd.Series(data["tp"].year)
    spy = float(yrs[(yrs >= 2018) & (yrs <= 2025)].value_counts().mean())
    _row(rows, "calendar", "all", "", "sessions_per_year_2018_2025", np.nan, 0, spy, note="среднее число дат t⁺ в полных годах 2018–2025 D_M")
    for s, cx in cxs.items():
        for k in COLS:
            for nm, v in (("n", cx.n), ("lag", cx.lag), ("mean_pct", 100 * cx.x[k].mean() / cx.q[k]), ("q_base", cx.q[k]), ("sd", cx.x[k].std(ddof=1)), ("sigma_lr", cx.sig[k]),
                          ("rho1", np.corrcoef(cx.x[k][:-1], cx.x[k][1:])[0, 1])):
                _row(rows, "sigma", s, k, nm, np.nan, cx.n, v)
        _row(rows, "sigma", s, "GK2~GK3", "corr", np.nan, cx.n, np.corrcoef(cx.x["GK2"], cx.x["GK3"])[0, 1])
    nh = horizon(cxs, spy, rows)
    for s, cx in cxs.items():
        for n in sorted(set(NS_AN) | {nh}):
            for k in COLS:
                _row(rows, "hw_pct", s, k, "", np.nan, n, hw(cx.sig[k], n, cx.q[k]), note="полуширина 90 %, % Q базы (H1, H2) или п.п. Q_b (G*)")
            for b in ("K2", "K3"):
                _row(rows, "hw_A", s, "A_" + b, "", np.nan, n, hw(cx.sig["H1"], n, cx.q["G" + b]), note="полуширина 90 % добавки A_b, п.п.")
            for cl, col, sg, a, sc, mu in claims(cx):
                _row(rows, "power_an", s, cl, sc, a, n, power_an(mu, cx.sig[col], n, a, sg))
        for cl, col, sg, a, sc, mu in claims(cx):
            _row(rows, "n_req", s, cl, sc, a, 0, n_req(mu, cx.sig[col], a, sg), note="n для мощности 0,80 (аналитически)")
    for s in SIM_SAMPLES:
        cx = cxs[s]
        for n in sorted(set(NS_SIM) | {nh}):
            r = sim(cx.cc, n)
            for k in COLS:
                cov = np.abs(r[k][0]) <= Z95 * r[k][1]
                _row(rows, "sim_cov", s, k, "", 0.10, n, cov.mean(), math.sqrt(cov.mean() * (1 - cov.mean()) / R_SIM), "покрытие 90 % HAC-интервала")
            for cl, col, sg, a, sc, mu in claims(cx):
                rej = pvals(*r[col], mu, sg) < a
                _row(rows, "power_sim", s, cl, sc, a, n, rej.mean(), math.sqrt(rej.mean() * (1 - rej.mean()) / R_SIM))
            for A in A_LIST[1:]:
                for a in (0.025, 0.05):
                    rej = (pvals(*r["GK2"], cx.mu("GK2", A=A)) < a) & (pvals(*r["GK3"], cx.mu("GK3", A=A)) < a)
                    _row(rows, "power_sim", s, "Gplus_IU", "A%g" % A, a, n, rej.mean(), math.sqrt(rej.mean() * (1 - rej.mean()) / R_SIM), "обе D^b при уровне α (IU)")
    _procedure(cxs["act"], nh, rows)
    df = pd.DataFrame(rows)
    if df["key"].duplicated().any():
        raise SystemExit("дубли ключей в DRE_POWER: %s" % df.loc[df["key"].duplicated(), "key"].tolist()[:3])
    return dict(df=df, inputs=data["inputs"], root=data["root"], nh=nh, ps=data["ps"])


def _shas(res: dict) -> tuple:
    root = Path(res["root"])
    ins = dict(res["inputs"])
    ins.update({"docs/otchety/harj_struct/DRE/" + n: C.sha(root / OUT / n) for n in ("DRE_HIST_T1.csv", "DRE_HIST_T3.csv")})     # метка пути постоянна; sha — читаемого файла
    return E.sha_text(*OWN), "; ".join("%s=%s" % kv for kv in sorted(ins.items()))


def texts(res: dict) -> dict:
    code, ins = _shas(res)
    head = ("# {\"v\": \"%s\"} · %s · статус: %s\n# код sha256 (%s): %s · R = %d, seed %d, средний блок %d; DM — Ньюи–Уэст, лаг nw_lag(n); правило N_H — GATES_K\n# входы sha256: %s\n"
            % (V, CSV_NAME, STATUS, " + ".join(OWN), code, R_SIM, SEED_SIM, BLOCK, ins))
    return {CSV_NAME: head + res["df"].to_csv(index=False, lineterminator="\n", float_format="%.12g")}


def parse(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), comment="#", keep_default_na=False, na_values=[""])


def _f(v: float, d: int = 3) -> str:
    if v != v:
        return "—"
    return ("%.*f" % (d, v)).replace("-", "−").replace(".", ",")


def _a(a: float) -> str:
    return ("%g" % a).replace(".", ",")


def _i(v: float) -> str:
    return "—" if v != v else "{:,}".format(int(round(v))).replace(",", " ")


def render(df: pd.DataFrame) -> dict:
    """Таблицы документа — только из DRE_POWER.csv (ключ → value)."""
    g = dict(zip(df["key"], df["value"]))
    mc = dict(zip(df["key"], df["mcse"]))

    def v(kind, smp, cl, sc, a, n):
        return g["%s|%s|%s|%s|%s|%s" % (kind, smp, cl, sc, "" if a is None else "%g" % a, n)]
    nh = int(v("horizon", "act", "Gminus_avg", "main:N_H", 0.05, 0))
    out = {}
    rc = df[df["kind"] == "recon"]
    out["recon"] = "| величина | значение | что это |\n|---|---|---|\n" + "\n".join("| `%s` | %s | %s |" % (r.scen, _f(r.value, 4), r.note) for r in rc.itertuples())
    lines = ["| выборка | дат | лаг | H1: Δ %, σ_LR | H2: Δ %, σ_LR | D^K2: среднее % Q_K2, σ_LR | D̄: σ_LR | ρ1 H1 | corr(D^K2, D^K3) |", "|---|---|---|---|---|---|---|---|---|"]
    for s in SAMPLES:
        nn = int(df[(df["kind"] == "sigma") & (df["sample"] == s) & (df["claim"] == "H1") & (df["scen"] == "n")]["value"].iloc[0])
        sg = lambda cl, nm: v("sigma", s, cl, nm, None, nn)  # noqa: E731
        lines.append("| %s | %s | %d | %s; %s | %s; %s | %s; %s | %s | %s | %s |" % (s, _i(nn), int(sg("H1", "lag")), _f(-sg("H1", "mean_pct")), _f(sg("H1", "sigma_lr"), 5), _f(-sg("H2", "mean_pct")),
                     _f(sg("H2", "sigma_lr"), 5), _f(sg("GK2", "mean_pct")), _f(sg("GK2", "sigma_lr"), 5), _f(sg("Gavg", "sigma_lr"), 5), _f(sg("H1", "rho1")), _f(v("sigma", s, "GK2~GK3", "corr", None, nn), 4)))
    out["sigma"] = "\n".join(lines)
    ns = sorted({250, 500, 1000, 1500, 2500, 5000, nh})
    lines = ["| n | H1 Δ %: act | H1 Δ %: act без дня | H2 Δ %: act | A_K2 п.п.: act | A_K3 п.п.: act | покрытие 90 % H1 (модел.) | покрытие 90 % D̄ (модел.) |", "|---|---|---|---|---|---|---|---|"]
    for n in ns:
        cov = lambda k: ("%s ± %s" % (_f(g["sim_cov|act|%s||0.1|%d" % (k, n)]), _f(mc["sim_cov|act|%s||0.1|%d" % (k, n)]))) if "sim_cov|act|%s||0.1|%d" % (k, n) in g else "—"  # noqa: E731
        lines.append("| %s%s | %s | %s | %s | %s | %s | %s | %s |" % (_i(n), " (N_H)" if n == nh else "", _f(v("hw_pct", "act", "H1", "", None, n)), _f(v("hw_pct", "act_noday", "H1", "", None, n)), _f(v("hw_pct", "act", "H2", "", None, n)),
                     _f(v("hw_A", "act", "A_K2", "", None, n)), _f(v("hw_A", "act", "A_K3", "", None, n)), cov("H1"), cov("Gavg")))
    out["precision"] = "\n".join(lines)
    rowsP = [("H1, Δ −0,885 % (потолок)", "H1", "decl", 0.05), ("H1, Δ −0,4425 % (половина)", "H1", "half", 0.05), ("H1, Δ = 0 (размер)", "H1", "zero", 0.05),
             ("H2, Δ −0,304 %", "H2", "decl", 0.025), ("H2, Δ −0,152 %", "H2", "half", 0.025), ("H2, Δ = 0 (размер)", "H2", "zero", 0.025),
             ("цель не достигнута (D̄), A = 0,85", "Gminus_avg", "A0.85", 0.05), ("цель не достигнута (D̄), A = 3 (размер)", "Gminus_avg", "A3", 0.05),
             ("цель достигнута, D^K2, A = 4", "Gplus_K2", "A4", 0.025), ("цель достигнута, D^K2, A = 5", "Gplus_K2", "A5", 0.025), ("цель достигнута, D^K2, A = 3 (размер)", "Gplus_K2", "A3", 0.025)]
    for s in SIM_SAMPLES:
        nsp = sorted({250, 500, 1000, 1500, 2500, nh})
        lines = ["| утверждение (α) | " + " | ".join("n = %s%s" % (_i(n), " (N_H)" if n == nh else "") for n in nsp) + " |", "|---" * (len(nsp) + 1) + "|"]
        for lab, cl, sc, a in rowsP:
            cell = []
            for n in nsp:
                ks = "power_sim|%s|%s|%s|%g|%d" % (s, cl, sc, a, n)
                cell.append("%s / %s" % (_f(v("power_an", s, cl, sc, a, n), 2), _f(g[ks], 2) if ks in g else "—"))
            lines.append("| %s (%s) | %s |" % (lab, _a(a), " | ".join(cell)))
        for A in (4.0, 5.0):
            cell = ["— / %s" % (_f(g["power_sim|%s|Gplus_IU|A%g|0.025|%d" % (s, A, n)], 2) if "power_sim|%s|Gplus_IU|A%g|0.025|%d" % (s, A, n) in g else "—") for n in nsp]
            lines.append("| цель достигнута, обе D^b (IU), A = %g (0,025) | %s |" % (A, " | ".join(cell)))
        out["power_" + s] = "\n".join(lines)
    lines = ["| утверждение (α) | act | act без дня | all | all без дня |", "|---|---|---|---|---|"]
    for lab, cl, sc, a in [x for x in rowsP if "размер" not in x[0]] + [("цель не достигнута, D^K2 (Бонферрони), A = 0,85", "Gminus_K2", "A0.85", 0.025)]:
        lines.append("| %s (%s) | %s |" % (lab, _a(a), " | ".join(_i(v("n_req", s, cl, sc, a, 0)) for s in SAMPLES)))
    out["nreq"] = "\n".join(lines)
    lines = ["| вариант правила | выборка σ | n аналитически | N_H (≥ 0,80 и моделированием) | мощность моделирования при N_H | лет при %s сессиях в год |" % _f(v("calendar", "all", "", "sessions_per_year_2018_2025", None, 0), 1), "|---|---|---|---|---|---|"]
    for var, smp, cl, a, lab in (("main", "act", "Gminus_avg", 0.05, "основной: D̄ при 0,05"), ("noday", "act_noday", "Gminus_avg", 0.05, "без 24.02.2022"),
                                 ("bonf", "act", "Gminus_bonf", 0.025, "объявленный в GATES_K: по b при 0,025"), ("all", "all", "Gminus_avg", 0.05, "σ по всем 2198 датам")):
        h = lambda nm: v("horizon", smp, cl, var + ":" + nm, a, 0)  # noqa: E731
        lines.append("| %s | %s | %s | %s | %s ± %s | %s |" % (lab, smp, _i(h("n_analytic")), _i(h("N_H")), _f(h("sim_power_at_N_H"), 3), _f(math.sqrt(h("sim_power_at_N_H") * (1 - h("sim_power_at_N_H")) / R_SIM), 3), _f(h("years_at_N_H"), 1)))
    out["horizon"] = "\n".join(lines)
    lines = ["| сценарий (истина) | P(H1) | P(H2) | P(цель достигнута) | P(цель не достигнута) | P(не определено) | P(противоречие) | что задано |", "|---|---|---|---|---|---|---|---|"]
    for sc in ("null", "decl", "half", "hist_act", "goalA3", "goalA4", "goalA5"):
        p = lambda k: v("procedure", "act", k, sc, 0.05, nh)  # noqa: E731
        note = df.loc[df["key"] == "procedure|act|P_H1|%s|0.05|%d" % (sc, nh), "note"].iloc[0]
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (sc, *[_f(p(k), 3) for k in ("P_H1", "P_H2", "P_goal_yes", "P_goal_no", "P_goal_undet", "P_contra")], note))
    out["procedure"] = "\n".join(lines) + "\n\nn = %s пар (N_H), R = %d, ошибка Монте-Карло ≤ %s." % (_i(nh), R_SIM, _f(0.5 / math.sqrt(R_SIM), 3))
    out["nh"] = "**N_H = %s закрытых перспективных пар** (≈ %s лет при %s сессиях в год)." % (_i(nh), _f(v("horizon", "act", "Gminus_avg", "main:years_at_N_H", 0.05, 0), 1), _f(v("calendar", "all", "", "sessions_per_year_2018_2025", None, 0), 1))
    return out


BLK = re.compile(r"(<!-- dre_power:(\w+) -->\n)(.*?)(<!-- /dre_power:\2 -->)", re.S)


def fill(doc: str, blocks: dict, strict: bool = True) -> str:
    """Подставляет блоки. strict: непустой блок с иным содержимым — отказ (повторная запись иным содержимым)."""
    seen = set()

    def sub(m):
        nm, cur = m.group(2), m.group(3)
        if nm not in blocks:
            raise SystemExit("в %s неизвестный блок %s" % (DOC_NAME, nm))
        seen.add(nm)
        new = blocks[nm].rstrip("\n") + "\n"
        if strict and cur.strip() and cur != new:
            raise SystemExit("блок %s в %s уже заполнен иным содержимым — отказ до записи" % (nm, DOC_NAME))
        return m.group(1) + new + m.group(4)
    out = BLK.sub(sub, doc)
    if seen != set(blocks):
        raise SystemExit("в %s нет блоков: %s" % (DOC_NAME, ", ".join(sorted(set(blocks) - seen))))
    return out


def _hashes(ps: C.Paths) -> dict:
    return {p.name: C.sha(p) for p in (ps.ckpt, ps.trials)}


def write(ps: C.Paths | None = None) -> dict:
    ps = ps or C.Paths(wave=E.WAVE)
    before, res = _hashes(ps), compute(ps)
    d = Path(res["root"]) / OUT
    tx = texts(res)[CSV_NAME]
    pc, pd_ = d / CSV_NAME, d / DOC_NAME
    if pc.exists() and pc.read_text(encoding="utf-8") != tx:
        raise SystemExit("%s уже есть с иным содержимым — повторная запись отказана до записи" % CSV_NAME)
    if not pd_.exists():
        raise SystemExit("нет %s с блоками dre_power — отказ до записи" % DOC_NAME)
    doc = fill(pd_.read_text(encoding="utf-8"), render(parse(tx)))
    if _hashes(ps) != before:
        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились во время расчёта — отказ до записи")
    for p, s in ((pc, tx), (pd_, doc)):
        if not p.exists() or p.read_text(encoding="utf-8") != s:
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(s, encoding="utf-8")
            tmp.replace(p)
    return res


def check(ps: C.Paths | None = None) -> list:
    ps = ps or C.Paths(wave=E.WAVE)
    before, res = _hashes(ps), compute(ps)
    d, bad = Path(res["root"]) / OUT, []
    tx = texts(res)[CSV_NAME]
    if not (d / CSV_NAME).exists() or (d / CSV_NAME).read_text(encoding="utf-8") != tx:
        bad.append("%s ≠ пересчёту из сохранённых рядов" % CSV_NAME)
    else:
        doc = (d / DOC_NAME).read_text(encoding="utf-8") if (d / DOC_NAME).exists() else ""
        try:
            if fill(doc, render(parse(tx)), strict=False) != doc:
                bad.append("блоки %s ≠ отрисовке из %s" % (DOC_NAME, CSV_NAME))
        except SystemExit as e:
            bad.append(str(e))
    return bad + ([] if _hashes(ps) == before else ["CHECKPOINT/ALL_TRIALS изменились — проверка не только читает"])


def main(a: list) -> int:
    if a == ["--write"]:
        res = write()
        print("записано: %s, блоки %s; N_H = %d" % (CSV_NAME, DOC_NAME, res["nh"]))
        return 0
    if a == ["--check"]:
        bad = check()
        print("\n".join(bad) or "OK: DRE_POWER.csv = пересчёту; блоки KRITERII.md = отрисовке из CSV; CHECKPOINT/ALL_TRIALS не тронуты")
        return 1 if bad else 0
    print("использование: --write | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
