"""UE: миры синтетического допуска и путь выпуска на синтетическом Y (карточка `docs/otchety/harj_struct/DRE/UE/CARD.md` разд. 7–8; гейты `UE/GATES_KB.md`; seeds — `UE/SEEDS.md`).
Статус: DEVELOPMENT. Реальная RV не читается: кадр — `wdr_walk.syn_frame()` (реальные календарь, W9 = F⁰, S-RCK, склад wdr-1; поле rv = NaN).
Архивные ряды W15-DRe и RG-e в мирах не читаются (класс № 198); обращений к `D["x"]["rv"]` нет (проверяет `due_syn_chk --pre scan`).
Y_i = μ_i·exp(−σ₀²/2 + σ₀ξ_i), σ₀ = 0,5, ξ = `default_rng(seed).standard_normal(2198)`. Генерация треугольная (по месяцам переоценки, внутри месяца по строкам): в начале месяца DRe^gen по пулу
ТОЛЬКО этого месяца (`wdr_walk.walk(pool=…)`), метка ℓ_i — `drg_syn._lab_i` (собственная реализация, не `drg_rule.labels`), x^gen_i — своя реализация (пара по маске t⁺ == d_i, не `searchsorted`),
μ_i = RG^gen_i·exp(β*·x^gen_i). Путь выпуска (`path`) — те же функции, что на реальных данных: `wdr_walk.assemble(walk)`, `drg_rule.switch(labels)`, `due_rule.build` (№ 182 в); показатели — из массивов F, которые вернул `build` (№ 205).
Миры (kind): null (β* = 0, μ = RG^syn), ue (β* = 0,35), rev (β* = −0,35), c (μ = RG^syn·e^{0,05}), w0w (Y = `wk_syn.null`, истина W9).
Сторож seeds: миры отказывают для 49600…49699 без `admit=True` (ставит только `due_syn_chk.admit` после замка).
API: guard, frame, xi_of, gen, world, path, rg_bad, cost, price, share, evaluate, syn."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import drg_rule as GR  # noqa: E402
from models_v2.s18 import drg_syn as RS  # noqa: E402
from models_v2.s18 import due_rule as DU  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import wdr_walk as DW  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402

S0, BETA_UE, C_C = KS.S0, 0.35, 0.05
SEEDS_ADMIT = (49600, 49699)
N_D, N_S, N_ACT = 2198, 1548, 75
KINDS = {"null": (0.0, 0.0), "ue": (BETA_UE, 0.0), "rev": (-BETA_UE, 0.0), "c": (0.0, C_C)}     # kind -> (β*, c*)
B8_MAX, NZ_MIN, N_B8 = 0.50, 0.40, 5      # пороги допуска (CARD разд. 8), объявлены до счёта
_feq = DU._feq


def guard(seed: int, admit: bool = False) -> None:
    """Сторож seeds допуска: 49600…49699 без флага `admit=True` — отказ."""
    if SEEDS_ADMIT[0] <= int(seed) <= SEEDS_ADMIT[1] and not admit:
        raise SystemExit("seed %d из диапазона допуска 49600…49699 без admit=True — отказ" % seed)


def frame() -> dict:
    """Кадр + множество оценки S (строки активных месяцев UE с конечным x, 1548) и сведения для проверок. Пара сессии — по маске (t⁺ == d_i, k < i), не `searchsorted`."""
    D = DW.syn_frame()
    n, d, tp = len(D["F0"]), D["d"], D["tp"]
    idx = np.arange(n)
    npair = np.array([int(((tp == d[i]) & (idx < i)).sum()) for i in range(n)])
    pos, act = YA.month_starts(D["x"]["d"]), []
    S_act = np.zeros(n, bool)
    for a, b in zip(pos, pos[1:] + [n]):
        if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL:
            S_act[a:b] = True
            act.append(a)
    return dict(D, S=S_act & (npair == 1), S_act=S_act, n_act=len(act), first_act=d[act[0]] if act else None, nopair=np.flatnonzero(npair == 0),
                multipair=int((npair > 1).sum()), tp_incr=bool((np.diff(tp) > np.timedelta64(0)).all()))


def xi_of(seed: int, n: int = N_D) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n)


def _x_i(d, tp, y, w9, dre, i: int) -> float:
    """x^gen строки i своей реализацией: пара сессии d_i — единственная строка k < i с t⁺_k = d_i (булева маска); den = max(W9_k, DRe_k); x = max(0, ln(Y_k/den)); нет пары / нет Y_k → NaN."""
    m = np.flatnonzero((tp == d[i]) & (np.arange(len(d)) < i))
    if len(m) > 1:
        raise SystemExit("несколько пар с t⁺ = d (строка %d) — отказ" % i)
    if len(m) == 0 or not np.isfinite(y[m[0]]):
        return float("nan")
    k = m[0]
    return float(np.maximum(0.0, np.log(np.float64(y[k]) / np.maximum(np.float64(w9[k]), np.float64(dre[k])))))


def gen(D: dict, xi: np.ndarray, beta: float = 0.0, c: float = 0.0) -> dict:
    """Треугольная генерация (CARD разд. 7): -> dict(Y, mu, lab, DRe, RG, x) — все по строкам D_M. μ_i = RG^gen_i·exp(β x^gen_i) (x NaN → RG^gen_i), для c ≠ 0: RG^gen_i·e^{c}."""
    n, d, tp, w9 = len(xi), D["d"], D["tp"], D["F0"]
    Y, mu, RGg, DRe, X = (np.full(n, np.nan) for _ in range(5))
    lab = np.zeros(n, bool)
    empty = np.array([], int)
    starts = YA.month_starts(D["x"]["d"])
    for a, b in zip(starts, starts[1:] + [n]):
        P = RL.pool_of("CK", None, D["x"], a)                  # пары с t⁺ ≤ d_a — уже порождены (j < a)
        Ds = KS.with_rv(D, Y)                                  # Y заполняется по ходу; будущее — NaN
        parts = DW.walk(Ds, "wdre", pool=lambda a_, P=P, a=a: P if a_ == a else empty)
        DRe[a:b] = DW.assemble(Ds, "wdre", parts)["F"].to_numpy()[a:b]
        for i in range(a, b):
            lab[i] = RS._lab_i(d, tp, Y, i)
            RGg[i] = DRe[i] if lab[i] else w9[i]
            X[i] = _x_i(d, tp, Y, w9, DRe, i)
            mu[i] = RGg[i] * np.exp(beta * X[i]) if (beta != 0.0 and np.isfinite(X[i])) else (RGg[i] * np.exp(c) if c != 0.0 else RGg[i])
            Y[i] = mu[i] * np.exp(-0.5 * S0 ** 2 + S0 * xi[i])
    return dict(Y=Y, mu=mu, lab=lab, DRe=DRe, RG=RGg, x=X)


def world(D: dict, kind: str, seed: int, admit: bool = False) -> tuple:
    """(Y, μ, gen или None) мира kind ∈ null | ue | rev | c | w0w; μ — истинное среднее (w0w: W9)."""
    guard(seed, admit)
    if kind == "w0w":
        return KS.null(D, seed), D["F0"].copy(), None
    if kind not in KINDS:
        raise SystemExit("мир %r ∉ %s" % (kind, sorted(KINDS) + ["w0w"]))
    g = gen(D, xi_of(seed, len(D["F0"])), *KINDS[kind])
    return g["Y"], g["mu"], g


def path(D: dict, Y: np.ndarray) -> dict:
    """Путь выпуска на синтетическом Y: DRe^syn = `assemble(walk)` на `with_rv(D, Y)`, RG^syn = `drg_rule.switch(labels(Y)["top"], DRe, W9)`, ряды UE — `due_rule.build`."""
    Ds = KS.with_rv(D, Y)
    de = DW.assemble(Ds, "wdre", DW.walk(Ds, "wdre"))["F"].to_numpy(np.float64)
    L = GR.labels(D["d"], D["tp"], Y)
    rg = GR.switch(L["top"], de, D["F0"])[0]
    return dict(Ds=Ds, DRe=de, RG=rg, top=np.asarray(L["top"], bool), UE=DU.build(D["d"], D["tp"], np.asarray(Y, np.float64), D["F0"], de, rg))


def rg_bad(fr: dict, RG, S, W9, DRe) -> list:
    """A-RG: строки без повышения (неактивный месяц, нет x, x = 0, β̂ = 0 — по колонкам ряда и по S кадра) — UE-x = UE-k = RG^syn; строки без ĉ > 0 или вне S — UE-c = RG^syn; повышения = RG·exp(·) — побитно."""
    x, c, k = fr["UE-x"], fr["UE-c"], fr["UE-k"]
    h, fin = x["coef"].to_numpy(np.float64) * x["z"].to_numpy(np.float64), np.isfinite(x["x"].to_numpy(np.float64))
    act, S, RG = x["active"].to_numpy(bool), np.asarray(S, bool), np.asarray(RG, np.float64)
    up = act & fin & (h > 0)
    upc = act & fin & (c["coef"].to_numpy(np.float64) > 0)
    Fx, Fc, Fk = (f["F"].to_numpy(np.float64) for f in (x, c, k))
    out = []
    for nm, ok in (("UE-x вне повышения ≠ RG", _feq(Fx[~up], RG[~up])), ("UE-k вне повышения ≠ RG", _feq(Fk[~up], RG[~up])), ("UE-c без ĉ > 0 ≠ RG", _feq(Fc[~upc], RG[~upc])),
                   ("UE-x вне S ≠ RG", _feq(Fx[~S], RG[~S])), ("UE-k вне S ≠ RG", _feq(Fk[~S], RG[~S])), ("UE-c вне S ≠ RG", _feq(Fc[~S], RG[~S])),
                   ("UE-x повышение ≠ RG·exp(βz)", _feq(Fx[up], RG[up] * np.exp(h[up]))), ("UE-c повышение ≠ RG·exp(ĉ)", _feq(Fc[upc], RG[upc] * np.exp(c["coef"].to_numpy(np.float64)[upc]))),
                   ("повышения вне S", bool((up | upc)[~S].sum() == 0))):
        if not ok:
            out.append(nm)
    return out + DU.series_bad(fr, dict(d=x["d"].to_numpy(), tp=x["t_plus"].to_numpy(), rv=x["rv"].to_numpy(np.float64), W9=W9, DRe=DRe, RG=RG))


def cost(Y, F, S) -> float:
    """Средняя QLIKE на множестве оценки S (Q_S)."""
    S = np.asarray(S, bool)
    return KS.qlike(np.asarray(Y, float)[S], np.asarray(F, float)[S])


def price(q: float, q_base: float) -> float:
    return 100.0 * (q / q_base - 1.0)


def share(q_base: float, q_x: float, q_orc: float) -> float:
    """Доля доступного эффекта (q̄_base − q̄_x)/(q̄_base − q̄_orc), q̄ — среднее по реализациям сценария. Знаменатель ≤ 0 — NaN (провал «доступного эффекта нет»), не деление."""
    den = q_base - q_orc
    return float("nan") if not den > 0 else (q_base - q_x) / den


def evaluate(D: dict, kind: str, seed: int, admit: bool = False, keep: dict | None = None) -> dict:
    """Одна реализация: мир → путь выпуска → показатели из массивов F, которые вернул `build`; неподвижная точка (A-FP), A-RG, A-F. `keep` (проверки) получает Y, mu, g, P."""
    Y, mu, g = world(D, kind, seed, admit)
    P = path(D, Y)
    if keep is not None:
        keep.update(Y=Y, mu=mu, g=g, P=P)
    fr, S, W9 = P["UE"], D["S"], D["F0"]
    F = {"W9": W9, "DRe": P["DRe"], "RG": P["RG"], "x": fr["UE-x"]["F"].to_numpy(np.float64), "c": fr["UE-c"]["F"].to_numpy(np.float64), "k": fr["UE-k"]["F"].to_numpy(np.float64)}
    x = fr["UE-x"]
    a = x[x["active"]].drop_duplicates("refit")
    a = a[np.isfinite(a["s_T"]) & (a["s_T"] > 0) & np.isfinite(a["coef"])]
    cmax = np.maximum(W9, P["DRe"])
    rec = dict(seed=seed, kind=kind, q={k: cost(Y, f, S) for k, f in F.items()}, q_mu=cost(Y, mu, S), fin=bool(all(np.isfinite(f).all() and (f > 0).all() for f in F.values())),
               months=len(a), mb_pos=float((a["coef"] > 0).mean()) if len(a) else float("nan"), bs_mean=float((a["coef"] / a["s_T"]).mean()) if len(a) else float("nan"),
               n_S=int(S.sum()), n_xfin=int((S & np.isfinite(x["x"].to_numpy(np.float64))).sum()), above=float((F["x"][S] > cmax[S]).mean()),
               rg=[] if kind == "w0w" else rg_bad(fr, P["RG"], S, W9, P["DRe"]))
    rec["fp"] = None if g is None else dict(DRe=bool(_feq(P["DRe"], g["DRe"])), lab=bool(np.array_equal(P["top"], g["lab"])), x=bool(_feq(x["x"].to_numpy(np.float64), g["x"])), RG=bool(_feq(P["RG"], g["RG"])))
    return rec


def _common(rs: list, kind: str) -> list:
    """A-F, A-FP, A-RG по каждой реализации."""
    bad = ["A-F %s seed %d: F не конечен или ≤ 0" % (kind, r["seed"]) for r in rs if not r["fin"]]
    bad += ["A-FP %s seed %d: %s ≠ генератору" % (kind, r["seed"], [k for k, v in r["fp"].items() if not v]) for r in rs if r["fp"] is not None and not all(r["fp"].values())]
    bad += ["A-RG %s seed %d: %s" % (kind, r["seed"], r["rg"][:3]) for r in rs if r["rg"]]
    bad += ["S %s seed %d: конечных x %d ≠ |S| %d" % (kind, r["seed"], r["n_xfin"], r["n_S"]) for r in rs if r["n_xfin"] != r["n_S"] or r["n_S"] != N_S]
    return bad


def _mq(rs: list, k: str) -> float:
    return float(np.mean([r["q"][k] for r in rs]))


def _null(rs: list, res: dict) -> list:
    """A-B8 (первые 5) и A-B8w (все) для UE-x к RG^syn; справочно — UE-c, UE-k."""
    bad = _common(rs, "W0")
    nb = min(N_B8, len(rs))
    for k in ("x", "c", "k"):
        c = np.array([price(r["q"][k], r["q"]["RG"]) for r in rs])
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0, groups_over=int((g > B8_MAX).sum()), groups=len(g), per_seed=[round(float(v), 6) for v in c])
        res["null_" + k] = r
        print("%s W0 UE-%s: B8 (%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f; групп по %d с B8 > %.2f — %d из %d"
              % ("A-B8/A-B8w" if k == "x" else "справочно", k, nb, r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], nb, B8_MAX, r["groups_over"], r["groups"]))
        if k == "x":
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 UE-x: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w UE-x: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    return bad


def _ue(rs: list, res: dict) -> list:
    """A-NZ: доля UE-x (q̄_RG − q̄_x)/(q̄_RG − q̄_μ) ≥ 0,40 и q̄_x < q̄_RG; знаменатель — по сценарию; на конечном F после пересчёта DRe и RG по Y."""
    bad = _common(rs, "W-ue")
    q, qm = {k: _mq(rs, k) for k in ("RG", "x", "c", "k")}, float(np.mean([r["q_mu"] for r in rs]))
    sh = share(q["RG"], q["x"], qm)
    per = [(r["q"]["RG"] - r["q"]["x"]) / (q["RG"] - qm) for r in rs] if q["RG"] - qm > 0 else [float("nan")]
    res["ue"] = dict(share=sh, sd_share=float(np.std(per, ddof=1)) if len(per) > 1 else 0.0, q_RG=q["RG"], q_x=q["x"], q_mu=qm, share_c=share(q["RG"], q["c"], qm), share_k=share(q["RG"], q["k"], qm),
                     bs_mean=float(np.nanmean([r["bs_mean"] for r in rs])), beta_star=BETA_UE, mb_pos=float(np.nanmean([r["mb_pos"] for r in rs])), above=float(np.mean([r["above"] for r in rs])))
    print("A-NZ W-ue (%d реализ.): доля UE-x %.3f (≥ %.2f; sd %.3f); q̄_x %.6f < q̄_RG %.6f; q̄_μ %.6f; диагностика: доли UE-c %.3f, UE-k %.3f; β̂/s_T %.3f при β* %.2f; месяцев β̂ > 0 %.3f; выход выше max(W9, DRe) на %.3f строк S"
          % (len(rs), sh, NZ_MIN, res["ue"]["sd_share"], q["x"], q["RG"], qm, res["ue"]["share_c"], res["ue"]["share_k"], res["ue"]["bs_mean"], BETA_UE, res["ue"]["mb_pos"], res["ue"]["above"]))
    if np.isnan(sh):
        return bad + ["A-NZ: доступного эффекта нет (q̄_RG − q̄_μ = %.3e ≤ 0)" % (q["RG"] - qm)]
    return bad + ([] if sh >= NZ_MIN and q["x"] < q["RG"] else ["A-NZ UE-x: доля %.3f < %.2f или q̄_x ≥ q̄_RG" % (sh, NZ_MIN)])


def _rev(rs: list, res: dict) -> list:
    bad, q = _common(rs, "W-rev"), {k: _mq(rs, k) for k in ("RG", "x")}
    res["rev"] = dict(price_x=price(q["x"], q["RG"]), mb_zero=1.0 - float(np.nanmean([r["mb_pos"] for r in rs])))
    print("диагностика W-rev: цена UE-x к RG %.3f %%; доля месяцев β̂ = 0 %.3f" % (res["rev"]["price_x"], res["rev"]["mb_zero"]))
    return bad


def _c(rs: list, res: dict) -> list:
    bad, q, qm = _common(rs, "W-c"), {k: _mq(rs, k) for k in ("RG", "x", "c", "k")}, float(np.mean([r["q_mu"] for r in rs]))
    res["c"] = {"share_" + k: share(q["RG"], q[k], qm) for k in ("x", "c", "k")}
    print("диагностика W-c: доли к оракулу RG·e^{%.2f}: UE-x %.3f, UE-c %.3f, UE-k %.3f" % (C_C, res["c"]["share_x"], res["c"]["share_c"], res["c"]["share_k"]))
    return bad


def _w0w(rs: list, res: dict) -> list:
    bad = ["A-F w0w seed %d: F не конечен или ≤ 0" % r["seed"] for r in rs if not r["fin"]]
    res["w0w"] = dict(price_x=price(_mq(rs, "x"), _mq(rs, "W9")), price_RG=price(_mq(rs, "RG"), _mq(rs, "W9")))
    print("диагностика W0w: цена UE-x к W9 %.3f %%, RG^syn к W9 %.3f %%" % (res["w0w"]["price_x"], res["w0w"]["price_RG"]))
    return bad


def syn(D: dict, cfg: dict, admit: bool = False) -> tuple:
    """Все миры cfg (ключи null, ue, rev, c, w0w — кортежи seeds) → (список провалов, результат). Печатает условия и диагностику."""
    res, bad = {}, []
    for kind, f in (("null", _null), ("ue", _ue), ("rev", _rev), ("c", _c), ("w0w", _w0w)):
        if cfg.get(kind):
            bad += f([evaluate(D, kind, s, admit) for s in cfg[kind]], res)
    return bad, res
