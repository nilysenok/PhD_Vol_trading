"""RG, миры синтетического допуска и путь выпуска на синтетическом Y (карточка `docs/otchety/harj_struct/DRE/RG/CARD.md` разд. 5–6, 9; лист K2; гейты `RG/GATES_SYN.md`).
Статус: DEVELOPMENT. Реальная RV t⁺ не читается: кадр — `wdr_walk.syn_frame()` (реальные календарь, W9-U1n = F⁰, S-RCK, признаки склада wdr-1; поле rv = NaN).
Обращений к `D["x"]["rv"]` (там реальная RV кадра) и к значениям архивных рядов DRe / DRr семейства W15 нет (проверяет `drg_syn_chk --pre scan`, класс № 198).
Синтетический Y_i = W9_i·exp(g_i − σ₀²/2 + σ₀ξ_i), σ₀ = 0,5, ξ = `default_rng(seed).standard_normal(2198)` (поток `wk_syn.null`). Путь выпуска тот же, что на реальных данных (№ 182 в):
DRe^syn, DRr^syn — `wdr_walk.walk/assemble` на Y (поправка пересчитывается помесячно), метки и ряды RG — `drg_rule.build` на Y; показатели берутся из массивов F, которые вернул `build` (№ 205).
Миры (seed → мир): `world_null` — Y (g ≡ 0); `world_hi` — (Y, ℓ*, μ): g_i = 1[ℓ*_i]·(β x̃_i − c), ℓ*_i — метка по Y_j с t⁺_j ≤ d_i, треугольная система в один проход, метки — собственная реализация
`gen_labels` (не `drg_rule.labels`, № 196); `world_all` — Y (g = `wdr_walk.g_eff(D, "er")`, диагностика); `world_lat` — (Y, h*, μ): режим по скрытому μ (без шума), правило видит зашумлённый Y.
Сторож seeds: миры отказывают для 42400…42499 без `admit=True` (ставит только `drg_syn_chk.admit` после замка).
API: `guard`, `frame`, `xgen`, `c_hi`, `g_hi`, `gen_labels`, `gen_hi`, `gen_lat`, `world_*`, `path`, `gate`, `cost`, `price`, `share`, `evaluate`."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import dre_dx_feat as FEAT  # noqa: E402
from models_v2.s18 import drg_rule as RULE  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import wdr_walk as DW  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402

S0, BETA, MIN_H, QP = KS.S0, DW.BETA, 60, 2.0 / 3.0
SEEDS_ADMIT = (42400, 42499)
N_D, N_S, N_ACT = 2198, 1549, 75


def guard(seed: int, admit: bool = False) -> None:
    """Сторож seeds допуска: 42400…42499 без флага `admit=True` — отказ."""
    if SEEDS_ADMIT[0] <= int(seed) <= SEEDS_ADMIT[1] and not admit:
        raise SystemExit("seed %d из диапазона допуска 42400…42499 без admit=True — отказ" % seed)


def frame() -> dict:
    """Кадр синтетики + множество оценки S (активные даты процедуры DRe вне маски, 1549) и сведения для проверок. Реальная RV не читается (rv кадра = NaN)."""
    D = DW.syn_frame()
    n, d, tp = len(D["F0"]), D["d"], D["tp"]
    pos = YA.month_starts(D["x"]["d"])
    S, act = np.zeros(n, bool), []
    for a, b in zip(pos, pos[1:] + [n]):
        if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL:
            S[a:b] = True
            act.append(a)
    S &= ~D["mask"]
    npair = np.array([int((tp == d[i]).sum()) for i in range(n)])
    return dict(D, S=S, n_act=len(act), first_act=d[act[0]] if act else None, nopair=np.flatnonzero(npair == 0), multipair=int((npair > 1).sum()),
                tp_incr=bool((np.diff(tp) > np.timedelta64(0)).all()))


def xgen(D: dict) -> np.ndarray:
    """x̃ генератора: стандартизация E_перест[D]/RV (вход DRe) по строкам вне маски (ddof 1), обрезка ±4, в маске 0 (как `wdr_walk.g_eff`)."""
    z, ok = D["Z"]["er"][:, 0], ~D["mask"]
    return np.where(ok, np.clip((np.nan_to_num(z) - z[ok].mean()) / z[ok].std(ddof=1), -4.0, 4.0), 0.0)


def c_hi(D: dict, beta: float = BETA) -> float:
    """c = ln mean_{вне маски} e^{β x̃} — константа до генерации, от меток и реализации не зависит."""
    g = beta * xgen(D)[~D["mask"]]
    m = float(g.max())
    return m + float(np.log(np.mean(np.exp(g - m))))


def g_hi(D: dict) -> np.ndarray:
    """β x̃ − c на строках вне маски (применяется только там, где метка «верх»)."""
    return np.where(~D["mask"], BETA * xgen(D) - c_hi(D), 0.0)


def _lab_i(d, tp, v, i: int) -> bool:
    """Метка строки i своей реализацией (булевы маски, не searchsorted): RV_d = v пары с t⁺ = d_i (единственной), история = v пар с t⁺ < d_i (≥ 60), «верх» ⇔ RV_d > np.quantile(hist, 2/3) строго.
    Нет пары / мало истории / нет конечного RV_d → False. NaN в истории — отказ (в треугольной системе это значило бы чтение ещё не порождённого)."""
    cur, hist = v[tp == d[i]], v[tp < d[i]]
    if len(cur) > 1:
        raise SystemExit("несколько пар с t⁺ = d (строка %d) — отказ" % i)
    if len(cur) == 0 or len(hist) < MIN_H or not np.isfinite(cur[0]):
        return False
    if not np.isfinite(hist).all():
        raise SystemExit("в истории метки строки %d есть непорождённое или нечисловое значение — отказ" % i)
    return bool(cur[0] > np.quantile(hist, QP))


def gen_labels(d, tp, v) -> np.ndarray:
    """Метки генератора на массиве v (RV или μ) — для сверки с `drg_rule.labels` (неподвижная точка A-FP)."""
    d, tp, v = np.asarray(d), np.asarray(tp), np.asarray(v, float)
    return np.array([_lab_i(d, tp, v, i) for i in range(len(d))], bool)


def _tri(D: dict, xi: np.ndarray, src: str) -> tuple:
    """Один проход по датам: метка строки i по v[:i] (src «Y» — по зашумлённому Y, «mu» — по скрытому μ), затем μ_i = W9·e^{g}, Y_i = W9·exp(g − σ₀²/2 + σ₀ξ_i)."""
    n, w9, base = len(xi), D["F0"], g_hi(D)
    Y, mu, lab = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
    v = Y if src == "Y" else mu
    for i in range(n):
        lab[i] = _lab_i(D["d"], D["tp"], v, i)
        g = base[i] if lab[i] else 0.0
        mu[i] = w9[i] * np.exp(g)
        Y[i] = w9[i] * np.exp(g - 0.5 * S0 ** 2 + S0 * xi[i])
    return Y, lab, mu


def xi_of(seed: int, n: int = N_D) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n)


def gen_hi(D: dict, xi: np.ndarray) -> tuple:
    return _tri(D, xi, "Y")


def gen_lat(D: dict, xi: np.ndarray) -> tuple:
    return _tri(D, xi, "mu")


def world_null(D: dict, seed: int, admit: bool = False) -> np.ndarray:
    guard(seed, admit)
    return KS.null(D, seed)


def world_all(D: dict, seed: int, admit: bool = False) -> np.ndarray:
    guard(seed, admit)
    return DW.eff(D, seed, "er")


def world_hi(D: dict, seed: int, admit: bool = False) -> tuple:
    guard(seed, admit)
    return gen_hi(D, xi_of(seed, len(D["F0"])))


def world_lat(D: dict, seed: int, admit: bool = False) -> tuple:
    guard(seed, admit)
    return gen_lat(D, xi_of(seed, len(D["F0"])))


def path(D: dict, Y: np.ndarray) -> dict:
    """Путь выпуска на синтетическом Y: DRe^syn, DRr^syn пересчитываются проходом `wdr_walk` (мир D_s = `with_rv(D, Y)`); метки и ряды — `drg_rule.build` на Y."""
    Ds = KS.with_rv(D, Y)
    pe, pr = DW.walk(Ds, "wdre"), DW.walk(Ds, "wdrr")
    de, dr = DW.assemble(Ds, "wdre", pe), DW.assemble(Ds, "wdrr", pr)
    R = RULE.build(Ds["d"], Ds["tp"], np.asarray(Y, float), Ds["F0"], de["F"].to_numpy(), dr["F"].to_numpy())
    return dict(Ds=Ds, DRe=de, DRr=dr, parts_e=pe, parts_r=pr, RG=R)


def gate(mu, F_on, F_off) -> np.ndarray:
    """Оракул переключателя: F_on, если ожидаемая QLIKE при истинном среднем μ (μ/F + ln F) строго меньше, чем у F_off; иначе F_off (ничья → F_off). Y и ξ не видит."""
    mu, a, b = (np.asarray(x, float) for x in (mu, F_on, F_off))
    return np.where(mu / a + np.log(a) < mu / b + np.log(b), a, b)


def cost(Y, F, S) -> float:
    """Средняя QLIKE на множестве оценки S (Q_S)."""
    S = np.asarray(S, bool)
    return KS.qlike(np.asarray(Y, float)[S], np.asarray(F, float)[S])


def price(q: float, q_base: float) -> float:
    """Цена, % к базе: 100·(q/q_base − 1) (как `wdr_chk._cost`)."""
    return 100.0 * (q / q_base - 1.0)


def share(q_base: float, q_x: float, q_orc: float) -> float:
    """Доля доступного эффекта (q̄_base − q̄_x)/(q̄_base − q̄_orc). Знаменатель ≤ 0 (переключать нечего) — NaN, не деление: вызывающий фиксирует провал с причиной «доступного эффекта нет»."""
    den = q_base - q_orc
    return float("nan") if not den > 0 else (q_base - q_x) / den


def world(D: dict, kind: str, seed: int, admit: bool = False) -> tuple:
    """(Y, ℓ или None, μ) мира kind ∈ null | hi | all | lat; μ — истинное среднее (null: W9; all: W9·e^{g})."""
    if kind == "null":
        return world_null(D, seed, admit), None, D["F0"].copy()
    if kind == "all":
        return world_all(D, seed, admit), None, DW.oracle(D, "er")
    if kind in ("hi", "lat"):
        return (world_hi if kind == "hi" else world_lat)(D, seed, admit)
    raise SystemExit("мир %r ∉ null, hi, all, lat" % kind)


def feat_top(D: dict, Y: np.ndarray) -> np.ndarray:
    """Метка f «RV_d верх» признаков Ж-304 (`dre_dx_feat.features`) на тех же массивах (только сверка, путь выпуска её не импортирует)."""
    A = dict(d=D["d"], tp=D["tp"], rv=Y, F0=D["F0"], Fe=D["F0"], Fr=D["F0"], x=D["Z"]["er"][:, 0])
    return np.asarray(FEAT.features(A)["lab"]["f"] == FEAT.LABELS["f"][2], bool)


def evaluate(D: dict, kind: str, seed: int, admit: bool = False, keep: dict | None = None) -> dict:
    """Одна реализация: мир → путь выпуска → показатели из массивов F, которые вернул `build`; неподвижная точка меток; свойство уровня. `keep` (проверки) получает Y, lab, mu, P."""
    Y, lab, mu = world(D, kind, seed, admit)
    P = path(D, Y)
    if keep is not None:
        keep.update(Y=Y, lab=lab, mu=mu, P=P)
    R, S, d, tp = P["RG"], D["S"], D["d"], D["tp"]
    F = {"W9": D["F0"], "DRe": P["DRe"]["F"].to_numpy(), "DRr": P["DRr"]["F"].to_numpy(),
         "RGe": R["RG-e"]["F"].to_numpy(), "RGr": R["RG-r"]["F"].to_numpy(), "RGs": R["RG-s"]["F"].to_numpy()}
    top = np.asarray(RULE.labels(d, tp, Y)["top"], bool)
    gen = gen_labels(d, tp, Y)
    rec = dict(seed=seed, kind=kind, q={k: cost(Y, f, S) for k, f in F.items()}, q_mu=cost(Y, mu, S), top_share=float(top[S].mean()),
               fin=bool(all(np.isfinite(f).all() and (f > 0).all() for f in F.values())),
               fp_gen=bool(np.array_equal(top, gen)), fp_feat=bool(np.array_equal(top, feat_top(D, Y))),
               fp_star=None if kind != "hi" else bool(np.array_equal(gen, lab)),
               fp_build=bool(np.array_equal(top, R["RG-e"]["label"].to_numpy() == "верх")),
               lat_match=None if kind != "lat" else float(np.mean(top[S] == lab[S])),
               prop=["DRe " + b for b in SW._prop_bad(P["Ds"], P["parts_e"])] + ["DRr " + b for b in SW._prop_bad(P["Ds"], P["parts_r"])])
    if kind == "hi":
        rec["q_G"], rec["q_GR"] = cost(Y, gate(mu, F["DRe"], F["W9"]), S), cost(Y, gate(mu, F["DRr"], F["W9"]), S)
    return rec


B8_MAX, NZ_MIN, N_B8 = 0.50, 0.40, 5      # пороги допуска (CARD разд. 6), объявлены до счёта


def _common(rs: list, kind: str) -> list:
    """A-F (F > 0 и конечен), A-FP (метка правила = генератор = dre_dx_feat = `build` = ℓ*), свойство уровня — по каждой реализации."""
    bad = ["A-F %s seed %d: F не конечен или ≤ 0" % (kind, r["seed"]) for r in rs if not r["fin"]]
    bad += ["A-FP %s seed %d: метка правила ≠ генератору / dre_dx_feat / build / ℓ*" % (kind, r["seed"]) for r in rs if not (r["fp_gen"] and r["fp_feat"] and r["fp_build"] and r["fp_star"] in (None, True))]
    return bad + ["уровень %s seed %d: %s" % (kind, r["seed"], x) for r in rs for x in r["prop"][:2]]


def _mq(rs: list, k: str) -> float:
    return float(np.mean([r["q"][k] for r in rs]))


def _null(rs: list, res: dict) -> list:
    """A-B8 (первые 5) и A-B8w (все) для RG-e; справочно — DRe, DRr, RG-r, RG-s и цена RG-e к DRe."""
    bad, pr = _common(rs, "W0"), {k: np.array([price(r["q"][k], r["q"]["W9"]) for r in rs]) for k in ("RGe", "DRe", "DRr", "RGr", "RGs")}
    nb = min(N_B8, len(rs))
    for k, c in pr.items():
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0, groups_over=int((g > B8_MAX).sum()), groups=len(g), per_seed=[round(float(x), 6) for x in c])
        res["null_" + k] = r
        print("%s W0 %s: B8 (%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f; групп по %d с B8 > %.2f — %d из %d"
              % ("A-B8/A-B8w" if k == "RGe" else "справочно", k, nb, r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], nb, B8_MAX, r["groups_over"], r["groups"]))
        if k == "RGe":
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 RG-e: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w RG-e: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    res["null_RGe_vs_DRe_pct"] = price(_mq(rs, "RGe"), _mq(rs, "DRe"))
    print("справочно W0: цена RG-e к DRe %.3f %% (по q̄)" % res["null_RGe_vs_DRe_pct"])
    return bad


def _true(rs: list, res: dict, nm: str) -> None:
    q9, qm = _mq(rs, "W9"), float(np.mean([r["q_mu"] for r in rs]))
    res[nm + "_share_true"] = {k: share(q9, _mq(rs, k), qm) for k in ("DRe", "RGe", "RGr", "RGs")}
    print("диагностика %s: доли к оракулу истины W9·e^{g}: %s" % (nm, {k: round(v, 3) for k, v in res[nm + "_share_true"].items()}))


def _hi(rs: list, res: dict) -> list:
    """A-NZ: доля (q̄_DRe − q̄_RGe)/(q̄_DRe − q̄_G*) ≥ 0,40 и q̄_RGe < q̄_DRe; знаменатель — по сценарию (среднее по реализациям), на конечном F после пересчёта DRe по Y и после переключателя."""
    bad = _common(rs, "W-hi")
    q, qg, qgr = {k: _mq(rs, k) for k in ("DRe", "DRr", "RGe", "RGr", "RGs")}, float(np.mean([r["q_G"] for r in rs])), float(np.mean([r["q_GR"] for r in rs]))
    sh = share(q["DRe"], q["RGe"], qg)
    per = [(r["q"]["DRe"] - r["q"]["RGe"]) / (q["DRe"] - qg) for r in rs] if q["DRe"] - qg > 0 else [float("nan")]
    res["hi"] = dict(share=sh, sd_share=float(np.std(per, ddof=1)) if len(per) > 1 else 0.0, q_DRe=q["DRe"], q_RGe=q["RGe"], q_G=qg, top_share=float(np.mean([r["top_share"] for r in rs])),
                     share_RGs=share(q["DRe"], q["RGs"], qg), share_RGr=share(q["DRr"], q["RGr"], qgr))
    print("A-NZ W-hi (%d реализ.): доля RG-e %.3f (≥ %.2f; sd по реализациям %.3f); q̄_RGe %.6f < q̄_DRe %.6f; q̄_G* %.6f; «верх» на S %.3f; справочно: доля RG-s %.3f, RG-r (база DRr, оракул {W9, DRr}) %.3f"
          % (len(rs), sh, NZ_MIN, res["hi"]["sd_share"], q["RGe"], q["DRe"], qg, res["hi"]["top_share"], res["hi"]["share_RGs"], res["hi"]["share_RGr"]))
    _true(rs, res, "hi")
    if np.isnan(sh):
        return bad + ["A-NZ: доступного эффекта нет (q̄_DRe − q̄_G* = %.3e ≤ 0)" % (q["DRe"] - qg)]
    return bad + ([] if sh >= NZ_MIN and q["RGe"] < q["DRe"] else ["A-NZ RG-e: доля %.3f < %.2f или q̄_RGe ≥ q̄_DRe" % (sh, NZ_MIN)])


def _diag(rs: list, res: dict, kind: str) -> list:
    bad = _common(rs, "W-" + kind)
    _true(rs, res, kind)
    if kind == "all":
        res["all_RGe_vs_DRe_pct"] = price(_mq(rs, "RGe"), _mq(rs, "DRe"))
        print("диагностика W-all: Δ %% RG-e к DRe %.3f %% (цена переключения при мире «поправка везде»)" % res["all_RGe_vs_DRe_pct"])
    else:
        res["lat_match"] = float(np.mean([r["lat_match"] for r in rs]))
        print("диагностика W-lat: совпадение метки правила с h* на S %.3f" % res["lat_match"])
    return bad


def syn(D: dict, cfg: dict, admit: bool = False) -> tuple:
    """Все миры cfg (ключи null, hi, all, lat — кортежи seeds) → (список провалов, результат). Печатает условия и диагностику."""
    res, bad = {}, []
    for kind, f in (("null", lambda r: _null(r, res)), ("hi", lambda r: _hi(r, res)), ("all", lambda r: _diag(r, res, "all")), ("lat", lambda r: _diag(r, res, "lat"))):
        if cfg.get(kind):
            bad += f([evaluate(D, kind, s, admit) for s in cfg[kind]])
    return bad, res
