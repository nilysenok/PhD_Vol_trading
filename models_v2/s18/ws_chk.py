"""W8-S, проверки до расчёта и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W8/S/CARD.md`, разд. 7–8; гейты `W8/S/GATES.md`; seeds — `W8/S/SEEDS.md`).
Только синтетика: реальные календарь, F⁰ = S-RCK, состояние склада K; RV_syn = F⁰·exp(ε) (`wk_syn`, `ws_syn`). Реальная RV t⁺ сразу заменяется NaN (`_D`): ни подгонки, ни потерь на ней.
- `--pre` (seeds разработки 61700…61703): входы и 75 активных месяцев; вложения (пустой пул → S-RCK побитно; θ̂ = W6-Q1/Q2/Q1e побитно, ln A отличается от W6 только постоянной месяца);
  свойство уровня на каждом активном месяце; тождество «переобучение Q2 = нормировка»; S1c — градиент, гессиан, KKT, не хуже точки S1n; PIT; сдвиг 252; скан изоляции.
- `--smoke` — тот же код условий допуска на seeds разработки (61710…61759, 61800…61819, 61850…61859); проверка исполнимости, **не допуск**, ничего не пишет.
- `--admit` — **один запуск после «зафиксировано»**: при наличии `W8/S/ADMIT.lock` или `ADMIT.json` — отказ до расчёта; иначе замок `ADMIT.lock` (время, seeds, sha замыкания)
  пишется до первого расчёта и не снимается; затем всё из `--pre` + условия допуска на seeds 53000…53999 (разд. 8 карточки); результат — `ADMIT.json`.
Условия допуска (все обязательны, для каждой процедуры W8-S1n, W8-S1c, W8-S2n отдельно):
  A-B8: средняя цена к F⁰ на активных датах вне маски по 5 реализациям нуля (53000…53004) ≤ 0,50 %; A-B8w: то же по 50 (53000…53049) ≤ 0,50 %, разброс — печать и файл;
  A-NZ: мир перераспределения (`ws_syn.redist`, 53100…53119): доля выигрыша оракула по средним QLIKE ≥ 0,40 и лучше F⁰;
  A-SH: там же сохранение формы — средняя по реализациям доля дисперсии ln A* оракула, воспроизведённая ln A (R²_shape = 1 − Var(ln A − ln A*)/Var(ln A*)) ≥ 0,50
        и min по реализациям sd(ln A)/sd(ln A*) ≥ 0,25 (обнуление поправки — провал);
  A-F: F > 0 и конечен во всех прогонах; плюс всё из `--pre`.
  Справочно (не условие): мир постоянного смещения базы δ = −0,05 (53200…53209) — ошибка уровня mean(ln A − ln A*) у S и у W6-Q1 (раскрытие: закреплённый уровень смещение не исправляет);
  W6-Q1, W6-Q2 на тех же реализациях нуля и перераспределения — сравнение.
Запуск: python3 -W ignore -m models_v2.s18.ws_chk --pre | --smoke | --admit"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_chk as PC  # noqa: E402
from models_v2.s18 import wp_walk as W  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import wq_walk as Q  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_syn as SS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402

OUTD = WKD.ROOT / "docs/otchety/harj_struct/W8/S"
ADMIT, LOCK = OUTD / "ADMIT.json", OUTD / "ADMIT.lock"
B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.25
TOL_SAME, TOL_PROP, TOL_DIFF, TOL_FD = 1e-12, 1e-12, 1e-8, 1e-5
CFG = {
    "admit": dict(null=tuple(range(53000, 53050)), red=tuple(range(53100, 53120)), bias=tuple(range(53200, 53210))),
    "smoke": dict(null=tuple(range(61710, 61760)), red=tuple(range(61800, 61820)), bias=tuple(range(61850, 61860))),
}
N_B8 = 5
PROC = ("ws1n", "ws1c", "ws2n")
REF = {"ws1n": "wq1", "ws2n": "wq2", "ws1ne": "wq1e"}       # ряд W6 с тем же θ̂ (S1c — переобучение, своей пары нет)
FILES_FIX = ["models_v2/s18/ws_model.py", "models_v2/s18/ws_walk.py", "models_v2/s18/ws_syn.py", "models_v2/s18/ws_chk.py"] + \
            ["docs/otchety/harj_struct/W8/S/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "GATES.md", "SEEDS.md", "RISKS.md")]
_C = {}


def _D() -> dict:
    """Реальные календарь, F⁰ и состояние; поле rv — NaN (реальная RV t⁺ не участвует ни в одном расчёте)."""
    if "D" not in _C:
        D = WK.load(st=WKD.load(WKD.OUT))
        _C["D"] = KS.with_rv(D, np.full(len(D["F0"]), np.nan))
    return _C["D"]


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot() -> dict:
    ds = [WK.OUT, W.OUT, Q.OUT, SW.OUT, WKD.ROOT / "data/regen/harj_struct/W7/R", WKD.ROOT / "docs/otchety/harj_struct/W6/Q", WKD.ROOT / "docs/otchety/harj_struct/W7/R"]
    fs = [REG.CKPT, REG.TRIALS] + [p for d in ds if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(OUTD.glob("*")) if p.is_file() and p.name not in (ADMIT.name, LOCK.name)]
    s = {str(p): _sha(p) for p in fs}
    s["W8/S данные существуют"] = str(SW.OUT.exists())
    return s


def closure() -> dict:
    """sha256 всего замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + склад K + rck."""
    base = WKD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WKD.ROOT): _sha(WKD.ROOT / os.path.relpath(f, WKD.ROOT)) for f in fs}
    out.update({os.path.relpath(p, WKD.ROOT): _sha(p) for p in (WKD.OUT, WFD.RCK)})
    return out


def _run(D: dict, var: str, pool=None) -> pd.DataFrame:
    mod = SW if var in SW.VARS else Q
    return mod.assemble(D, var, mod.walk(D, var, pool))


def _act(df: pd.DataFrame) -> np.ndarray:
    return (df["active"] & ~df["masked"]).to_numpy()


def _pre_worlds(D: dict) -> tuple:
    return (("нуль %d" % SS.PRE_NULL, KS.with_rv(D, KS.null(D, SS.PRE_NULL))), ("перераспределение %d" % SS.PRE_RED, KS.with_rv(D, SS.redist(D, SS.PRE_RED))),
            ("смещение %d" % SS.PRE_BIAS, KS.with_rv(D, SS.bias(D, SS.PRE_BIAS))))


def k_nest() -> list:
    D, bad = _D(), []
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "F"])
    for v in SW.VARS:
        df = _run(D, v, pool=lambda a: np.array([], int))
        same = all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus")) and df["F"].to_numpy().tobytes() == ref["F"].to_numpy().tobytes()
        bad += [] if same else ["%s: пустой пул — F ≠ S-RCK побитно" % v]
    print("nest: пустой пул (без подгонки; rv = NaN) → F = S-RCK побитно у %d рядов: %s" % (len(SW.VARS), not bad))
    for name, Ds in _pre_worlds(D)[:2]:
        rows = []
        for v, q in REF.items():
            ps, pq = SW.walk(Ds, v), Q.walk(Ds, q)
            th = all(rs["p"].tobytes() == rq["p"].tobytes() and rs["sha"] == rq["sha"] for (_, _, rs), (_, _, rq) in zip(ps, pq))
            dev = max((float(np.ptp(rs["lnA"][rs["lnA"] != 0] - rq["lnA"][rs["lnA"] != 0])) for (_, _, rs), (_, _, rq) in zip(ps, pq) if rs["lnA"] is not None and (rs["lnA"] != 0).any()), default=0.0)
            rows.append("%s: θ̂, T, XT, XR = %s побитно %s; разброс (ln A_S − ln A_W6) внутри месяца %.1e" % (SW.VARS[v]["id"], Q.VARS[q]["id"], th, dev))
            bad += [] if th and dev <= TOL_SAME else ["[%s] %s ≠ %s кроме постоянной месяца (θ %s, разброс %.1e)" % (name, v, q, th, dev)]
        print("nest [%s]: %s" % (name, "; ".join(rows)))
    _, Db = _pre_worlds(D)[2]
    d1 = float(np.max(np.abs(_run(Db, "ws1n")["lnA"].to_numpy() - _run(Db, "wq1")["lnA"].to_numpy())))
    _, Dr = _pre_worlds(D)[1]
    d2 = float(np.max(np.abs(_run(Dr, "ws1c")["lnA"].to_numpy() - _run(Dr, "ws1n")["lnA"].to_numpy())))
    print("nest: нетавтологичность — мир смещения: max |ln A(S1n) − ln A(W6-Q1)| = %.4f (> %.0e); перераспределение: max |ln A(S1c) − ln A(S1n)| = %.2e (> %.0e)" % (d1, TOL_DIFF, d2, TOL_DIFF))
    return bad + ([] if d1 > TOL_DIFF else ["S1n ≈ W6-Q1 на мире смещения — нормировка слепа"]) + ([] if d2 > TOL_DIFF else ["S1c ≈ S1n — переобучение не меняет форму (проверить)"])


def k_level() -> list:
    """Свойство mean_T A = 1 на конечной функции после обрезки — каждый активный месяц, все ряды, три мира; мутант «ограничение (а): clip(h − mean_T h)» обязан его нарушать."""
    D, bad = _D(), []
    for name, Ds in _pre_worlds(D):
        for v in SW.VARS:
            parts = SW.walk(Ds, v)
            bad += ["[%s] %s %s" % (name, v, b) for b in SW._prop_bad(Ds, parts)]
            print("level [%s] %s" % (name, SW._summary(SW.VARS[v]["id"], SW.levels(Ds, parts))))
    _, Dr = _pre_worlds(D)[1]
    worst, mut = 0.0, []
    for a, _, r in SW.walk(Dr, "ws1n"):
        if not r["active"]:
            continue
        T = np.asarray(RL.pool_of("CK", None, Dr["x"], a), int)
        T = T[~Dr["masks"]["main"][T]]
        XT, _ = M.std(Dr["Z"]["main"][T], Dr["Z"]["main"][T[:1]])
        QT, _ = W.design(XT, XT[:1], "scale")
        hT = QT @ r["p"][:7]
        lt = np.clip(hT - hT.mean(), (hT - hT.mean()).min(), (hT - hT.mean()).max())
        mut.append(abs(float(np.mean(np.exp(lt))) - 1.0))
        worst = max(worst, abs(float(np.mean(np.exp(SM.final(hT, hT)[0]))) - 1.0))
    print("level: мутант (а) clip(h − mean_T h) — max |mean_T A − 1| = %.2e (обязан > %.0e: проверка не слепа); конечная функция S на том же T — %.1e" % (max(mut), TOL_PROP, worst))
    return bad + ([] if max(mut) > 1e-6 else ["проверка свойства слепа к мутанту (а)"])


def k_q2dup() -> list:
    """Q2: наклоны гребня со свободным незаштрафованным членом не зависят от уровня цели; нормировка S сокращает свободный член → «переобучение Q2 под ограничением» = нормировка."""
    D, bad = _D(), []
    _, Dr = _pre_worlds(D)[1]
    lam, e = QM.lam_vec(QM.LAM_L, QM.LAM_Q, 7), np.log(Dr["rv"] / Dr["F0"])
    ds, dl, nm, skip = 0.0, 0.0, 0, []
    for a, b, r in SW.walk(Dr, "ws2n"):
        if not r["active"]:
            continue
        T = np.asarray(RL.pool_of("CK", None, Dr["x"], a), int)
        T = T[~Dr["masks"]["main"][T]]
        R = np.arange(a, b)
        R = R[~Dr["masks"]["main"][R]]
        if not len(R):      # месяц прогноза целиком в маске — прогноз F⁰ копией, сверять нечего
            skip.append(str(pd.Timestamp(Dr["d"][a]).date()))
            continue
        nm += 1
        XT, XR = M.std(Dr["Z"]["main"][T], Dr["Z"]["main"][R])
        QT, QR = W.design(XT, XR, "scale")
        b0 = QM.fit_ln(QT, e[T], lam)
        for c in (-0.3, 0.7):
            bc = QM.fit_ln(QT, e[T] + c, lam)
            ds = max(ds, float(np.max(np.abs(bc[1:] - b0[1:]))))
            dl = max(dl, float(np.max(np.abs(SM.final(QT @ bc, QR @ bc)[0] - SM.final(QT @ b0, QR @ b0)[0]))))
    print("q2dup: месяцев %d (целиком в маске, пропущены: %s); сдвиг цели ε → ε + c (c = −0,3; 0,7): max |Δ наклонов| = %.1e, max |Δ ln A после нормировки| = %.1e (допуск %.0e) — "
          "задача оценки Q2 уровня не содержит" % (nm, skip or "нет", ds, dl, 1e-10))
    return [] if ds <= 1e-10 and dl <= 1e-10 else ["Q2: наклоны или ln A зависят от уровня цели (%.1e, %.1e)" % (ds, dl)]


def k_fitc() -> list:
    """S1c: аналитический градиент и гессиан = конечные разности; KKT; цель S1c ≤ цели в точке наклонов W6-Q1 (допустимая точка); разброс стартов."""
    D, bad = _D(), []
    _, Dr = _pre_worlds(D)[1]
    lam = QM.lam_vec(QM.LAM_L, QM.LAM_Q, 7)[1:]
    U = Dr["rv"] / Dr["F0"]
    eg, eh, worse, spread, starts, gmax = 0.0, 0.0, -np.inf, 0.0, [0, 0], 0.0
    for (a, b, rc), (_, _, rn) in zip(SW.walk(Dr, "ws1c"), SW.walk(Dr, "ws1n")):
        if not rc["active"]:
            continue
        T = np.asarray(RL.pool_of("CK", None, Dr["x"], a), int)
        T = T[~Dr["masks"]["main"][T]]
        XT, _ = M.std(Dr["Z"]["main"][T], Dr["Z"]["main"][T[:1]])
        X1 = W.design(XT, XT[:1], "scale")[0][:, 1:]
        bc, bn = rc["p"][1:7], rn["p"][1:7]
        worse = max(worse, SM.obj_c(bc, X1, U[T], lam)[0] - SM.obj_c(bn, X1, U[T], lam)[0])
        spread, gmax = max(spread, rc["fit"]["spread"]), max(gmax, rc["fit"]["grad"])
        starts[rc["fit"]["start"]] += 1
        for x0 in (bc, bn):
            f, g, H = SM.obj_c(x0, X1, U[T], lam)
            I = np.eye(6) * TOL_FD
            gn = np.array([(SM.obj_c(x0 + I[j], X1, U[T], lam)[0] - SM.obj_c(x0 - I[j], X1, U[T], lam)[0]) / (2 * TOL_FD) for j in range(6)])
            Hn = np.array([(SM.obj_c(x0 + I[j], X1, U[T], lam)[1] - SM.obj_c(x0 - I[j], X1, U[T], lam)[1]) / (2 * TOL_FD) for j in range(6)])
            eg, eh = max(eg, float(np.max(np.abs(gn - g)))), max(eh, float(np.max(np.abs(Hn - H))))
    print("fitc: |∇ аналит − числ| max %.1e, |H аналит − числ| max %.1e (допуск 1e-6); max |∇| в решении %.1e (≤ %.0e); цель S1c − цель в наклонах W6-Q1: max %.1e (≤ 1e-12); "
          "выбран старт W6-Q1 / 0: %d / %d; max |Δβ| между стартами %.1e" % (eg, eh, gmax, SM.TOL_G, worse, starts[0], starts[1], spread))
    return [] if eg <= 1e-6 and eh <= 1e-6 and gmax <= SM.TOL_G and worse <= 1e-12 else ["S1c: градиент/гессиан/KKT/оптимальность не выполнены"]


def k_pit() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, SS.redist(D, SS.PRE_PIT))
    base = {v: _run(Ds, v)["F"].to_numpy() for v in SW.VARS}
    rng = np.random.default_rng(SS.PRE_PIT)
    for i in PC._cuts(D):
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        fut_t, fut_d = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][fut_t] *= np.exp(rng.normal(0, 1.5, fut_t.sum()))
        C["F0"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        for z in C["Z"].values():
            z[fut_d] += rng.normal(0, 2.0, z[fut_d].shape)
        ok = all(_run(C, v)["F"].to_numpy()[: i + 1].tobytes() == base[v][: i + 1].tobytes() for v in SW.VARS)
        bad += [] if ok else ["порча после %s меняет прогноз ≤ d*" % pd.Timestamp(ds).date()]
        a = max(p for p in YA.month_starts(D["x"]["d"]) if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        C2 = dict(Ds, rv=Ds["rv"].copy())
        C2["rv"][j] *= 50.0
        seen = {v: _run(C2, v)["F"].to_numpy()[a: i + 1].tobytes() != base[v][a: i + 1].tobytes() for v in PROC}
        print("pit: d* = %s — все ряды ≤ d* побитно: %s; порча пары t⁺ = %s (в пуле месяца) меняет S1n / S1c / S2n: %s" % (pd.Timestamp(ds).date(), ok, pd.Timestamp(D["tp"][j]).date(), seen))
        bad += ["проверка PIT слепа (%s) при d* = %s" % (v, pd.Timestamp(ds).date()) for v, s in seen.items() if not s]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»
    for v in PROC:
        try:
            _run(Ds, v, pool=mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            print("pit: %s — мутант пула «закрыто + 1» отказан сторожем прохода: True" % v)
    return bad


def k_shift() -> list:
    D = _D()
    src, pos, sdt = D["src"], D["pos"], D["sdates"]
    exact = bool((src == pos - WK.SHIFT).all() and (src >= 0).all() and (src < pos).all())
    lag = np.searchsorted(sdt, D["d"]) - src
    df = _run(KS.with_rv(D, KS.null(D, SS.PRE_NULL)), "ws1ne")
    same_mask = bool((df["masked"].to_numpy() == D["masks"]["shift"]).all())
    v, n = SW.spec("ws1ne"), SW.spec("ws1n")
    rest = v["z"] == WK.VARS["wk1e"]["z"] and all(v[k] == n[k] for k in ("fit", "shape"))
    print("shift: источник W8-S1ne = позиция − 252 сессии склада, без переноса: %s; лаг min/max %d/%d; маска = K1e (%d строк): %s; подгонка и нормировка = W8-S1n, z = K1e: %s"
          % (exact, lag.min(), lag.max(), int(D["masks"]["shift"].sum()), same_mask, rest))
    return [] if exact and lag.min() == lag.max() == WK.SHIFT and same_mask and rest else ["сдвиг, маска или подгонка W8-S1ne ≠ K1e / W8-S1n"]


def k_scan() -> list:
    b = GU.team_scan("S")
    print("scan: w1_guard.team_scan(S): %s" % (b or "пусто"))
    return b


def _cost(Ds: dict, df: pd.DataFrame) -> tuple:
    a, F = _act(df), df["F"].to_numpy()
    fin = bool(np.isfinite(F).all() and (F > 0).all())
    return 100.0 * (KS.qlike(Ds["rv"][a], F[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0), fin, a


def _null(cfg: dict, res: dict) -> list:
    D, bad, cost = _D(), [], {v: [] for v in PROC + ("wq1", "wq2")}
    for sd in cfg["null"]:
        Ds = KS.with_rv(D, KS.null(D, sd))
        for v in cost:
            c, fin, _ = _cost(Ds, _run(Ds, v))
            cost[v].append(c)
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
    for v, c in cost.items():
        c = np.array(c)
        g = c.reshape(-1, N_B8).mean(1)
        r = dict(b8=float(c[:N_B8].mean()), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)), sd5=float(c.std(ddof=1) / np.sqrt(N_B8)),
                 groups_over=int((g > B8_MAX).sum()), groups=len(g), group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = r
        tag = "A-B8" if v in PROC else "справочно"
        print("%s %s: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f, sd среднего 5 %.3f; групп по 5 с B8 > %.2f: %d из %d [min %.3f; max %.3f]"
              % (tag, v, cfg["null"][0], cfg["null"][N_B8 - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], r["sd5"], B8_MAX, r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        if v in PROC:
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 %s: %.3f %% > %.2f %%" % (v, r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w %s: %.3f %% > %.2f %%" % (v, r["mean_all"], B8_MAX)]
    return bad


def _world(cfg: dict, wn: str, gen, delta: float, res: dict) -> list:
    D, bad = _D(), []
    lo = np.log(SS.oracle(D, delta) / D["F0"])
    vs = PROC + ("wq1", "wq2")
    q, sh, sdr, lev = ({v: [] for v in vs} for _ in range(4))
    q0, qo = [], []
    for sd in cfg[wn]:
        Ds = KS.with_rv(D, gen(D, sd))
        for v in vs:
            df = _run(Ds, v)
            _, fin, a = _cost(Ds, df)
            la, o = df["lnA"].to_numpy()[a], lo[a]
            q[v].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))
            sh[v].append(1.0 - float(np.var(la - o)) / float(np.var(o)))
            sdr[v].append(float(np.std(la)) / float(np.std(o)))
            lev[v].append(float(np.mean(la - o)))
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]
        q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
        qo.append(KS.qlike(Ds["rv"][a], SS.oracle(D, delta)[a]))
    m0, mo = float(np.mean(q0)), float(np.mean(qo))
    for v in vs:
        mv = float(np.mean(q[v]))
        r = dict(seeds=[cfg[wn][0], cfg[wn][-1]], q_F0=m0, q_orc=mo, q=mv, share_oracle=(m0 - mv) / (m0 - mo), r2_shape=float(np.mean(sh[v])), r2_shape_min=float(np.min(sh[v])),
                 sd_ratio_mean=float(np.mean(sdr[v])), sd_ratio_min=float(np.min(sdr[v])), level_err=float(np.mean(lev[v])), vs_F0_pct=100 * (mv / m0 - 1))
        res["%s_%s" % (wn, v)] = r
        cond = wn == "red" and v in PROC
        print("%s [%s] %s: доля оракула %.3f; R²_shape %.3f (min %.3f); sd(ln A)/sd(ln A*) %.3f (min %.3f); ошибка уровня mean(ln A − ln A*) %+.4f; к F⁰ %.2f %%"
              % ("A-NZ/A-SH" if cond else "справочно", wn, v, r["share_oracle"], r["r2_shape"], r["r2_shape_min"], r["sd_ratio_mean"], r["sd_ratio_min"], r["level_err"], r["vs_F0_pct"]))
        if cond:
            bad += [] if r["share_oracle"] >= NZ_MIN and mv < m0 else ["A-NZ %s: доля %.3f < %.2f или не лучше F⁰" % (v, r["share_oracle"], NZ_MIN)]
            bad += [] if r["r2_shape"] >= SH_MIN and r["sd_ratio_min"] >= SD_MIN else ["A-SH %s: R²_shape %.3f < %.2f или min sd-доля %.3f < %.2f" % (v, r["r2_shape"], SH_MIN, r["sd_ratio_min"], SD_MIN)]
    return bad


def syn(cfg: dict) -> tuple:
    """-> (bad, res): условия A-B8, A-B8w, A-NZ, A-SH, A-F и справочный мир смещения."""
    res = {}
    bad = _null(cfg, res) + _world(cfg, "red", SS.redist, 0.0, res) + _world(cfg, "bias", SS.bias, SS.DELTA, res)
    return bad, res


CHECKS = dict(inputs=PC.k_inputs, act=PC.k_act, nest=k_nest, level=k_level, q2dup=k_q2dup, fitc=k_fitc, pit=k_pit, shift=k_shift, scan=k_scan)


def _pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        b = f()
        out[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)))
    return out


def _shas() -> dict:
    return {"files": {f: _sha(WKD.ROOT / f) for f in FILES_FIX}, "closure": closure()}


def admit(cfg: dict, out, lock) -> int:
    """Единственный допуск: отказ до расчёта при замке или результате; замок — до первого расчёта, не снимается; результат — `out`."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    lock.write_text(json.dumps({"v": "ws-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot()
    bad = _pre()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg)
    bad["syn"] = b
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра, рядов K, P, Q, R, выходов W8/S, документов W6/Q, W7/R, W8/S кроме ADMIT.json и ADMIT.lock до и после равны): %s" % ro)
    rec = {"v": "ws-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
           "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s" % out.name)
    print("admit: %s" % ("ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def main(argv) -> int:
    mode = next((m for m in ("pre", "smoke", "admit") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    if mode == "admit":
        return admit(CFG["admit"], ADMIT, LOCK)
    before = snapshot()
    bad = _pre() if mode == "pre" else {}
    if mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds разработки, не допуск): seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in CFG[mode].items()})
        bad["syn"] = syn(CFG[mode])[0]
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра, рядов K, P, Q, R, выходов W8/S, документов W6/Q, W7/R, W8/S кроме ADMIT.json и ADMIT.lock до и после равны): %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
