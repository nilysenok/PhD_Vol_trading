"""W8-T, проверки до расчёта и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W8/T/CARD.md`, разд. 7–8; гейты `W8/T/GATES.md`).
Только синтетика: реальные календарь, F⁰ = S-RCK, состояние склада K; RV_syn = F⁰·exp(ε) (`wk_syn`, `wp_syn`, `wt_syn`). На реальной RV t⁺ — только вложение без подгонки (пустой пул).
- `--pre` (seeds разработки 64900 нуль, 64901 ранг 1, 64902 PIT — объявлены в GATES.md разд. 0): входы и 75 активных месяцев (`wp_chk.k_inputs/k_act`); модель (совпадение с W6-Q2 на диагональном классе и при осевой v);
  вложения прохода; PIT; сдвиг 252; детерминизм; скан изоляции; только чтение.
- `--smoke` — тот же код условий допуска на seeds разработки (64700…64749, 64800…64819, 64850…64859, 64870…64879); проверка исполнимости, **не допуск**, ничего не пишет.
- `--admit` — **один запуск после «зафиксировано»**: при наличии `W8/T/ADMIT.lock` или `ADMIT.json` — отказ до расчёта; иначе **замок `ADMIT.lock` (время, seeds, sha замыкания) пишется до первого расчёта**
  и не снимается (исключение в середине оставляет замок); затем всё из `--pre` + условия допуска на seeds координатора 54000…54999 (разд. 8 карточки); результат — `ADMIT.json`.
  sha в замке и в `ADMIT.json` — файлы карточки и все модули `models_v2/**` в `sys.modules` после импорта + склад K + rck.
Условия допуска (все обязательны; кандидат — W8-T1):
  A-B8: средняя цена W8-T1 к F⁰ на активных датах вне маски по 5 реализациям нуля (54000…54004) ≤ 0,50 %;
  A-B8w: то же среднее по 50 реализациям (54000…54049) ≤ 0,50 %; разброс — sd, sd среднего 5, 10 групп по 5 (число > 0,50 %, min, max);
  A-NZ: мир ранга 1 (`wt_syn.r1w`, 54100…54119): доля разрыва «тот же путь без квадратов `q2l` → оракул», закрытая W8-T1, по средним QLIKE ≥ 0,40 и QLIKE W8-T1 < F⁰ (обнуление — доля 0, провал);
  A-FORM: тот же мир — (а) доля разрыва «W8-T1d → оракул», закрытая W8-T1, ≥ 0,20; (б) средний |cos(v̂, v_ист)| по активным месяцам и реализациям ≥ 0,80; (в) ĉ > 0 (знак c_ист) в ≥ 90 % месячных подгонок;
  A-F: F > 0 и конечен во всех прогонах; плюс модель, вложения, PIT, сдвиг, детерминизм, скан (как `--pre`).
  Справочно (не условие): диагональный квадратичный мир `wp_syn.quadw` (54200…54209) и линейный мир `wp_syn.linw` (54300…54309) — W8-T1 против W6-Q2-пути и q2l; цена W6-Q2-пути и q2l на тех же нулях.
Диапазон seeds 54000…54999 — только для `--admit` (назначен координатором).
Запуск: python3 -W ignore -m models_v2.s18.wt_chk --pre | --smoke | --admit"""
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
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w1_reg_w2 as W2  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_chk as PC  # noqa: E402
from models_v2.s18 import wp_syn as S  # noqa: E402
from models_v2.s18 import wp_walk as W  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import wq_walk as Q  # noqa: E402
from models_v2.s18 import wt_model as TM  # noqa: E402
from models_v2.s18 import wt_syn as TS  # noqa: E402
from models_v2.s18 import wt_walk as T  # noqa: E402

OUTD = WKD.ROOT / "docs/otchety/harj_struct/W8/T"
ADMIT, LOCK = OUTD / "ADMIT.json", OUTD / "ADMIT.lock"
B8_MAX, NZ_MIN, CROSS_MIN, COS_MIN, SIGN_MIN = 0.50, 0.40, 0.20, 0.80, 0.90
TOL_BIG, TOL_AX, TOL_DIAG, TOL_GRAD, TAUT = 1e-8, 1e-12, 1e-8, 1e-6, 0.01
PRE_NULL, PRE_R1, PRE_PIT = 64900, 64901, 64902
CFG = {
    "admit": dict(null=tuple(range(54000, 54050)), r1=tuple(range(54100, 54120)), quad=tuple(range(54200, 54210)), lin=tuple(range(54300, 54310))),
    "smoke": dict(null=tuple(range(64700, 64750)), r1=tuple(range(64800, 64820)), quad=tuple(range(64850, 64860)), lin=tuple(range(64870, 64880))),
}
N_B8 = 5
FILES_FIX = ["models_v2/s18/wt_model.py", "models_v2/s18/wt_walk.py", "models_v2/s18/wt_syn.py", "models_v2/s18/wt_chk.py",
             "docs/otchety/harj_struct/W8/T/CARD.md", "docs/otchety/harj_struct/W8/T/REG.json", "docs/otchety/harj_struct/W8/T/GATES.md",
             "docs/otchety/harj_struct/W8/T/DIFF.md"]
_C = {}


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = WK.load(st=WKD.load(WKD.OUT))
    return _C["D"]


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot() -> dict:
    ds = [WK.OUT, W.OUT, Q.OUT, WKD.ROOT / "data/regen/harj_struct/W7/R", T.OUT, WKD.ROOT / "docs/otchety/harj_struct/W6/Q", WKD.ROOT / "docs/otchety/harj_struct/W7/R"]
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + [p for d in ds if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(OUTD.glob("*")) if p.is_file() and p.name not in (ADMIT.name, LOCK.name)]
    return {str(p): _sha(p) for p in fs}


def closure() -> dict:
    """sha256 всего замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + склад K + rck."""
    base = WKD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WKD.ROOT): _sha(WKD.ROOT / os.path.relpath(f, WKD.ROOT)) for f in fs}
    out.update({os.path.relpath(p, WKD.ROOT): _sha(p) for p in (WKD.OUT, WFD.RCK)})
    return out


def _run(D: dict, var: str, pool=None, mod=T) -> pd.DataFrame:
    return mod.assemble(D, var, mod.walk(D, var, pool))


def _lnA(parts: list, n: int) -> np.ndarray:
    out = np.zeros(n)
    for a, b, r in parts:
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def _act(df: pd.DataFrame) -> np.ndarray:
    return (df["active"] & ~df["masked"]).to_numpy()


def _months(D: dict, z: str = "main") -> list:
    """[(a, T)] активных месяцев: начало месяца и обучающее множество (пул без маски)."""
    out = []
    for a in YA.month_starts(D["x"]["d"]):
        P = np.asarray(RL.pool_of("CK", None, D["x"], a), int)
        if len(P) >= RW.MIN_POOL:
            out.append((a, P[~D["masks"][z][P]]))
    return out


def k_model() -> list:
    """Совпадение конвенции с W6-Q2 на синтетике (первый и последний активный месяц, нуль 64900 и ранг 1 64901)."""
    D, bad = _D(), []
    lam = TM.lam_vec(TM.LAM_L, TM.LAM_Q)
    lq = QM.lam_vec(TM.LAM_L, TM.LAM_Q, 7)
    mon = _months(D)
    rng = np.random.default_rng(PRE_NULL)
    for name, rv in (("нуль %d" % PRE_NULL, KS.null(D, PRE_NULL)), ("ранг 1 %d" % PRE_R1, TS.r1w(D, PRE_R1))):
        e_all = np.log(rv / D["F0"])
        for a, Tm in (mon[0], mon[-1]):
            XT, _ = M.std(D["Z"]["main"][Tm], D["Z"]["main"][Tm[:1]])
            QT, _ = W.design(XT, XT[:1], "scale")
            WT, _, s = TM.wcoords(XT, XT[:1])
            e = e_all[Tm]
            ax = 0.0
            for j in range(3):
                th = TM.inner(XT, WT[:, j] ** 2, e, lam)[0]
                ref = QM.fit_ln(np.column_stack([XT, QT[:, 4 + j]]), e, np.r_[lq[:4], lq[4 + j]])
                ax = max(ax, float(np.max(np.abs(th - ref))))
            b = QM.fit_ln(QT, e, lq)
            jq = float(0.5 * np.mean((e - QT @ b) ** 2) + lq @ (b * b))
            jm = TM.obj_M(XT, WT, e, b[:4], np.diag(b[4:]), lam)
            f = TM.fit_r1(XT, WT, e, lam)
            jr = TM.obj_M(XT, WT, e, f["theta"][:4], f["theta"][4] * np.outer(f["v"], f["v"]), lam)
            dg = float(np.max(np.abs(TM.fit_diag_lbfgs(XT, WT, e, lam) - b)))
            u = rng.normal(size=3)
            g = TM.profile(u, XT, WT, e, lam)[1]
            gn = np.array([(TM.profile(u + h, XT, WT, e, lam)[0] - TM.profile(u - h, XT, WT, e, lam)[0]) / 2e-5 for h in 1e-5 * np.eye(3)])
            rg = float(np.max(np.abs(g - gn)) / max(np.max(np.abs(g)), 1e-12))
            ok = ax <= TOL_AX and abs(jq - jm) <= 1e-14 and abs(jr - f["J"]) <= 1e-14 and dg <= TOL_DIAG and rg <= TOL_GRAD
            print("model [%s, D = %s, |T| = %d]: v = e_j → гребень = wq_model.fit_ln на [1, z̃, z̃_j²/s_j] max %.1e (≤ %.0e); J(diag b_Q) − J_Q2 %.1e; J(c·vv') − J*_T %.1e; "
                  "L-BFGS на диагональном классе из 13 стартов → W6-Q2 (замкнутая форма) max %.1e (≤ %.0e); градиент профиля: аналит. к числ. отн. %.1e (≤ %.0e); s = %s; старт %d, c = %.4f: %s"
                  % (name, pd.Timestamp(D["d"][a]).date(), len(Tm), ax, TOL_AX, jq - jm, jr - f["J"], dg, TOL_DIAG, rg, TOL_GRAD, np.round(s, 3).tolist(), f["start"], f["theta"][4], ok))
            bad += [] if ok else ["model [%s, %s]: совпадение с W6-Q2 / градиент нарушены" % (name, pd.Timestamp(D["d"][a]).date())]
    return bad


def k_nest() -> list:
    D, bad = _D(), []
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv", "F"])
    for v in T.VARS:
        df = _run(D, v, pool=lambda a: np.array([], int))
        same = all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")) and df["F"].to_numpy().tobytes() == ref["F"].to_numpy().tobytes()
        bad += [] if same else ["%s: пустой пул — F ≠ S-RCK побитно" % v]
    print("nest: пустой пул (реальные входы, без подгонки) → F = S-RCK побитно у %d рядов: %s" % (len(T.VARS), not bad))
    n = len(D["F0"])
    for name, Ds in (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("ранг 1 %d" % PRE_R1, KS.with_rv(D, TS.r1w(D, PRE_R1)))):
        d = float(np.max(np.abs(_lnA(T.walk(Ds, "t1big"), n) - _lnA(Q.walk(Ds, "q2l"), n))))
        bad += [] if d <= TOL_BIG else ["[%s] t1big к q2l: %.2e > %.0e" % (name, d, TOL_BIG)]
        same_x = all(r1["sha"] == r2["sha"] for (_, _, r1), (_, _, r2) in zip(T.walk(Ds, "t1ax0"), Q.walk(Ds, "wq2")))
        bad += [] if same_x else ["[%s] T, XT, XR у W8-T ≠ W6-Q2" % name]
        axd = [_lnA(T.walk(Ds, "t1ax%d" % j), n).tobytes() == _lnA(T.walk(Ds, "t1ax%dd" % j), n).tobytes() for j in range(3)]
        bad += [] if all(axd) else ["[%s] осевая v: T1d ≠ T побитно (%s)" % (name, axd)]
        print("nest [%s]: λ_Q = 1e12 → q2l (wq_walk) max |Δ ln A| = %.2e (≤ %.0e); T, XT, XR = W6-Q2 (sha по месяцам): %s; осевая v = e_j → T1d ≡ T побитно (j = 0, 1, 2): %s"
              % (name, d, TOL_BIG, same_x, axd))
    Dr = KS.with_rv(D, TS.r1w(D, PRE_R1))
    p1, pd_ = T.walk(Dr, "wt1"), T.walk(Dr, "wt1d")
    same_p = all(r1["p"].tobytes() == r2["p"].tobytes() and r1["start"] == r2["start"] for (_, _, r1), (_, _, r2) in zip(p1, pd_))
    print("nest: W8-T1d — те же параметры (a, b, c, v) и старт, что W8-T1, во всех месяцах (побитно, мир ранга 1): %s" % same_p)
    bad += [] if same_p else ["параметры W8-T1d ≠ W8-T1 — абляция не при фиксированных параметрах"]
    F1 = T.assemble(Dr, "wt1", p1)["F"].to_numpy()
    for other, Fo in (("q2l", _run(Dr, "q2l", mod=Q)["F"].to_numpy()), ("wt1d", T.assemble(Dr, "wt1d", pd_)["F"].to_numpy())):
        diff = float(np.max(np.abs(np.log(F1 / Fo))))
        print("nest: нетавтологичность — мир ранга 1, max |ln F(wt1)/F(%s)| = %.3f (> %.2f)" % (other, diff, TAUT))
        bad += [] if diff > TAUT else ["wt1 ≈ %s на мире ранга 1 — вложение слепо" % other]
    return bad


def k_pit() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, TS.r1w(D, PRE_PIT))
    base = {v: _run(Ds, v)["F"].to_numpy() for v in T.VARS}
    rng = np.random.default_rng(PRE_PIT)
    for i in PC._cuts(D):
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        fut_t, fut_d = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][fut_t] *= np.exp(rng.normal(0, 1.5, fut_t.sum()))
        C["F0"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        for z in C["Z"].values():
            z[fut_d] += rng.normal(0, 2.0, z[fut_d].shape)
        ok = True
        for v in T.VARS:
            if _run(C, v)["F"].to_numpy()[: i + 1].tobytes() != base[v][: i + 1].tobytes():
                ok = False
                bad.append("%s: порча после %s меняет прогноз ≤ d*" % (v, pd.Timestamp(ds).date()))
        a = max(p for p in YA.month_starts(D["x"]["d"]) if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        C2 = dict(Ds, rv=Ds["rv"].copy())
        C2["rv"][j] *= 50.0
        seen = {v: _run(C2, v)["F"].to_numpy()[a: i + 1].tobytes() != base[v][a: i + 1].tobytes() for v in ("wt1", "wt1d")}
        print("pit: d* = %s — все ряды VARS ≤ d* побитно: %s; порча пары t⁺ = %s (в пуле месяца) меняет W8-T1 / W8-T1d: %s / %s"
              % (pd.Timestamp(ds).date(), ok, pd.Timestamp(D["tp"][j]).date(), seen["wt1"], seen["wt1d"]))
        bad += ["проверка PIT слепа (%s) при d* = %s" % (v, pd.Timestamp(ds).date()) for v, s in seen.items() if not s]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    for v in T.VARS:
        try:
            _run(Ds, v, pool=mut)
            bad.append("%s: мутант «закрыто + 1» не отказан" % v)
        except SystemExit:
            print("pit: %s — мутант пула «закрыто + 1» отказан сторожем прохода: True" % v)
    return bad


def k_shift() -> list:
    D, bad = _D(), []
    src, pos, sdt = D["src"], D["pos"], D["sdates"]
    exact = bool((src == pos - WK.SHIFT).all() and (src >= 0).all() and (src < pos).all())
    lag = np.searchsorted(sdt, D["d"]) - src
    df = _run(KS.with_rv(D, KS.null(D, PRE_NULL)), "wt1e")
    same_mask = bool((df["masked"].to_numpy() == D["masks"]["shift"]).all())
    v = T.spec("wt1e")
    rest = all(v[k] == T.VARS["wt1"][k] for k in ("form", "lam", "fix"))
    print("shift: источник W8-T1e = позиция − 252 сессии склада, без переноса: %s; лаг min/max %d/%d; вход z = Z[\"shift\"] (как K1e, Q1e): %s; маска = K1e (%d строк): %s; форма, λ, старты = W8-T1: %s"
          % (exact, lag.min(), lag.max(), v["z"] == WK.VARS["wk1e"]["z"], int(D["masks"]["shift"].sum()), same_mask, rest))
    bad += [] if exact and lag.min() == lag.max() == WK.SHIFT else ["сдвиг не ровно 252 сессии или с переносом"]
    return bad + ([] if same_mask and v["z"] == WK.VARS["wk1e"]["z"] and rest else ["маска, вход или подгонка W8-T1e ≠ K1e / W8-T1"])


def k_det() -> list:
    D = _D()
    Ds = KS.with_rv(D, KS.null(D, PRE_NULL))
    p1, p2 = T.walk(Ds, "wt1"), T.walk(Ds, "wt1")
    same = all((r1["lnA"] is None and r2["lnA"] is None) or (r1["lnA"].tobytes() == r2["lnA"].tobytes() and r1["p"].tobytes() == r2["p"].tobytes() and r1["start"] == r2["start"])
               for (_, _, r1), (_, _, r2) in zip(p1, p2))
    act = [r for _, _, r in p1 if r["active"]]
    gmax = max(r["g"] for r in act)
    st = np.bincount([r["start"] for r in act], minlength=len(TM.STARTS)).tolist()
    print("det: два прохода W8-T1 (нуль %d) побитно равны (ln A, параметры, старт): %s; стартов %d (фиксированный список); max |∇_v| по стартам и месяцам %.1e (≤ %.0e); выбранный старт по месяцам %s"
          % (PRE_NULL, same, len(TM.STARTS), gmax, TM.TOL_G, st))
    return [] if same and len(TM.STARTS) == 13 else ["проход W8-T1 не детерминирован"]


def k_scan() -> list:
    wave = next((w for w, t in W2.WAVE_TEAMS.items() if "T" in t), None)
    b = GU.team_scan("T")
    print("scan: волна команды T в WAVE_TEAMS: %s; w1_guard.team_scan(T): %s" % (wave or "нет (строку W8 добавляет инженер I)", b or "пусто"))
    return b + ([] if wave == "W8" else ["T нет в WAVE_TEAMS как W8 — скан проверяет пути W1/T (ждёт инженера I)"])


def _cost(Ds: dict, df: pd.DataFrame) -> tuple:
    a, F = _act(df), df["F"].to_numpy()
    fin = bool(np.isfinite(F).all() and (F > 0).all())
    return 100.0 * (KS.qlike(Ds["rv"][a], F[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0), fin, a


NULL_RUNS = (("T1", "wt1", T), ("Q2", "wq2", Q), ("Q2L", "q2l", Q))
SIG_RUNS = (("T1", "wt1", T), ("T1d", "wt1d", T), ("Q2", "wq2", Q), ("Q2L", "q2l", Q))


def syn(cfg: dict) -> tuple:
    """-> (bad, res): условия A-B8, A-B8w, A-NZ, A-FORM, A-F и справочные миры."""
    D, bad, res = _D(), [], {}
    cost = {k: [] for k, _, _ in NULL_RUNS}
    for sd in cfg["null"]:
        Ds = KS.with_rv(D, KS.null(D, sd))
        for k, v, mod in NULL_RUNS:
            c, fin, _ = _cost(Ds, _run(Ds, v, mod=mod))
            cost[k].append(c)
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
    for k, c in cost.items():
        c = np.array(c)
        g = c.reshape(-1, N_B8).mean(1)
        r = dict(b8=float(c[:N_B8].mean()), b8_seeds=list(cfg["null"][:N_B8]), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)), sd5=float(c.std(ddof=1) / np.sqrt(N_B8)),
                 groups_over=int((g > B8_MAX).sum()), groups=len(g), group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + k] = r
        tag = "A-B8" if k == "T1" else "справочно"
        print("%s %s: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f, sd среднего 5 %.3f; групп по 5 с B8 > %.2f: %d из %d [min %.3f; max %.3f]"
              % (tag, k, cfg["null"][0], cfg["null"][N_B8 - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], r["sd5"], B8_MAX, r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        if k == "T1":
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 T1: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w T1: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    mon = _months(D)
    worlds = (("r1", TS.r1w, TS.oracle_r1(D)), ("quad", S.quadw, S.oracle(D, S.G_Q)), ("lin", S.linw, S.oracle(D, S.G_L)))
    for wn, gen, orc in worlds:
        qs = {k: [] for k, _, _ in SIG_RUNS}
        q0, qo, cos, sgn = [], [], [], []
        for sd in cfg[wn]:
            Ds = KS.with_rv(D, gen(D, sd))
            for k, v, mod in SIG_RUNS:
                parts = mod.walk(Ds, v)
                df = mod.assemble(Ds, v, parts)
                _, fin, a = _cost(Ds, df)
                qs[k].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))
                bad += [] if fin else ["%s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]
                if k == "T1" and wn == "r1":
                    act = [r for _, _, r in parts if r["active"]]
                    cos += [abs(float(TS.true_dir(D, Tm) @ r["p"][5:8])) for (_, Tm), r in zip(mon, act)]
                    sgn += [bool(r["p"][4] > 0) for r in act]
            q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
            qo.append(KS.qlike(Ds["rv"][a], orc[a]))
        m0, mo = float(np.mean(q0)), float(np.mean(qo))
        mq = {k: float(np.mean(x)) for k, x in qs.items()}
        sh = lambda k, base: (mq[base] - mq[k]) / (mq[base] - mo)  # noqa: E731
        per = (np.array(qs["Q2L"]) - np.array(qs["T1"])) / (np.array(qs["Q2L"]) - np.array(qo))
        r = dict(seeds=[cfg[wn][0], cfg[wn][-1]], q_F0=m0, q_orc=mo, q={k: x for k, x in mq.items()}, share_oracle={k: (m0 - x) / (m0 - mo) for k, x in mq.items()},
                 nz_share=sh("T1", "Q2L"), nz_min_seed=float(per.min()), cross_share=sh("T1", "T1d"), t1_vs_q2_pct=100 * (mq["T1"] / mq["Q2"] - 1), vs_F0_pct={k: 100 * (x / m0 - 1) for k, x in mq.items()})
        if wn == "r1":
            r.update(cos_mean=float(np.mean(cos)), cos_min=float(np.min(cos)), sign_share=float(np.mean(sgn)), n_fits=len(sgn))
        res[wn] = r
        tag = "A-NZ/A-FORM" if wn == "r1" else "справочно"
        print("%s [%s, seeds %d…%d]: доля оракула T1 %.3f, T1d %.3f, Q2 %.3f, Q2L %.3f; доля разрыва «Q2L → оракул», закрытая T1, %.3f (min по реализациям %.3f)%s; "
              "доля разрыва «T1d → оракул», закрытая T1, %.3f%s; T1 к Q2-пути %+.2f %%; к F⁰: T1 %+.2f %%, Q2 %+.2f %%"
              % (tag, wn, cfg[wn][0], cfg[wn][-1], r["share_oracle"]["T1"], r["share_oracle"]["T1d"], r["share_oracle"]["Q2"], r["share_oracle"]["Q2L"], r["nz_share"], r["nz_min_seed"],
                 " (≥ %.2f)" % NZ_MIN if wn == "r1" else "", r["cross_share"], " (≥ %.2f)" % CROSS_MIN if wn == "r1" else "", r["t1_vs_q2_pct"], r["vs_F0_pct"]["T1"], r["vs_F0_pct"]["Q2"]))
        if wn == "r1":
            print("A-FORM [r1]: средний |cos(v̂, v_ист)| %.3f (≥ %.2f), min %.3f; доля ĉ > 0 %.3f (≥ %.2f) по %d месячным подгонкам"
                  % (r["cos_mean"], COS_MIN, r["cos_min"], r["sign_share"], SIGN_MIN, r["n_fits"]))
            bad += [] if r["nz_share"] >= NZ_MIN and mq["T1"] < m0 else ["A-NZ: доля %.3f < %.2f или не лучше F⁰" % (r["nz_share"], NZ_MIN)]
            bad += [] if r["cross_share"] >= CROSS_MIN else ["A-FORM (а): доля %.3f < %.2f" % (r["cross_share"], CROSS_MIN)]
            bad += [] if r["cos_mean"] >= COS_MIN else ["A-FORM (б): |cos| %.3f < %.2f" % (r["cos_mean"], COS_MIN)]
            bad += [] if r["sign_share"] >= SIGN_MIN else ["A-FORM (в): доля знака %.3f < %.2f" % (r["sign_share"], SIGN_MIN)]
    return bad, res


CHECKS = dict(inputs=PC.k_inputs, act=PC.k_act, model=k_model, nest=k_nest, pit=k_pit, shift=k_shift, det=k_det, scan=k_scan)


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
    lock.write_text(json.dumps({"v": "wt-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot()
    bad = _pre()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg)
    bad["syn"] = b
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha CKPT/TRIALS реестра, rck, рядов K, P, Q, R, документов W6/Q, W7/R, выходов и документов W8/T кроме ADMIT.json и ADMIT.lock до и после равны): %s" % ro)
    rec = {"v": "wt-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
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
    print("только чтение (sha CKPT/TRIALS реестра, rck, рядов K, P, Q, R, документов W6/Q, W7/R, выходов и документов W8/T кроме ADMIT.json и ADMIT.lock до и после равны): %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
