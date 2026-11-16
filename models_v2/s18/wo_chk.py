"""W4-O: проверки до счёта (Ж-279 пп. 4–9; карточка `docs/otchety/harj_struct/W4/O/CARD.md`, гейты `GATES.md`). Только чтение: ничего не пишет.
Реальная RV D_M не читается: `wo_walk.load_rv` на время проверок подменён отказом (возврат — в finally); реальные — только d, t⁺, F рядов A, K и склады входов.
- inp: sha входов, даты, восстановление ln σ̂_K (max |Δ ln A K| ≤ 1e-12), сдвиг контроля X_{i−252} без переноса; значения h не печатаются.
- nest: на реальных F: α = 0 ⇒ F_A побитно, α = 1 ⇒ F_K побитно, α = ½ ⇒ ln F = (ln F_A + ln F_K)/2 (≤ 1e-12 отн.); h = 0 ⇒ F = F_A при любом α.
- iden: синтетическая Y на реальных F: формула Δ_t п. 4, тождество п. 5, D = QLIKE(F_A, F), `qlike` = `metrics.qlike` — ≤ 1e-12 (отн. к max(1, |·|)).
- grad: аналитический градиент цели = численный (центральные разности), отн. ≤ 1e-6, λ ∈ {0; 1}, вход с состоянием и постоянный.
- lam: известный ответ правила λ: h ≡ 0 в пуле ⇒ все оценки равны ⇒ λ* = inf (равенство — больший λ); мутант «блок в обучении» отказан.
- lam: также ρ = inf у модели состояния = постоянный вес побитно (вложение версии 2).
- syn: миры `wo_syn` (seeds 6…10 — версия 2; seeds 1…5 — версия 1, G7 FAIL), пороги — в `GATES.md` (объявлены до прогона).
- pit: реальные F и входы, синтетическая Y; D₀ — первый торговый день месяцев PIT_M; порча Y пар t⁺ > D₀ и F_A, F_K, X, Xc дней d > D₀ не меняет α и F дней d ≤ D₀ побитно (wo1, wo1b, wo1c);
  порча Y одной пары пула (t⁺ ≤ D₀) меняет α месяца D₀ (тест не слеп); мутанты «закрыто + 1» и «стандартизация по всей выборке» ловятся.
- diag: сводная п. 5 (`wo_diag.table`) на синтетике: тождество ≤ 1e-12, оракула нет; на реальных — отказ (RV не читается).
- guard: до регистрации `wo_walk.guard` и `load_rv` отказывают; в `data/regen/harj_struct/W4/O` файлов нет.
- ro: sha256 входов, rck, rcd, реестра и контрольной точки до и после.
Запуск: python3 -W ignore -m models_v2.s18.wo_chk --all | inp | nest | iden | grad | lam | syn | pit | guard"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2 import metrics as MT  # noqa: E402
from models_v2.s13.v6_1_wf import closed_rows  # noqa: E402
from models_v2.s18 import w1_reg as WR  # noqa: E402
from models_v2.s18 import wk_model as WKM  # noqa: E402
from models_v2.s18 import wo_data as OD  # noqa: E402
from models_v2.s18 import wo_model as OM  # noqa: E402
from models_v2.s18 import wo_syn as SY  # noqa: E402
from models_v2.s18 import wo_walk as WW  # noqa: E402

TOL = 1e-12
PIT_M = ("2024-06", "2025-03", "2026-01")
SEEDS = (6, 7, 8, 9, 10)          # версия 2 модели; seeds 1…5 — версия 1 (G7 FAIL, `GATES.md`)
LEARN = ("wo1", "wo1b", "wo1c")


def _rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b)))) if a.size else 0.0


def _ro_files() -> list:
    from models_v2.s18 import wf_data as WFD
    return list(OD.SHA) + [WFD.RCK, OD.H / "RD/rcd.parquet", WR.TRIALS, WR.CKPT]


def _bomb(*a, **k):
    raise SystemExit("реальная RV D_M в проверках не читается — отказ (бомба wo_chk)")


def c_inp(D) -> list:
    bad = [] if D["k_err"] <= TOL and D["k_rows"] > 0 else ["ln σ̂_K не восстановлен"]
    X, Xc = D["X"], D["Xc"]
    bad += [] if np.isnan(Xc[:OD.SHIFT]).all() and np.array_equal(Xc[OD.SHIFT:], X[:-OD.SHIFT], equal_nan=True) else ["Xc ≠ X строки i − 252 без переноса"]
    bad += [] if np.array_equal(D["ok"], np.isfinite(D["ls_k"]) & np.isfinite(D["y_a"])) else ["ok ≠ конечности входов"]
    print("inp: sha ok, строк %d, ln σ̂_K сверен на %d строках (max %.1e), X конечен %d, Xc %d — %s" % (len(X), D["k_rows"], D["k_err"], D["ok"].sum(), D["okc"].sum(), "ok" if not bad else bad))
    return bad


def c_nest(D) -> list:
    fa, fk, h = D["fa"], D["fk"], D["h"]
    bad = [] if np.array_equal(OM.forecast(fa, fk, 0.0), fa) else ["α = 0 ≠ F_A побитно"]
    bad += [] if np.array_equal(OM.forecast(fa, fk, 1.0), fk) else ["α = 1 ≠ F_K побитно"]
    e = _rel(np.log(OM.forecast(fa, fk, 0.5)), 0.5 * (np.log(fa) + np.log(fk)))
    bad += [] if e <= TOL else ["α = ½: тождество geo %.2e" % e]
    z = h == 0
    bad += [] if all(np.array_equal(OM.forecast(fa, fk, a)[z], fa[z]) for a in (0.3, 0.5, 0.9)) else ["h = 0 ⇒ F ≠ F_A"]
    rng = np.random.default_rng(7)
    a = rng.random(len(fa))
    e2 = _rel(np.log(OM.forecast(fa, fk, a)), (1 - a) * np.log(fa) + a * np.log(fk))
    bad += [] if e2 <= TOL else ["geo при случайном α %.2e" % e2]
    from models_v2.s18 import wm_amp as WM            # оператор W3-M (F₀·exp(a·δ)) — тот же: адресная эквивалентность (CARD разд. 3)
    a = np.clip(a, 1e-6, 1 - 1e-6)
    bad += [] if np.array_equal(OM.forecast(fa, fk, a), WM.forecast(fa, fk, a)) else ["оператор ≠ wm_amp.forecast при α ∈ (0; 1)"]
    print("nest: α=0 → A, α=1 → K побитно; geo ½ %.1e, случайное α %.1e; оператор = W3-M побитно — %s" % (e, e2, "ok" if not bad else bad))
    return bad


def c_iden(D) -> list:
    fa, fk, h = D["fa"], D["fk"], D["h"]
    rng = np.random.default_rng(11)
    y = np.sqrt(fa * fk) * np.exp(rng.normal(-0.045, 0.3, len(fa)))
    a = rng.random(len(fa))
    F = OM.forecast(fa, fk, a)
    e1 = _rel(OM.qlike(y, F) - OM.qlike(y, fa), OM.delta(y / fa, h, a))
    e2 = _rel(0.5 * (OM.qlike(y, fa) + OM.qlike(y, fk)) - OM.qlike(y, np.sqrt(fa * fk)), OM.geo_gap(y, fa, fk))
    e3 = _rel(OM.pen(np.log(F / fa)), OM.qlike(fa, F))
    e4 = _rel(OM.qlike(y, F), MT.qlike(y, F))
    bad = ["%s %.2e" % (n, e) for n, e in (("Δ_t п. 4", e1), ("тождество п. 5", e2), ("D = QLIKE(F_A, F)", e3), ("qlike ≠ metrics", e4)) if not e <= TOL]
    print("iden: Δ_t %.1e, п. 5 %.1e, D %.1e, qlike %.1e — %s" % (e1, e2, e3, e4, "ok" if not bad else bad))
    return bad


def c_grad() -> list:
    rng = np.random.default_rng(3)
    n, bad, worst = 400, [], 0.0
    for p in (1, 4):
        X = np.hstack([np.ones((n, 1)), rng.standard_normal((n, p - 1))])
        h, r = rng.normal(0, 0.2, n), np.exp(rng.normal(0, 0.4, n))
        for lam in (0.0, 1.0):
            w = rng.normal(0, 0.7, p)
            g = OM.obj(w, X, h, r, lam)[1]
            num = np.array([(OM.obj(w + e, X, h, r, lam)[0] - OM.obj(w - e, X, h, r, lam)[0]) / 2e-6 for e in np.eye(p) * 1e-6])
            er = float(np.max(np.abs(g - num) / np.maximum(1e-8, np.abs(num))))
            worst = max(worst, er)
            bad += [] if er <= 1e-6 else ["градиент p=%d λ=%g: %.2e" % (p, lam, er)]
    print("grad: max отн. %.1e — %s" % (worst, "ok" if not bad else bad))
    return bad


def c_lam() -> list:
    rng = np.random.default_rng(5)
    n = OM.MIN_T
    tp = np.datetime64("2020-01-02") + np.arange(1, n + 1).astype("timedelta64[D]")
    d = tp - np.timedelta64(1, "D")
    lam, rho, sc = OM.choose(rng.standard_normal((n, 3)), np.zeros(n), np.exp(rng.normal(0, 0.3, n)), tp, d, WKM.std)
    bad = [] if lam == np.inf and len(set(sc.values())) == 1 else ["h ≡ 0: λ* = %r, оценки %s" % (lam, sc)]
    # вложение: ρ = inf у модели состояния = постоянный вес (тот же w₀, наклоны 0)
    X = np.hstack([np.ones((n, 1)), rng.standard_normal((n, 3))])
    hh, rr = rng.normal(0, 0.2, n), np.exp(rng.normal(0, 0.3, n))
    w4, w1 = OM.fit(X, hh, rr, 1.0, np.inf), OM.fit(X[:, :1], hh, rr, 1.0, 0.0)
    bad += [] if np.array_equal(w4, np.r_[w1, 0.0, 0.0, 0.0]) else ["ρ = inf ≠ постоянному весу: %s / %s" % (w4, w1)]

    def mut(tpT, dT):
        return [(np.arange(len(tpT) - (OM.NB - b - 1) * OM.LB), va) for b, (tr, va) in enumerate(OM.blocks(tpT, dT))]
    try:
        OM.choose(None, hh, rr, tp, d, WKM.std, mut)
        bad.append("мутант «блок в обучении» не отказан")
    except SystemExit:
        pass
    print("lam: h ≡ 0 ⇒ λ* = inf; ρ = inf ⇒ постоянный вес побитно; мутант «блок в обучении» отказан — %s" % ("ok" if not bad else bad))
    return bad


def _q(y, F, m=None) -> float:
    q = OM.qlike(y, F)
    return float(np.mean(q if m is None else q[m]))


def c_syn() -> list:
    cal, bad, rep = SY.calendar(), [], {}
    for s in SEEDS:
        for kind in ("same", "none", "none0", "cond"):
            inp, y, ast = SY.world(kind, s, cal)
            S = {v: WW.series(inp, y, v) for v in WW.VARS}
            if kind == "same":
                bad += ["same seed %d: %s ≠ F_A" % (s, v) for v, df in S.items() if not np.array_equal(df["F"].to_numpy(), inp["fa"])]
                continue
            L = S["wo1"]["code"].to_numpy() != "hist"           # месяцы с обучением (общий пул обучаемых рядов)
            q = {v: _q(y, S[v]["F"], L) for v in WW.VARS}
            qa = _q(y, inp["fa"], L)
            if kind == "none":
                rep.setdefault("none_a", []).append(float(S["wo1b"]["alpha"][S["wo1b"]["code"] == "fit"].mean()) if (S["wo1b"]["code"] == "fit").any() else 0.0)
                for v in ("wo1", "wo1c"):
                    c = 100 * (q[v] / q["wo1b"] - 1)
                    rep.setdefault("none_%s" % v, []).append(c)
                    bad += [] if c <= 0.5 else ["none seed %d: %s дороже постоянного на %.3f %%" % (s, v, c)]
            elif kind == "none0":
                for v in LEARN:
                    c = 100 * (q[v] / qa - 1)
                    rep.setdefault("none0_%s" % v, []).append(c)
                    bad += [] if c <= 0.5 else ["none0 seed %d: %s дороже A на %.3f %%" % (s, v, c)]
            else:
                fit = S["wo1"]["code"].to_numpy() == "fit"
                st = inp["X"][:, 1] > 0
                a0, a1, lf = float(S["wo1"]["alpha"][fit & ~st].mean()), float(S["wo1"]["alpha"][fit & st].mean()), SY.label_freq(inp, y)
                rep.setdefault("cond_a0", []).append(a0)
                rep.setdefault("cond_a1", []).append(a1)
                rep.setdefault("cond_gain", []).append(100 * (q["wo1"] / q["wo1b"] - 1))
                rep.setdefault("cond_ctrl", []).append(100 * (q["wo1c"] / q["wo1b"] - 1))
                rep.setdefault("cond_oracle", []).append(100 * (q["wo1"] / _q(y, OM.forecast(inp["fa"], inp["fk"], ast), L) - 1))
                bad += [] if a0 <= 0.25 and lf >= 0.55 else ["cond seed %d: α(S0) %.3f, доля выигрышей K в S0 %.3f" % (s, a0, lf)]
                bad += [] if rep["cond_ctrl"][-1] >= -0.5 else ["cond seed %d: контроль лучше постоянного на %.3f %%" % (s, -rep["cond_ctrl"][-1])]
    md = {k: float(np.median(v)) for k, v in rep.items()}
    bad += [] if 0.25 <= md["none_a"] <= 0.55 else ["none: медиана постоянного α %.3f ∉ [0,25; 0,55]" % md["none_a"]]
    bad += [] if md["cond_a1"] >= 0.6 else ["cond: медиана α(S1) %.3f < 0,6" % md["cond_a1"]]
    bad += [] if md["cond_gain"] <= -1.0 else ["cond: медиана выигрыша состояния к постоянному %.3f %% > −1 %%" % md["cond_gain"]]
    print("syn (seeds %s, медианы): %s — %s" % (list(SEEDS), {k: round(v, 4) for k, v in md.items()}, "ok" if not bad else bad))
    return bad


def _pit_y(D):
    rng = np.random.default_rng(13)
    return np.sqrt(D["fa"] * D["fk"]) * np.exp(rng.normal(-0.045, 0.3, len(D["fa"])))


def _spoil(D, y, D0):
    d0 = np.datetime64(D0)
    E = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in D.items()}
    fut, y2 = D["d"].to_numpy("datetime64[ns]") > d0, y.copy()
    y2[D["tp"] > d0] *= 7.3
    E["fa"][fut] *= 1.37
    E["fk"][fut] *= 0.61
    E["h"] = np.log(E["fk"]) - np.log(E["fa"])
    E["X"][fut] = E["X"][fut] * 1.9 + 0.7
    E["X"][fut, 0] = E["h"][fut]
    E["Xc"] = OD.shift_back(E["X"])
    E["ok"], E["okc"] = np.isfinite(E["X"]).all(1), np.isfinite(E["Xc"]).all(1)
    return E, y2


def c_pit(D) -> list:
    y, bad = _pit_y(D), []
    dd = D["d"].to_numpy("datetime64[ns]")
    days = []
    for mth in PIT_M:                      # D₀ — первый торговый день месяца (день переоценки)
        p = pd.Period(mth, "M")
        days.append(D["d"][(D["d"].to_period("M") == p)][0])
    for D0 in days:
        E, y2 = _spoil(D, y, D0)
        past = dd <= np.datetime64(D0)
        for v in LEARN:
            a, b = WW.walk(D, y, v), WW.walk(E, y2, v)
            if not (np.array_equal(a["alpha"][past], b["alpha"][past]) and np.array_equal(OM.forecast(D["fa"], D["fk"], a["alpha"])[past], OM.forecast(E["fa"], E["fk"], b["alpha"])[past])):
                bad.append("pit %s %s: порча будущего меняет прошлое" % (D0, v))
            m = np.flatnonzero(dd == np.datetime64(D0))[0]
            if a["code"][m] != "fit":
                bad.append("pit %s %s: месяц D₀ без обучения (код %s) — проверка слепа" % (D0, v, a["code"][m]))
                continue
            y3 = y.copy()
            j = np.flatnonzero((D["tp"] <= np.datetime64(D0)) & (D["h"] != 0) & D["ok"] & D["okc"])[-5]
            y3[j] *= 25.0
            if WW.walk(D, y3, v)["alpha"][m] == a["alpha"][m]:
                bad.append("pit %s %s: порча пары пула не меняет α — проверка слепа" % (D0, v))
    D0 = days[0]
    E, y2 = _spoil(D, y, D0)
    past = dd <= np.datetime64(D0)
    tpi = pd.DatetimeIndex(D["tp"])

    def plus1(tp, d0):
        nxt = tpi[tpi > pd.Timestamp(d0)]
        return closed_rows(tp, nxt[0] if len(nxt) else d0)
    try:
        a, b = WW.walk(D, y, "wo1", closed=plus1), WW.walk(E, y2, "wo1", closed=plus1)
        if np.array_equal(a["alpha"][past], b["alpha"][past]):
            bad.append("мутант «закрыто + 1» не пойман")
    except SystemExit:
        pass
    for key, v in (("X", "wo1"), ("Xc", "wo1c")):
        a = WW.walk(D, y, v, std=lambda ZT, ZR: _whole(ZT, ZR, D[key]))
        b = WW.walk(E, y2, v, std=lambda ZT, ZR: _whole(ZT, ZR, E[key]))
        if np.array_equal(a["alpha"][past], b["alpha"][past]):
            bad.append("мутант «стандартизация по всей выборке» (%s) не пойман" % v)
    print("pit: D₀ %s; порча будущего не меняет прошлое, порча пула меняет α, мутанты пойманы — %s" % ([str(x.date()) for x in days], "ok" if not bad else bad))
    return bad


def _whole(ZT, ZR, Zall):
    """Мутант: стандартизация по всем конечным строкам ряда (включая будущее)."""
    A = Zall[np.isfinite(Zall).all(1)]
    mu, sd = A.mean(0), A.std(0, ddof=1)
    f = lambda Z: np.hstack([np.ones((len(Z), 1)), np.clip((Z - mu) / sd, -WKM.ZCLIP, WKM.ZCLIP)])  # noqa: E731
    return f(ZT), f(ZR)


def c_diag() -> list:
    """Сводная п. 5 на синтетике (мир `cond`, база S-RCK := F_A): таблица строится, тождество п. 5 по дням проходит, оракула нет; запуск на реальных — отказ до регистрации."""
    from models_v2.s18 import wo_diag as DG
    inp, y, _ = SY.world("cond", 6)
    t = DG.table(inp["fa"], inp["fk"], inp["fa"], y)
    bad = [] if float(t.loc[t["name"] == "identity_maxerr", "value"].iloc[0]) <= TOL and not t["name"].str.contains("oracle|best").any() else ["таблица п. 5 на синтетике"]
    try:
        DG.compute()
        bad.append("wo_diag.compute не отказал до регистрации")
    except SystemExit:
        pass
    print("diag: таблица п. 5 на синтетике (%d строк), тождество ≤ 1e-12, до регистрации отказ — %s" % (len(t), "ok" if not bad else bad))
    return bad


def c_guard() -> list:
    bad = []
    for fn in (lambda: WW.guard(True, "wo1"), WW.load_rv):
        try:
            fn()
            bad.append("guard / load_rv не отказали до регистрации")
        except SystemExit:
            pass
    have = sorted(p.name for p in WW.OUT.rglob("*") if p.is_file()) if WW.OUT.exists() else []
    bad += ["в W4/O есть файлы %s" % have] if have else []
    print("guard: до регистрации отказ, W4/O пуст — %s" % ("ok" if not bad else bad))
    return bad


def main(argv) -> int:
    what = argv[0] if argv else "--all"
    ro0 = {p: OD.sha_file(p) for p in _ro_files()}
    real_rv = WW.load_rv
    WW.load_rv = _bomb
    bad = []
    try:
        need = what in ("--all", "inp", "nest", "iden", "pit")
        D = OD.load() if need else None
        steps = {"inp": lambda: c_inp(D), "nest": lambda: c_nest(D), "iden": lambda: c_iden(D), "grad": c_grad, "lam": c_lam, "syn": c_syn, "pit": lambda: c_pit(D),
                 "diag": c_diag, "guard": lambda: (WW.__setattr__("load_rv", real_rv), c_guard())[1]}
        for k in (steps if what == "--all" else [what]):
            bad += steps[k]()
            WW.load_rv = _bomb
    finally:
        WW.load_rv = real_rv
    ro1 = {p: OD.sha_file(p) for p in _ro_files()}
    bad += ["ro: изменён %s" % p.name for p in ro0 if ro0[p] != ro1[p]]
    print("ro: sha %d файлов до и после — %s" % (len(ro0), "ok" if ro0 == ro1 else "FAIL"))
    print("ИТОГ: %s" % ("ok" if not bad else "FAIL %d" % len(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
