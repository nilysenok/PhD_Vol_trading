"""W1-F, допуск до расчёта (`docs/otchety/harj_struct/W1/F/CARD.md` разд. 8). Только чтение: ничего не пишет (sha складов и список выходов до и после).
До регистрации на целях t⁺ D_M не считаются потери, QLIKE, λ*, G: на реальной RV — только вложение (`zero=True`, отбора нет), тождество разложения и пул.
Отбор, PIT и положительность — на боевом пути `wf_walk.walk` с реальными календарём, F⁰ и признаками и синтетической RV = F⁰·U_syn.
Проверки (ключ — флаг):
- `--inputs` K1: sha256 rck/feat, sha списков t⁺ и пар (пакет W1), 2198 пар, t⁺ возрастает.
- `--nest` K2: λ* ≡ 0 → F = S-RCK побитно (d, t_plus, rv тоже) у всех четырёх вариантов.
- `--ident` K3: min(U, c) + max(U − c, 0) = U (≤ 1e-12 отн.) при c_P каждого активного месяца; K4: пул t⁺ ≤ D, |P| = независимый пересчёт, 75 активных месяцев с 2020-08-03, T_b раньше V_b.
- `--shift` K5: источник wf1c — ровно 252 сессии раньше, без переноса; у всех строк активных месяцев источник есть.
- `--known` K6: известный ответ: гамма- и пуассоново КПП восстанавливают лог-линейное среднее; при λ = 1e8 A ≈ 1 (уровень не меняется).
- `--syn` K7: синтетика под риск: превышение зависит от z₂ (сигнал) — wf1 допущен в ≥ 1/2 активных месяцев и QLIKE wf1 < wf1a на синтетике; превышение не зависит от z (нуль) — wf1 допущен в ≤ 1/10 месяцев; F > 0 и конечен у всех вариантов.
- `--pit` K8: порча RV пар с t⁺ > d*, F⁰ и признаков после d* не меняет прогнозы d ≤ d* (побитно) у всех вариантов, три точки d*; порча пары t⁺ = d* (месяц переоценки) меняет прогноз wf1 — проверка не слепая.
- `--scan` K9: `w1_guard.team_scan("F")` пуст.
- `--all`: всё; rc 0 только если всё прошло.
Синтетика: seed 0 (сигнал), seed 1 (нуль), один повтор каждой; U_syn = Z + S, Z лог-нормальна (σ 0,5, E Z = 1 − E S, так что E U = 1), S — сумма N экспонент со средним 4, N ~ Пуассон(μ), μ = min(0,03·e^{z₂*}, 0,3) (сигнал) или постоянная того же среднего (нуль); z₂* — J/RV дня d, стандартизованная по всем датам (только генератор).
Запуск: python3 -W ignore -m models_v2.s18.wf_chk --all"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import wf_data as WD  # noqa: E402
from models_v2.s18 import wf_walk as W  # noqa: E402

ACT0, N_ACT = np.datetime64("2020-08-03"), 75
HOLE = pd.DatetimeIndex(["2023-03-30", "2023-03-31"]).append(pd.bdate_range("2023-04-03", "2023-04-28"))   # источник сдвига — сессии 2022 вне D_M
_SYN = {}


def _frames():
    x, f = WD.read_frames()
    return x, f


def _real():
    return WD.load()


def k_inputs() -> list:
    bad = []
    if (WD.sha_file(WD.RCK), WD.sha_file(WD.FEAT)) != (WD.RCK_SHA, WD.FEAT_SHA):
        bad.append("sha256 складов ≠ зафиксированных")
    x, _ = _frames()
    if WD.sha_dates(x) != (WD.SHA_T, WD.SHA_DT):
        bad.append("sha списков дат ≠ пакету")
    D = _real()
    if len(D["tp"]) != WD.N_D or not (np.diff(D["tp"]) > np.timedelta64(0)).all():
        bad.append("не 2198 пар или t⁺ не возрастает")
    print("K1 inputs: rck %s… feat %s… t⁺ %s… пары %s…, n = %d" % (WD.RCK_SHA[:12], WD.FEAT_SHA[:12], WD.SHA_T[:12], WD.SHA_DT[:12], len(D["tp"])))
    return bad


def k_nest() -> list:
    D, bad = _real(), []
    ref = pd.read_parquet(WD.RCK, columns=["d", "t_plus", "rv", "F"])
    for v in W.VARS:
        df = W.assemble(D, v, W.walk(D, v, zero=True))
        same = all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")) and df["F"].to_numpy().tobytes() == ref["F"].to_numpy().tobytes()
        print("K2 nest %s: λ* ≡ 0 → F = S-RCK побитно на %d датах: %s" % (v, len(df), same))
        bad += [] if same else ["%s: вложение не побитно" % v]
    return bad


def k_ident() -> list:
    D, bad = _real(), []
    x, U = D["x"], D["rv"] / D["F0"]
    pos = YA.month_starts(x["d"])
    act, worst = [], 0.0
    tp_ns = D["tp"]
    for a in pos:
        P = RL.pool_of("CK", None, x, a)
        indep = np.flatnonzero(tp_ns <= D["d"][a])
        if not (np.array_equal(np.sort(P), indep) and (len(P) == 0 or tp_ns[P].max() <= D["d"][a]) and (np.diff(tp_ns[P]) > np.timedelta64(0)).all()):
            bad.append("пул месяца %s ≠ пересчёту t⁺ ≤ D" % D["d"][a])
        if len(P) < RW.MIN_POOL:
            continue
        act.append(D["d"][a])
        for T, V in RW.blocks(P):
            if tp_ns[T].max() >= tp_ns[V].min() or len(V) != RW.VAL:
                bad.append("блоки месяца %s: T_b не раньше V_b" % D["d"][a])
        c = float(np.quantile(U[P], W.Q))
        s = np.minimum(U, c) + np.maximum(U - c, 0.0)
        worst = max(worst, float(np.max(np.abs(s - U) / U)))
    print("K3 ident: max |min + max − U|/U = %.3e (допуск 1e-12)" % worst)
    print("K4 pool: активных месяцев %d, первый %s (ожидается %d, %s)" % (len(act), act[0] if act else None, N_ACT, ACT0))
    bad += [] if worst <= 1e-12 else ["тождество разложения нарушено"]
    bad += [] if (len(act), act[0] if act else None) == (N_ACT, ACT0) else ["включение ≠ 75 месяцев с 2020-08-03"]
    return bad


def k_shift() -> list:
    D, bad = _real(), []
    src, pos = D["src"], D["pos"]
    ok = src >= 0
    rows = np.flatnonzero(ok)
    exact = bool((pos[src[rows]] == pos[rows] - WD.SHIFT).all() and (src[rows] < rows).all())
    pp =[RL.pool_of("CK", None, D["x"], a) for a in YA.month_starts(D["x"]["d"])]
    first_v = min(RW.blocks(P)[0][1][0] for P in pp if len(P) >= RW.MIN_POOL)
    hole = pd.DatetimeIndex(D["d"][first_v:][src[first_v:] < 0])
    cover = len(hole) == len(HOLE) and bool((hole == HOLE).all())
    print("K5 shift: строк с источником %d из %d; ровно 252 сессии, источник раньше: %s; строк без источника с %s (первая валидация): %d — %s…%s (ожидается 22 даты %s…%s, там ê = ȳ)"
          % (ok.sum(), len(src), exact, pd.Timestamp(D["d"][first_v]).date(), len(hole), hole.min().date() if len(hole) else None,
             hole.max().date() if len(hole) else None, HOLE[0].date(), HOLE[-1].date()))
    bad += [] if exact else ["сдвиг не ровно 252 сессии или с переносом"]
    return bad + ([] if cover else ["строки без сдвинутого z ≠ объявленным 22 датам"])


def k_known() -> list:
    rng, bad, n = np.random.RandomState(0), [], 20000
    Z = rng.randn(n, 3)
    tg = np.array([0.2, 0.3, 0.0, -0.2])
    t = np.exp(np.hstack([np.ones((n, 1)), Z]) @ tg) * rng.gamma(2.0, 0.5, n)
    bg = W.fit("gam", Z, t, 0.0)
    mu = np.exp(-3.0 + 0.8 * Z[:, 0])
    N = rng.poisson(mu)
    y = np.where(N > 0, rng.gamma(np.maximum(N, 1), 1.0), 0.0)
    a = W.fit("poi", Z, y / y.mean(), 0.0)
    a0 = a[0] + np.log(y.mean())
    eg, ep = np.max(np.abs(bg - tg)), max(abs(a0 + 3.0), np.max(np.abs(a[1:] - [0.8, 0.0, 0.0])))
    print("K6 known: гамма-КПП θ̂ = %s (истина %s, max |Δ| %.3f ≤ 0,05); пуассоново КПП (a0, a1..a3) = (%.3f, %s) (истина −3; 0,8 0 0; max |Δ| %.3f ≤ 0,15)"
          % (np.round(bg, 3), tg, eg, a0, np.round(a[1:], 3), ep))
    bad += [] if eg <= 0.05 else ["гамма-КПП не восстанавливает среднее"]
    bad += [] if ep <= 0.15 else ["пуассоново КПП не восстанавливает превышение"]
    D = _real()
    Dv = dict(D, rv=_syn_rv(D, 0, True))
    U = Dv["rv"] / Dv["F0"]
    T, R = np.arange(700, 1400), np.arange(1400, 1420)
    dev = {v: float(np.max(np.abs(W.mult(v, Dv, U, T, R, 1e8)[0] - 1.0))) for v in W.VARS}
    print("K6 level: при λ = 1e8 max |A − 1| = %s (≤ 1e-6)" % {k: "%.1e" % e for k, e in dev.items()})
    return bad + ["%s: A ≠ 1 без наклонов" % v for v, e in dev.items() if e > 1e-6]


def _syn_rv(D: dict, seed: int, signal: bool) -> np.ndarray:
    rng = np.random.RandomState(seed)
    z2 = (D["js"] - D["js"].mean()) / D["js"].std(ddof=1)
    mu = np.minimum(0.03 * np.exp(z2), 0.3)
    mu = mu if signal else np.full_like(mu, mu.mean())
    N = rng.poisson(mu)
    S = np.where(N > 0, rng.gamma(np.maximum(N, 1), 4.0), 0.0)
    Z = rng.lognormal(-0.125, 0.5, len(mu)) * (1.0 - 4.0 * mu.mean())     # E U = 1: F⁰ откалиброван по уровню (↺ 15.11, OTSTUPLENIYA.md п. 2)
    return D["F0"] * (Z + S)


def _syn_runs(signal: bool) -> dict:
    if signal not in _SYN:
        D = _real()
        Dv = dict(D, rv=_syn_rv(D, 0 if signal else 1, signal))
        _SYN[signal] = (Dv, {v: W.assemble(Dv, v, W.walk(Dv, v)) for v in W.VARS})
    return _SYN[signal]


def _adm(df) -> float:
    m = df[df["active"]].groupby("refit_R")["lam"].first()
    return float((m > 0).mean())


def k_syn() -> list:
    bad = []
    for signal in (True, False):
        Dv, runs = _syn_runs(signal)
        act = runs["wf1"]["active"].to_numpy()
        ql = {v: float(RL.ell(Dv["rv"][act], np.log(df["F"].to_numpy()[act])).mean()) for v, df in runs.items()}
        q0 = float(RL.ell(Dv["rv"][act], Dv["lnF0"][act]).mean())
        adm = {v: _adm(df) for v, df in runs.items()}
        fin = all(np.isfinite(df["F"]).all() and (df["F"] > 0).all() and len(df) == WD.N_D for df in runs.values())
        tag = "сигнал" if signal else "нуль"
        print("K7 syn %s: доля допущенных месяцев %s; QLIKE синтетики на активных датах %s, F⁰ %.5f; F > 0, конечен, 2198 дат: %s"
              % (tag, {k: round(a, 3) for k, a in adm.items()}, {k: round(q, 5) for k, q in ql.items()}, q0, fin))
        bad += [] if fin else ["%s: F не конечен или ≤ 0" % tag]
        if signal:
            last = runs["wf1"].iloc[-1]
            print("K7 syn сигнал: последний месяц wf1 λ* = %s, наклон превышения по z₂ q2 = %.3f (> 0)" % (last["lam"], last["q2"]))
            bad += [] if adm["wf1"] >= 0.5 else ["сигнал: wf1 допущен < 1/2 месяцев"]
            bad += [] if ql["wf1"] < ql["wf1a"] else ["сигнал: QLIKE wf1 не меньше wf1a"]
        else:
            bad += [] if adm["wf1"] <= 0.1 else ["нуль: wf1 допущен > 1/10 месяцев"]
    return bad


def _corrupt(x, f, dstar, seed, only_tp_eq=False):
    rng = np.random.RandomState(seed)
    x2, f2 = x.copy(), f.copy()
    if only_tp_eq:
        m = pd.DatetimeIndex(x2["t_plus"]) == pd.Timestamp(dstar)
        x2.loc[m, "rv"] = x2.loc[m, "rv"] * 50.0
        return x2, f2
    m = pd.DatetimeIndex(x2["t_plus"]) > pd.Timestamp(dstar)
    x2.loc[m, "rv"] = x2.loc[m, "rv"] * np.exp(rng.randn(int(m.sum())))
    m = pd.DatetimeIndex(x2["d"]) > pd.Timestamp(dstar)
    x2.loc[m, "F"] = x2.loc[m, "F"] * np.exp(0.5 * rng.randn(int(m.sum())))
    m = pd.DatetimeIndex(f2["d"]) > pd.Timestamp(dstar)
    for k in ("j", "rv", "c_m", "p_m", "u_m"):
        f2.loc[m, k] = f2.loc[m, k] * np.exp(0.3 * rng.randn(int(m.sum())))
    return x2, f2


def k_pit() -> list:
    Dv, runs = _syn_runs(True)
    x, f = _frames()
    x = x.assign(rv=Dv["rv"])
    pos = YA.month_starts(x["d"])
    lam = runs["wf1"]["lam"].to_numpy()
    adm = lambda k: next(p for p in pos[k:] if lam[p] > 0)        # noqa: E731  месяц переоценки с λ* > 0 — иначе порча пары не видна
    cuts = [adm(40), adm(80), pos[60] + 7]
    bad, moved = [], []
    for i in cuts:
        ds = Dv["d"][i]
        D2 = WD.build(*_corrupt(x, f, ds, 7))
        for v in W.VARS:
            F2 = W.assemble(D2, v, W.walk(D2, v, upto=ds))["F"].to_numpy()[: i + 1]
            same = F2.tobytes() == runs[v]["F"].to_numpy()[: i + 1].tobytes()
            bad += [] if same else ["PIT: %s меняется при порче после %s" % (v, ds)]
            print("K8 pit %s d* = %s: прогнозы d ≤ d* побитно: %s" % (v, pd.Timestamp(ds).date(), same))
        if i in pos:
            D3 = WD.build(*_corrupt(x, f, ds, 7, only_tp_eq=True))
            F3 = W.assemble(D3, "wf1", W.walk(D3, "wf1", upto=ds))["F"].to_numpy()[i]
            moved.append(F3 != runs["wf1"]["F"].to_numpy()[i])
            print("K8 pit не слепая: порча пары t⁺ = %s меняет прогноз wf1 дня d*: %s" % (pd.Timestamp(ds).date(), moved[-1]))
    return bad + ([] if moved and all(moved) else ["PIT: порча закрытой пары t⁺ = d* не меняет прогноз — проверка слепа"])


def k_scan() -> list:
    bad = GU.team_scan("F")
    print("K9 scan: нарушений %d %s" % (len(bad), bad))
    return bad


CHECKS = {"--inputs": k_inputs, "--nest": k_nest, "--ident": k_ident, "--shift": k_shift, "--known": k_known, "--syn": k_syn, "--pit": k_pit, "--scan": k_scan}


def _state() -> tuple:
    outs = sorted(str(p) for p in W.OUT.rglob("*")) if W.OUT.exists() else []
    return WD.sha_file(WD.RCK), WD.sha_file(WD.FEAT), hashlib.sha256("\n".join(outs).encode()).hexdigest()


def main(argv) -> int:
    sel = list(CHECKS) if "--all" in argv else [a for a in argv if a in CHECKS]
    if not sel:
        print(__doc__)
        return 2
    s0, t0, bad = _state(), time.time(), []
    for k in sel:
        bad += CHECKS[k]()
    s1 = _state()
    bad += [] if s0 == s1 else ["проверка изменила склады или выходы"]
    print("только чтение (sha rck, feat, список выходов W1/F до = после): %s; %.0f с" % (s0 == s1, time.time() - t0))
    print("ИТОГ: %s" % ("ok" if not bad else "FAIL %s" % bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
