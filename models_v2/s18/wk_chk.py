"""W3-K, допуск до расчёта (карточка `docs/otchety/harj_struct/W3/K/CARD.md`, разд. «Проверки»). Только чтение: ничего не пишет (sha архивов, реестра, склада и списка выходов до и после — в `--all`).
До регистрации на реальной RV t⁺ D_M не считаются потери, QLIKE и подгонки: на реальной цели — только вложение без подгонки (пустой пул); всё остальное — на синтетической RV = F⁰·exp(ε) (`wk_syn`) с реальными календарём, F⁰ и состоянием.
Проверки (флаг — гейт `W3/K/GATES.md`):
- `--inputs` (B2): sha256 rck, списков t⁺ и пар; 2198 пар; sha архивов (rck, rcd, W1-A1, K1) напечатаны.
- `--nest` (B3): пустой пул → все шесть рядов = S-RCK побитно (d, t_plus, rv, F) на реальных входах; z ≡ const → шесть рядов = F⁰·mean_T U (≤ 1e-12) и равны между собой; маска и неактивные месяцы — копия F⁰ побитно; нетавтологичность — на сигнале W3-K1 ≠ W3-K1d.
- `--known` (B4): гетероскедастичная нормаль: b, s восстанавливаются (≤ 0,03); h = μ + σ²/2: mean(U·e^{−h}) по децилям σ в [0,97; 1,03]; мутанты «без σ²/2», «σ вместо σ²», «σ² вместо σ²/2» нарушают это (ловятся); прямой QLIKE восстанавливает лог-линейное среднее.
- `--pit` (B5): нуль seed 1; порча RV пар с t⁺ > d*, F⁰ и z строк с d > d* не меняет прогнозы d ≤ d* побитно (шесть рядов, три d*); порча пары с t⁺ = D меняет прогноз W3-K1 (не слепо); мутант пула «закрыто + 1» отказан сторожем прохода; T ⊆ P, T ∩ маска = ∅.
- `--pitz` (B6): склад по барам ≤ cut = полному складу на сессиях ≤ cut побитно (три cut); мутант «признак сессии s + 1» ловится.
- `--same` (B7): у W3-K1, K1a, K1b, K1d в каждом месяце одни T, XT, XR (sha); параметры W3-K1b = W3-K1 побитно; K1c, K1e — свои x, те же T.
- `--syn` (B8): нуль — 5 повторов (seed 10…14), средняя цена W3-K1 к F⁰ на активных датах ≤ 0,50 %; сигнал масштаба (seed 0) — QLIKE W3-K1 < F⁰; F > 0 и конечен у всех рядов.
- `--shift` (B9): источник W3-K1e — ровно 252 сессии склада раньше, без переноса; у строк активных месяцев источник есть вне маски.
- `--cond` (B10): условие запуска L-K по входам: попарно |corr(z_k, z_l)| < 0,9, sd > 0 (основной x и x K1c), маска ≤ 22 строк (1 %).
- `--time` (B12): время прохода одного ряда (синтетика, 1 поток).
- `--scan`: `w1_guard.team_scan("K")` пуст.
- `--all`: всё, кроме `--time`; rc 0 только если всё прошло.
Запуск: python3 -W ignore -m models_v2.s18.wk_chk --all"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_w3_core as XC  # noqa: E402
from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as S  # noqa: E402
from models_v2.s18 import wk_walk as W  # noqa: E402

ROOT = WKD.ROOT
H = ROOT / "data/regen/harj_struct"
ARCH = [WFD.RCK, H / "RD/rcd.parquet", H / "W1/A/W1-A1.parquet", ROOT / XC.SRC["k1_a"], ROOT / XC.SRC["k1_n"]]
ACT0, N_ACT, MAX_MASK = np.datetime64("2020-08-03"), 75, 22
NULL_MAX, NULL_SEEDS = 0.50, (10, 11, 12, 13, 14)
_C = {}


def _D() -> dict:
    if "D" not in _C:
        _C["D"] = W.load()
    return _C["D"]


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def _act(df: pd.DataFrame) -> np.ndarray:
    return (df["active"] & ~df["masked"]).to_numpy()


def _run(D: dict, var: str, pool=None) -> pd.DataFrame:
    return W.assemble(D, var, W.walk(D, var, pool))


def snapshot() -> dict:
    fs = ARCH + [REG.CKPT, REG.TRIALS, WKD.SCR] + (sorted(p for p in W.OUT.rglob("*") if p.is_file()) if W.OUT.exists() else [])
    return {str(p): _sha(p) for p in fs}


def k_inputs() -> list:
    bad = []
    if WFD.sha_file(WFD.RCK) != WFD.RCK_SHA:
        bad.append("sha256 rck ≠ зафиксированному")
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus"])
    if WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT):
        bad.append("sha списков дат ≠ пакету")
    D = _D()
    if len(D["tp"]) != WFD.N_D or not (np.diff(D["tp"]) > np.timedelta64(0)).all():
        bad.append("не 2198 пар или t⁺ не возрастает")
    print("inputs: rck %s… t⁺ %s… пары %s…, n = %d; склад %s v %s; архивы: %s" % (WFD.RCK_SHA[:12], WFD.SHA_T[:12], WFD.SHA_DT[:12], len(D["tp"]), WKD.load()["path"],
                                                                         WKD.VERSION, {p.name: _sha(p)[:12] for p in ARCH}))
    return bad


def k_nest() -> list:
    D, bad = _D(), []
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv", "F"])
    for v in W.VARS:
        df = _run(D, v, pool=lambda a: np.array([], int))
        same = all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")) and df["F"].to_numpy().tobytes() == ref["F"].to_numpy().tobytes()
        bad += [] if same else ["%s: пустой пул — F ≠ S-RCK побитно" % v]
    print("nest: пустой пул (реальные входы, без подгонки) → F = S-RCK побитно у шести рядов: %s" % (not bad))
    Ds = S.with_rv(D, S.scale(D, 0))
    Dc = dict(Ds, Z={k: np.where(np.isfinite(z), 1.0, np.nan) for k, z in Ds["Z"].items()})
    out = {v: _run(Dc, v) for v in W.VARS}
    U = Ds["rv"] / Ds["F0"]
    worst, cp = 0.0, True
    for a, b, r in W.walk(Dc, "wk1d"):
        if not r["active"]:
            continue
        P = RL.pool_of("CK", None, Ds["x"], a)
        for v in W.VARS:
            mk = Ds["masks"][W.VARS[v]["z"]]
            exp_, ok = Ds["F0"][a:b] * np.mean(U[P[~mk[P]]]), ~mk[a:b]
            if ok.any():        # у K1e месяц 2023-04 целиком в маске
                worst = max(worst, float(np.max(np.abs(out[v]["F"].to_numpy()[a:b][ok] / exp_[ok] - 1.0))))
    for v, df in out.items():
        cp &= df["F"].to_numpy()[~_act(df)].tobytes() == Ds["F0"][~_act(df)].tobytes() and bool((df["masked"] == Ds["masks"][W.VARS[v]["z"]]).all())
    print("nest: z ≡ const → F = F⁰·mean_T U у шести рядов, max отн. %.2e (≤ 1e-12); маска и неактивные месяцы — копия F⁰ побитно: %s" % (worst, cp))
    bad += [] if worst <= 1e-12 else ["z ≡ const: ряды ≠ F⁰·mean_T U"]
    bad += [] if cp else ["маска / неактивные месяцы: не копия F⁰"]
    a1, d1 = _run(Ds, "wk1"), _run(Ds, "wk1d")
    diff = float(np.max(np.abs(np.log(a1["F"] / d1["F"]))))
    print("nest: нетавтологичность — на сигнале масштаба max |ln F(K1)/F(K1d)| = %.3f (> 0,01)" % diff)
    return bad + ([] if diff > 0.01 else ["W3-K1 ≈ W3-K1d на сигнале — проверка вложения слепа"])


def _deciles(h, U, sig) -> tuple:
    q = np.quantile(sig, np.linspace(0, 1, 11))
    g = np.clip(np.searchsorted(q, sig, side="right") - 1, 0, 9)
    r = np.array([np.mean(U[g == i] * np.exp(-h[g == i])) for i in range(10)])
    return float(r.min()), float(r.max())


def k_known() -> list:
    rng, bad, n = np.random.default_rng(0), [], 200000
    Z = rng.standard_normal((n, 3))
    X = np.hstack([np.ones((n, 1)), Z])
    bt, st = np.array([0.1, 0.2, 0.0, -0.1]), np.array([np.log(0.5), 0.25, -0.15, 0.0])
    mu, sig = X @ bt, np.exp(X @ st)
    U = np.exp(mu + sig * rng.standard_normal(n))
    b, s = M.fit_dist(X, np.log(U), lam=0.0)
    eb, es = float(np.max(np.abs(b - bt))), float(np.max(np.abs(s - st)))
    print("known: b̂ = %s (истина %s), ŝ = %s (истина %s); max |Δb| %.4f, |Δs| %.4f (≤ 0,03)" % (np.round(b, 3), bt, np.round(s, 3), np.round(st, 3), eb, es))
    bad += [] if max(eb, es) <= 0.03 else ["fit_dist не восстанавливает b, s"]
    h = M.shape("dist", (b, s), X)
    muh, sh = X @ b, np.exp(X @ s)
    muts = {"true": h, "без σ²/2": muh, "σ вместо σ²": muh + 0.5 * sh, "σ² вместо σ²/2": muh + sh ** 2}
    rng_ = {k: _deciles(v, U, sig) for k, v in muts.items()}
    print("known: mean(U·e^{−h}) по децилям σ (min, max): %s" % {k: tuple(round(x, 3) for x in v) for k, v in rng_.items()})
    bad += [] if 0.97 <= rng_["true"][0] and rng_["true"][1] <= 1.03 else ["h = μ + σ²/2 не равно ln E[U | x]"]
    bad += ["мутант «%s» не пойман" % k for k, v in rng_.items() if k != "true" and 0.97 <= v[0] and v[1] <= 1.03]
    g = M.fit_point(X, U, lam=0.0)
    gt = bt + np.array([0.0, 0.0, 0.0, 0.0])
    ln_m = np.log(np.mean(U * np.exp(-X @ g)))
    print("known: прямой QLIKE γ̂ = %s, mean(U·e^{−xγ̂}) − 1 = %.1e (FOC уровня); ln E[U|x] нелинеен по x — γ̂ ≠ %s ожидаемо" % (np.round(g, 3), np.expm1(ln_m), gt))
    bad += [] if abs(ln_m) <= 1e-8 else ["прямой QLIKE: уровень не откалиброван (FOC)"]
    U2 = np.exp(X @ bt) * rng.gamma(4.0, 0.25, n)
    g2 = M.fit_point(X, U2, lam=0.0)
    e2 = float(np.max(np.abs(g2 - bt)))
    print("known: прямой QLIKE на лог-линейном среднем (гамма-шум): γ̂ = %s, max |Δ| %.4f (≤ 0,02)" % (np.round(g2, 3), e2))
    return bad + ([] if e2 <= 0.02 else ["fit_point не восстанавливает лог-линейное среднее"])


def _cuts(D) -> list:
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    return [act[10] + 5, act[40] + 3, act[70] + 9]


def k_pit() -> list:
    D, bad = _D(), []
    Ds = S.with_rv(D, S.null(D, 1))
    base = {v: _run(Ds, v)["F"].to_numpy() for v in W.VARS}
    rng = np.random.default_rng(7)
    for i in _cuts(D):
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        fut_t, fut_d = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][fut_t] *= np.exp(rng.normal(0, 1.5, fut_t.sum()))
        C["F0"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        for z in C["Z"].values():
            z[fut_d] += rng.normal(0, 2.0, z[fut_d].shape)
        for v in W.VARS:
            f = _run(C, v)["F"].to_numpy()
            if f[: i + 1].tobytes() != base[v][: i + 1].tobytes():
                bad.append("%s: порча после %s меняет прогноз ≤ d*" % (v, pd.Timestamp(ds).date()))
        a = max(p for p in YA.month_starts(D["x"]["d"]) if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        C2 = dict(Ds, rv=Ds["rv"].copy())
        C2["rv"][j] *= 50.0
        f2 = _run(C2, "wk1")["F"].to_numpy()
        blind = f2[a: i + 1].tobytes() == base["wk1"][a: i + 1].tobytes()
        print("pit: d* = %s — шесть рядов ≤ d* побитно: %s; порча пары t⁺ = %s (в пуле месяца) меняет W3-K1: %s"
              % (pd.Timestamp(ds).date(), not any(str(pd.Timestamp(ds).date()) in b for b in bad), pd.Timestamp(D["tp"][j]).date(), not blind))
        bad += ["проверка PIT слепа при d* = %s" % pd.Timestamp(ds).date()] if blind else []
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    try:
        _run(Ds, "wk1", pool=mut)
        bad.append("мутант «закрыто + 1» не отказан")
        caught = False
    except SystemExit:
        caught = True
    ok_T = True
    for a, b, r in W.walk(Ds, "wk1"):
        P = RL.pool_of("CK", None, D["x"], a)
        ok_T &= (not r["active"]) or r["nT"] == int((~D["mask"][P]).sum())
    print("pit: мутант пула «закрыто + 1» отказан сторожем прохода: %s; |T| = |P \\ маска| во всех месяцах: %s" % (caught, ok_T))
    return bad + ([] if ok_T else ["T ≠ P без маски"])


def _eq(a, b) -> bool:
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def k_pitz() -> list:
    full, bad = WKD.load(), []
    cuts = [pd.Timestamp("2019-06-28"), pd.Timestamp("2022-03-25"), pd.Timestamp("2024-12-30")]
    for c in cuts:
        st, _ = WKD.build_cut(c)
        n = len(st["dates"])
        same = _eq(st["dates"], full["dates"][:n].to_numpy("datetime64[ns]")) and all(_eq(st[k], full[k][:n]) for k in WKD.ARR if k != "dates")
        m2, f2 = np.r_[st["z2"][1:], np.nan], np.r_[full["z2"][1:], np.nan][:n]
        caught = not _eq(m2, f2)
        print("pitz: cut %s — сессий %d, склад по барам ≤ cut = полному побитно: %s; мутант «z2 сессии s+1» пойман: %s" % (c.date(), n, same, caught))
        bad += [] if same else ["склад по барам ≤ %s ≠ полному" % c.date()]
        bad += [] if caught else ["мутант признака s+1 не пойман при cut %s" % c.date()]
    return bad


def k_same() -> list:
    D, bad = _D(), []
    Ds = S.with_rv(D, S.null(D, 2))
    parts = {v: W.walk(Ds, v) for v in W.VARS}
    for v in ("wk1a", "wk1b", "wk1d"):
        same = all(r0["sha"] == r1["sha"] for (_, _, r0), (_, _, r1) in zip(parts["wk1"], parts[v]))
        bad += [] if same else ["%s: T, XT, XR ≠ W3-K1" % v]
    pb = all(_eq(r0["p"], r1["p"]) for (_, _, r0), (_, _, r1) in zip(parts["wk1"], parts["wk1b"]))
    nT = all(r0["nT"] == r1["nT"] for (_, _, r0), (_, _, r1) in zip(parts["wk1"], parts["wk1c"]))
    ms = Ds["masks"]["shift"]
    nE = all((not r["active"]) or r["nT"] == int((~ms[RL.pool_of("CK", None, Ds["x"], a)]).sum()) for a, _, r in parts["wk1e"])
    print("same: T, XT, XR у K1a, K1b, K1d = W3-K1 во всех месяцах: %s; параметры K1b = K1 побитно: %s; |T| у K1c = W3-K1: %s; у K1e |T| = |P \\ своя маска|: %s" % (not bad, pb, nT, nE))
    return bad + ([] if pb else ["параметры W3-K1b ≠ W3-K1"]) + ([] if nT else ["|T| K1c ≠ W3-K1"]) + ([] if nE else ["|T| K1e ≠ P без маски K1e"])


def k_syn() -> list:
    D, bad = _D(), []
    cost = {v: [] for v in W.VARS}
    for sd in NULL_SEEDS:
        Ds = S.with_rv(D, S.null(D, sd))
        for v in W.VARS:
            df = _run(Ds, v)
            a = _act(df)
            F = df["F"].to_numpy()
            bad += [] if (np.isfinite(F).all() and (F > 0).all()) else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
            cost[v].append(100.0 * (S.qlike(Ds["rv"][a], F[a]) / S.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0))
    mc = {v: float(np.mean(c)) for v, c in cost.items()}
    print("syn: нуль, цена к F⁰ на активных датах, %% (среднее 5 повторов; по повторам): %s" % {v: (round(mc[v], 3), [round(x, 3) for x in c]) for v, c in cost.items()})
    bad += [] if mc["wk1"] <= NULL_MAX else ["нуль: цена W3-K1 %.3f %% > %.2f %%" % (mc["wk1"], NULL_MAX)]
    Ds = S.with_rv(D, S.scale(D, 0))
    sig = S.scale_sigma(D)
    orc = D["F0"] * np.exp((sig ** 2 - S.SIG_S ** 2) / 2.0)
    q = {}
    for v in W.VARS:
        df = _run(Ds, v)
        a, F = _act(df), df["F"].to_numpy()
        bad += [] if (np.isfinite(F).all() and (F > 0).all()) else ["%s: F не конечен или ≤ 0 (сигнал)" % v]
        q[v] = S.qlike(Ds["rv"][a], F[a])
    q0, qo = S.qlike(Ds["rv"][a], Ds["F0"][a]), S.qlike(Ds["rv"][a], orc[a])
    print("syn: сигнал масштаба (seed 0), QLIKE на активных датах: F⁰ %.5f, оракул %.5f; %s; к F⁰, %%: %s"
          % (q0, qo, {v: round(x, 5) for v, x in q.items()}, {v: round(100 * (x / q0 - 1), 3) for v, x in q.items()}))
    return bad + ([] if q["wk1"] < q0 else ["сигнал: W3-K1 не лучше F⁰"])


def k_shift() -> list:
    D, bad = _D(), []
    src, pos = D["src"], D["pos"]
    exact = bool((src == pos - W.SHIFT).all() and (src >= 0).all() and (src < pos).all())
    sd = D["sdates"]
    lag = np.array([np.searchsorted(sd, D["d"][i]) - np.searchsorted(sd, sd[src[i]]) for i in range(len(src))])
    act = D["d"] >= ACT0
    miss = act & ~np.isfinite(D["Z"]["shift"]).all(1)
    ms = D["masks"]["shift"]
    print("shift: источник = позиция − 252 сессии склада, без переноса: %s; лаг в сессиях min/max %d/%d; активных строк без сдвинутого z %d (все в маске K1e: %s); маска K1e %d строк: %s…%s"
          % (exact, lag.min(), lag.max(), miss.sum(), bool(ms[miss].all()), ms.sum(), pd.Timestamp(D["d"][ms].min()).date(), pd.Timestamp(D["d"][ms].max()).date()))
    bad += [] if exact and lag.min() == lag.max() == W.SHIFT else ["сдвиг не ровно 252 сессии или с переносом"]
    return bad + ([] if ms[miss].all() else ["строки без сдвинутого z вне маски K1e"])


def k_cond() -> list:
    D, bad = _D(), []
    ok = ~D["mask"]
    for k in ("main", "har"):
        Z = D["Z"][k][ok]
        c = np.corrcoef(Z.T)
        mc = float(np.max(np.abs(c[np.triu_indices(3, 1)])))
        sd = Z.std(0, ddof=1)
        print("cond: x %s — sd %s, попарные corr %s, max |corr| %.3f (< 0,9)" % (k, np.round(sd, 3), np.round(c[np.triu_indices(3, 1)], 3), mc))
        bad += [] if mc < 0.9 and (sd > 0).all() else ["x %s вырожден" % k]
    n = {k: int(m.sum()) for k, m in D["masks"].items()}
    print("cond: маска рядов (строк; ≤ %d): основной x %d (%s), x K1c %d, x K1e %d" % (MAX_MASK, n["main"], [str(pd.Timestamp(t).date()) for t in D["d"][D["mask"]]], n["har"], n["shift"]))
    return bad + ([] if max(n.values()) <= MAX_MASK else ["маска > 1 %"])


def k_time() -> list:
    D = _D()
    Ds = S.with_rv(D, S.null(D, 3))
    out = []
    for v in W.VARS:
        t0 = time.process_time()
        W.walk(Ds, v)
        out.append((v, time.process_time() - t0))
    print("time: CPU-секунд на проход ряда (75 активных месяцев, 1 поток): %s" % {v: round(t, 2) for v, t in out})
    return []


def k_scan() -> list:
    b = GU.team_scan("K")
    print("scan: w1_guard.team_scan(K): %s" % (b or "пусто"))
    return b


def k_act() -> list:
    D = _D()
    pos = YA.month_starts(D["x"]["d"])
    act = [D["d"][a] for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    print("act: активных месяцев %d, первый %s (ожидается %d, %s)" % (len(act), act[0], N_ACT, ACT0))
    return [] if (len(act), act[0]) == (N_ACT, ACT0) else ["включение ≠ 75 месяцев с 2020-08-03"]


CHECKS = dict(inputs=k_inputs, nest=k_nest, known=k_known, pit=k_pit, pitz=k_pitz, same=k_same, syn=k_syn, shift=k_shift, cond=k_cond, act=k_act, scan=k_scan, time=k_time)


def main(argv) -> int:
    names = [k for k in CHECKS if k != "time"] if "--all" in argv else [a[2:] for a in argv if a[2:] in CHECKS]
    if not names:
        print(__doc__)
        return 2
    before, bad = snapshot(), {}
    for k in names:
        b = CHECKS[k]()
        bad[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)))
    after = snapshot()
    ro = after == before
    print("только чтение (sha архивов, реестра, склада и выходов W3/K до и после равны): %s%s" % (ro, "" if ro else "; изменились: %s" % sorted(set(before) ^ set(after) | {k for k in before if after.get(k) != before[k]})))
    allok = ro and not any(bad.values())
    if "--all" in argv:
        print("all: %s" % ("ok" if allok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
