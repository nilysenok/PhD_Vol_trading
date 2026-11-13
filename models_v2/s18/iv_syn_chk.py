"""Проверки листа IV-SYN (Y.G1–Y.G4). Только чтение: входы, S_IV_SYN.csv и CHECKPOINT хэшируются до и после.
Мутации подкладываются в память на боевом пути (`iv_walk.walk`), в коде режимов нет; подмены возвращаются в `finally` (класс № 43)."""
from __future__ import annotations

import hashlib
import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd

from models_v2.s18 import iv_data_chk as DC
from models_v2.s18 import iv_model as M
from models_v2.s18 import iv_syn as S
from models_v2.s18 import iv_walk as W
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

DAY = np.timedelta64(1, "D")


def _hashes() -> dict:
    h = dict(DC._hashes())
    for p in (S.CSV, S.ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"):
        if p.exists():
            h[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return h


def run(fn, name: str) -> int:
    before = _hashes()
    bad = fn()
    if _hashes() != before:
        bad.append("входы, CSV или CHECKPOINT изменились (sha256 до ≠ после)")
    print("выходы и входы до и после равны: %s" % (_hashes() == before))
    for b in bad:
        print("ОШИБКА:", b)
    print("%s: %s" % (name, "ok" if not bad else "FAIL"))
    return 1 if bad else 0


@contextmanager
def patched(obj, attr, new):
    old = getattr(obj, attr)
    setattr(obj, attr, new)
    try:
        yield
    finally:
        setattr(obj, attr, old)


def _world(sd: float = 0.10, seed: int = 1) -> tuple:
    d, Phi, F0, tp = S.inputs()
    y = S.noise(np.random.default_rng(seed), len(d), "cal") / S.ustar(Phi, sd)
    return d, Phi, tp, y


def _same(a: pd.DataFrame, b: pd.DataFrame, rows) -> bool:
    return all(np.array_equal(a[c].to_numpy()[rows], b[c].to_numpy()[rows], equal_nan=True) for c in a.columns if c != "refit")


def decide_vs_rw(fn, n: int = 1000, seed: int = 5) -> int:
    """Число G из n случайных, на которых fn(G, r_loss.GRID) ≠ r_walk.decide(G, "blocks")."""
    rng, miss = np.random.default_rng(seed), 0
    for _ in range(n):
        G = {lam: list(rng.normal(0, 1, 3) * (rng.random(3) > 0.3)) for lam in RL.GRID}
        miss += fn(G, RL.GRID)[0] != RW.decide(G, "blocks")[0]
    return miss


def _mut_decide(G, lams):          # IV-M13: «1 из 3», ничья — меньший λ
    w = {lam: sum(g < 0 for g in G[lam]) for lam in lams}
    ok = [lam for lam in lams if w[lam] >= 1]
    return (min(lam for lam in ok if w[lam] == max(w[k] for k in ok)) if ok else 0.0), w


def check_walk() -> list:
    d, Phi, tp, y = _world()
    bad, out = [], {k: W.walk(y, Phi, k, d, tp) for k in W.KINDS}
    for k, df in out.items():
        m = df[df["active"]]
        mo = m.groupby("refit")["lam"].first()
        th = m.groupby("refit")[[c for c in df.columns if c.startswith("theta_")]].first().abs().sum(axis=1) > 0
        print("%s: активных месяцев %d, с %s; λ* %s; доля θ ≠ 0: %.2f; guard %d" % (k, len(mo), mo.index[0].date(), [float(x) for x in sorted(mo.unique())], th.mean(), df["guard"].sum()))
        if len(mo) != 75 or mo.index[0] != pd.Timestamp("2020-08-03"):
            bad.append("%s: активных месяцев %d, начало %s (ожидается 75 с 2020-08-03)" % (k, len(mo), mo.index[0].date()))
        if not set(mo.unique()) <= {0.0, *W.LAMS} and k != "IVF":
            bad.append("%s: λ* вне сетки" % k)
        if k not in ("IVF", "IVC") and not ((mo > 0).to_numpy() == th.to_numpy()).all():
            bad.append("%s: θ ≡ 0 ⇎ λ* = 0" % k)
        if not np.array_equal(df["lnr"].to_numpy()[~df["active"].to_numpy()], np.zeros((~df["active"]).sum())):
            bad.append("%s: до включения F ≠ F0" % k)
    z = (out["IV"]["lam"] == 0).to_numpy() & out["IV"]["active"].to_numpy()
    if not np.array_equal(out["IV"]["lnr"].to_numpy()[z], out["IVC"]["lnr"].to_numpy()[z]):
        bad.append("λ* = 0 в месяце: IV ≠ IVC побитно")
    miss = decide_vs_rw(W.decide)
    print("decide = r_walk.decide на сетке GRID: расхождений %d из 1000" % miss)
    if miss:
        bad.append("decide ≠ r_walk.decide на %d G" % miss)
    if decide_vs_rw(_mut_decide) == 0:
        bad.append("IV-M13 (1 из 3, ничья — меньший λ) не ловится")
    with patched(W, "decide", _mut_decide):
        if _same(W.walk(y, Phi, "IV", d, tp), out["IV"], slice(None)):
            bad.append("IV-M13 на боевом пути walk не меняет ряд")
    return bad


def _corrupt(y, Phi, tp, D, b):
    """Порча будущего относительно D: y пар с t⁺ > D и строки φ с позиции b (конец месяца D)."""
    yc, Pc = y.copy(), Phi.copy()
    yc[tp > np.datetime64(D)] *= 7.3
    Pc[b:] = Pc[b:] * 7.3 + 1.0
    Pc[b:, 2] = 1.0 - Phi[b:, 2]
    return yc, Pc


_prep0, _pool0, _perm0 = M.prep, W.default_pool, W.permute_pool


def _pit_mutants() -> dict:
    """IV-M2 (закрыто + 1), IV-M10 (стандартизация по всей выборке), IV-M4 (T_b ∋ V_b): (объект, атрибут, подмена)."""
    def prep_all(Phi, T):
        return _prep0(Phi, np.arange(len(Phi)))

    def blocks_tb(P, nb=3):
        return [(P[: len(P) - RW.VAL * (nb - b - 1)], P[len(P) - RW.VAL * (nb - b): len(P) - RW.VAL * (nb - b - 1)]) for b in range(nb)]
    return dict(plus1=(W, "default_pool", lambda t, dd, D: _pool0(t, dd, pd.Timestamp(D) + pd.Timedelta(days=4))), whole=(M, "prep", prep_all), tbv=(RW, "blocks", blocks_tb))


def check_pit() -> list:
    d, Phi, tp, y = _world()
    base, bad = {k: W.walk(y, Phi, k, d, tp) for k in W.KINDS}, []
    starts = [i for i in YA_starts(d) if base["IV"]["active"].iloc[i]]
    rng, muts = np.random.default_rng(W.SEED), _pit_mutants()
    for a in sorted(int(s) for s in rng.choice(starts[3:-3], 3, replace=False)):
        b = YA_starts(d)[YA_starts(d).index(a) + 1]
        yc, Pc = _corrupt(y, Phi, tp, d[a], b)
        print("месяц D = %s: порча y пар t⁺ > D и φ дней ≥ %s" % (d[a].date(), d[b].date()))
        for k in W.KINDS:
            if not _same(W.walk(yc, Pc, k, d, tp), base[k], slice(0, b)):
                bad.append("%s %s: порча будущего меняет a, θ, λ*, w или прогноз до конца месяца D" % (d[a].date(), k))
        for name, (obj, attr, new) in muts.items():
            if name == "tbv":
                continue
            with patched(obj, attr, new):
                m0, m1 = W.walk(y, Phi, "IV", d, tp), W.walk(yc, Pc, "IV", d, tp)
            if _same(m0, m1, slice(0, b)):
                bad.append("%s: мутант %s не ловится боевым путём" % (d[a].date(), name))
        Vy = RW.blocks(W.default_pool(tp, d, d[a]))[-1][1]
        yv = y.copy()
        yv[Vy] *= 7.3
        g0, g1 = base["IV"], W.walk(yv, Phi, "IV", d, tp)
        cols = [c for c in g0.columns if c.startswith("G_") and not c.endswith("_b3")]
        if not all(np.array_equal(g0[c].to_numpy()[a:b], g1[c].to_numpy()[a:b]) for c in cols) or np.array_equal(g0["G_1_b3"].to_numpy()[a:b], g1["G_1_b3"].to_numpy()[a:b]):
            bad.append("%s: порча y блока V₃ меняет θ̂ блоков 1–2 или не меняет G блока 3" % d[a].date())
    if _tbv_months(y, Phi, tp, d):
        bad.append("T_b ∋ V_b в штатном проходе")
    obj, attr, new = muts["tbv"]
    with patched(obj, attr, new):
        if not _tbv_months(y, Phi, tp, d):
            bad.append("IV-M4 (T_b ∋ V_b) не ловится боевым путём")
    return bad


def _tbv_months(y, Phi, tp, d) -> int:
    """Число месяцев, где обучение блока включает его валидацию: у честных блоков n(T_b) ≤ |P| − 126, и ровно одна подгонка (финал) на всём пуле."""
    cur, log = [0], []

    def pool(t, dd, D):
        P = _pool0(t, dd, D)
        cur[0] = len(P)
        return P

    def fit(yy, X, lam, link="inv", free_a=True, trace=None):
        log.append((cur[0], len(yy)))
        return _fit0(yy, X, lam, link, free_a)
    with patched(M, "fit", fit):
        W.walk(y, Phi, "IV", d, tp, pool_fn=pool)
    n = {}
    for c, m in log:
        n.setdefault(c, []).append(m)
    return sum(sum(m == c for m in ms) > 1 or any(m > c - RW.VAL and m < c for m in ms) for c, ms in n.items())


_fit0 = M.fit


def YA_starts(d) -> list:
    return W.YA.month_starts(d)


def check_ctl() -> list:
    d, Phi, tp, y = _world()
    bad, P0 = [], Phi.copy()
    y0 = y.copy()
    base = W.walk(y, Phi, "IVP", d, tp)
    if not (np.array_equal(y, y0) and np.array_equal(Phi, P0)):
        bad.append("walk изменил y или Phi на месте")
    if not _same(base, W.walk(y, Phi, "IVP", d, tp), slice(None)) or _same(base, W.walk(y, Phi, "IVP", d, tp, seed=1), slice(None)):
        bad.append("перестановка не воспроизводима по seed или не зависит от seed")
    st = W.YA.month_starts(d)
    nz = [a for a in st[40:100] if np.abs(base.iloc[a][[c for c in base.columns if c.startswith("theta_")]].to_numpy(float)).sum() > 0]
    for a in (nz[0], nz[-1]):          # месяцы с θ ≠ 0: только там выпуск зависит от φ
        P = W.default_pool(tp, d, d[a])
        Q = W.permute_pool(Phi, d, P, W.SEED, a)
        yr = d[P].year.to_numpy()
        if not np.array_equal(np.delete(Q, P, axis=0), np.delete(Phi, P, axis=0)):
            bad.append("%s: строки вне пула изменены" % d[a].date())
        for year in np.unique(yr):
            r = P[yr == year]
            if not np.array_equal(np.sort(Q[r], axis=0), np.sort(Phi[r], axis=0)) or np.array_equal(Q[r], Phi[r]):
                bad.append("%s: год %d — мультимножество φ не сохранено или перестановка тождественна" % (d[a].date(), year))
        b = st[st.index(a) + 1]
        days = np.arange(a, b)
        Qd = Q.copy()
        Qd[days] = Phi[days]
        wv = np.concatenate([[base["a"].iloc[a]], base.iloc[a][[c for c in base.columns if c.startswith("theta_")]].to_numpy(float)])
        f = M.prep(Qd, P)
        if not np.allclose(base["lnr"].to_numpy()[days], M.predict_lnf(wv, f(days))[0], atol=1e-12, rtol=0):
            bad.append("%s: выпуск не по реальным φ дня" % d[a].date())
        if np.allclose(M.predict_lnf(wv, f(P[: len(days)]))[0], base["lnr"].to_numpy()[days], atol=1e-12, rtol=0):
            bad.append("%s: мутант «выпуск по переставленным φ» не отличим" % d[a].date())
        print("S-IVP %s: пул %d, строки вне пула, мультимножества по годам, выпуск по реальным φ — в порядке" % (d[a].date(), len(P)))
    wide = lambda Phi_, dd, P, seed, a: _perm0(Phi_, dd, np.arange(len(Phi_)), seed, a)    # noqa: E731
    with patched(W, "permute_pool", wide):
        w1 = W.walk(y, Phi, "IVP", d, tp)
        yc, Pc = _corrupt(y, Phi, tp, d[st[40]], st[41])
        if _same(w1, W.walk(yc, Pc, "IVP", d, tp), slice(0, st[41])):
            bad.append("IV-M11 (перестановка за пределами пула) не ловится боевым путём")
    ym = y.copy()
    ym[W.default_pool(tp, d, d[st[70]])] = np.random.default_rng(3).permutation(ym[W.default_pool(tp, d, d[st[70]])])
    if _same(base, W.walk(ym, Phi, "IVP", d, tp), slice(0, st[71])):
        bad.append("IV-M7 (переставлен Y) не отличим от штатного хода")
    return bad


def check_syn() -> list:
    import json
    bad = []
    if not S.CSV.exists():
        return ["нет %s (сначала --write)" % S.CSV.name]
    df = pd.read_csv(S.CSV, dtype=str)
    v = {k: float(x) for k, x in zip(df["key"], df["value"])}
    key = json.loads((S.ROOT / "docs/otchety/harj_x1/CHECKPOINT.json").read_text(encoding="utf-8")).get(S.KEY)
    if key is None:
        return ["в CHECKPOINT нет ключа %s" % S.KEY]
    adm = S.admission(v)
    d, Phi, F0, tp = S.inputs()
    for name, sd, nk, ks in S.SCEN:
        um = float(S.ustar(Phi, sd).min())
        print("min u* %-14s %.3f (≥ 0,3: %s)" % (name, um, um >= S.UMIN_STOP))
        if abs(um - v["S.%s.umin" % name]) > 1e-9 or um < S.UMIN_STOP:
            bad.append("%s: min u* в CSV ≠ пересчёту или < 0,3" % name)
    for k in ("a", "v", "admitted", "a_vals", "v_vals"):
        if key.get(k) != adm[k]:
            bad.append("ключ %s: %s = %r ≠ выведенному из CSV %r" % (S.KEY, k, key.get(k), adm[k]))
    if key.get("csv_sha256") != hashlib.sha256(S.CSV.read_bytes()).hexdigest():
        bad.append("sha256 CSV ≠ ключу")
    print("(а) share %.3f (≥ 0,15), Δ(IV−IVC) %+.3f %%, Δ(IV−IVP) %+.3f %% → %s" % (adm["a_vals"]["share"], adm["a_vals"]["d_ivc"], adm["a_vals"]["d_ivp"], "пройден" if adm["a"] else "НЕ пройден"))
    print("(в) Δ(IV−IVC) %+.3f %%, Δ(IVP−IVC) %+.3f %% (≥ −0,15 %%) → %s" % (adm["v_vals"]["d_ivc"], adm["v_vals"]["d_ivp"], "пройден" if adm["v"] else "НЕ пройден"))
    for k, x, s in zip(df["key"], df["value"], df["status"]):
        if s.startswith("диагностика") and k.split(".")[1] in ("real", "strong", "strong_stress", "null_stress") and k.split(".")[-1] in ("share", "param_relerr", "cover90"):
            print("  [диагностика] %s = %.4g" % (k, float(x)))
    return bad


if __name__ == "__main__":
    sys.exit(run(check_syn, "--check"))
