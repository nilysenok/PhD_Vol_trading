"""W3-N: проверки до счёта (гейты `docs/otchety/harj_struct/W3/N/GATES.md`). Только чтение: реальная RV t⁺ D_M не читается, потерь на ней нет — путь обучения проверяется
на синтетической цели RV_syn = F0·e^{g*}·η (η лог-нормальный со средним 1, σ = 0,6; реальные бары и сохранённый S-RCK). Кэш склада не пишется (`wn_data.load(write=False)`).
Запуск: python3 -W ignore -m models_v2.s18.wn_chk --inputs | --coords | --nest | --pit | --known | --grad | --guard | --time | --all"""
from __future__ import annotations

import torch

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import r_loss as RL
from models_v2.s18 import wn_data as WD
from models_v2.s18 import wn_model as WM
from models_v2.s18 import wn_walk as WW

SIG, YEAR_CHK, YEAR_PIT = 0.6, 2024, 2021
SHA_TPLUS = "09e01f40b0b7cad96605f3df411ccba151c7ecdaceac78b8b15114ea9523b5ca"
SHA_PAIRS = "eac29f43cafc1add278b50771182b8ec95eadc3dc81f90db7a2a92db562b776d"
ARCH = [WD.RCK, WD.W1A, WD.ROOT / "data/regen/harj_struct/RD/rcd.parquet", WD.ROOT / "data/regen/harj_struct/Z/zmaps.npz",
        WD.ROOT / "data/fwd/models/X_w5.npz", WD.ROOT / "data/fwd/models/state_es.parquet"]
OWN = [WW.OUT_DIR, WD.ROOT / "docs/otchety/harj_struct/W3/N"]
_E = []


def E_() -> WW.Env:
    if not _E:
        _E.append(WW.Env(WD.load(write=False)))
    return _E[0]


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit("ОТКАЗ: " + msg)


def syn_rv(E, gstar, seed: int = 0, sig: float = SIG) -> np.ndarray:
    eps = np.random.default_rng([7, seed]).standard_normal(E.n)
    return E.F0 * np.exp(gstar) * np.exp(sig * eps - sig ** 2 / 2)


def year_ab(E, year: int = YEAR_CHK) -> tuple:
    return next((a, b) for a, b in WW.year_bounds(E) if pd.Timestamp(E.x["d"].iloc[a]).year == year)


def c_inputs() -> None:
    E = E_()
    iso = "".join(str(t)[:10] + "\n" for t in pd.DatetimeIndex(E.x["t_plus"]))
    pr = "".join("%s,%s\n" % (str(a)[:10], str(b)[:10]) for a, b in zip(pd.DatetimeIndex(E.x["d"]), pd.DatetimeIndex(E.x["t_plus"])))
    _need(hashlib.sha256(iso.encode()).hexdigest() == SHA_TPLUS and hashlib.sha256(pr.encode()).hexdigest() == SHA_PAIRS, "sha дат D_M")
    a = np.load(WD.ROOT / "data/fwd/models/X_w5.npz", allow_pickle=False)
    n = len(a["days"])
    _need((E.st["days"][:n] == a["days"]).all(), "сетка сессий ≠ архиву X_w5")
    for k in ("X", "mask", "norm_ok"):
        _need(np.array_equal(E.st[k][:n], a[k]), "окна %s ≠ архиву X_w5 на %d архивных сессиях" % (k, n))
    d0 = pd.Timestamp("2023-06-30")
    src = WD.Src()
    st_c = WD.FS.build_store(d0, src)
    xw_c, ss_c = WD.FS.build_xw5(st_c), WD.FS.build_states(d0, src, st_c)
    m = len(xw_c["days"])
    _need(all(np.array_equal(xw_c[k], E.st[k][:m]) for k in ("X", "mask", "norm_ok")), "окна при обрезке по d0 ≠ полным на сессиях ≤ d0")
    rck, x, w1a = pd.read_parquet(WD.RCK, columns=WD.RCK_COLS), WD._ctx_x(), pd.read_parquet(WD.W1A, columns=["d", "F"])
    Kc, rows = WD.known(rck, x, w1a, ss_c), np.flatnonzero(pd.DatetimeIndex(E.x["d"]) <= d0)
    _need(np.array_equal(Kc[rows], E.K[rows], equal_nan=True), "признаки X при обрезке баров по d0 ≠ полным на днях ≤ d0")
    ss_bad = WD.FS.build_states(WD.LAST_SESSION, src)
    after = pd.DatetimeIndex(ss_bad["d"]) > d0
    ss_bad.loc[after, ["e", "s", "rv_d"]] = ss_bad.loc[after, ["e", "s", "rv_d"]] * 7.0 + 1.0
    _need(np.array_equal(WD.known(rck, x, w1a, ss_bad)[rows], E.K[rows], equal_nan=True), "порча состояний после d0 меняет X дней ≤ d0")
    ss_bad.loc[pd.DatetimeIndex(ss_bad["d"]) == d0, "rv_d"] *= 7.0
    _need(not np.array_equal(WD.known(rck, x, w1a, ss_bad)[rows], E.K[rows], equal_nan=True), "проверка слепа: порча дня d0 не видна")
    print("INPUTS ok: sha дат D_M; окна = X_w5 на %d архивных сессиях; обрезка по %s: окна %d сессий и X %d дней побитно; порча после d0 не видна, в d0 — видна" % (n, d0.date(), m, len(rows)))


def c_coords() -> None:
    from models_v2.s18 import z_feat as ZF
    E, (zm, _, _) = E_(), ZF.unpack(ZF.ZMAPS)
    mx = 0.0
    for a, _ in WW.year_bounds(E):
        Y = int(pd.Timestamp(E.x["d"].iloc[a]).year)
        if Y < 2021:
            continue
        for s in WM.SEEDS:
            ref = np.asarray(zm[Y][s], float)
            rows = np.flatnonzero(np.isfinite(ref).all(1))
            w, m, _ = WD.windows(E.st, rows)
            with torch.no_grad():
                z = WM.Net(WM.artifact(Y, s)).rep(w, m).numpy()
            mx = max(mx, float(np.abs(z - ref[rows]).max()))
    _need(mx <= 1e-4, "координаты «без нового энкодера» ≠ z S-Z: max %.2e" % mx)
    print("COORDS ok: стартовые z = z̃ S-Z (zmaps), годы 2021–2026 × seeds %s, max |Δ| = %.2e" % (list(WM.SEEDS), mx))


def c_nest() -> None:
    E = E_()
    a, b = year_ab(E)
    P, days = WW.pool(E, a, 0), np.arange(a, b)
    rv = syn_rv(E, 0.0)
    w, m, _ = WD.windows(E.st, P)
    nets = [WM.fit(WM.artifact(YEAR_CHK, s), w, m, E.K[P], np.log(rv[P]) - E.lnF0[P], RL.clip_stats(rv / E.F0, P)[0], epochs=0) for s in WM.SEEDS]
    g0 = WW._g(E, "W3-N1", nets, P, days)
    _need((g0 == 0.0).all(), "w = 0 ⇒ g ≠ 0")
    parts = [(a_, b_, WW._empty(b_ - a_, 0)) for a_, b_ in WW.year_bounds(E)]
    df = WW.assemble(E, "W3-N1", rv, parts)
    _need(np.array_equal(df["F"].to_numpy(), E.F0) and all(np.array_equal(df["F_s%d" % s].to_numpy(), E.F0) for s in WM.SEEDS), "без допуска F ≠ S-RCK побитно")
    rck = pd.read_parquet(WD.RCK, columns=["d", "t_plus", "F"])
    _need(np.array_equal(df["F"].to_numpy(), rck["F"].to_numpy()) and (df["d"] == rck["d"]).all() and (df["t_plus"] == rck["t_plus"]).all(), "F/d/t⁺ ≠ rck")
    fz = WM.fit(WM.artifact(YEAR_CHK, 0), w, m, E.K[P], np.log(rv[P]) - E.lnF0[P], RL.clip_stats(rv / E.F0, P)[0], train_enc=False, epochs=5)
    _need(all(torch.equal(p, q) for p, q in zip(fz.enc.parameters(), fz.phi0)) and torch.equal(fz.A, fz.A0) and torch.equal(fz.b, fz.b0), "W3-N1a: энкодер изменился")
    print("NEST ok: w = 0 ⇒ g ≡ 0 на %d днях %d; год без допуска ⇒ F = F_s = S-RCK побитно (2198); W3-N1a: φ, A, b = артефакт побитно" % (len(days), YEAR_CHK))


def _gs(E, rid, a, b, rv) -> tuple:
    r = WW.fit_year(E, rid, a, b, rv)
    return r, r["g_s"]


def c_pit() -> None:
    """Боевой путь `fit_year` (блоки, допуск, финал, 3 seeds) на синтетике года YEAR_PIT; сильный сигнал (амплитуда 2 × 0,3, σ шума 0,3) — чтобы допуск и финальная подгонка проходились."""
    E = E_()
    a, b = year_ab(E, YEAR_PIT)
    P = WW.pool(E, a, 0)
    rv = syn_rv(E, 2.0 * _world(E, P, "new", YEAR_PIT), seed=1, sig=0.3)
    r1, g1 = _gs(E, "W3-N1", a, b, rv)
    _need(r1["active"] and r1["admit"], "год %d: нет допуска (G %s) — финальная подгонка не проверена" % (YEAR_PIT, np.round(r1["G"], 5).tolist()))
    fut = np.setdiff1d(np.arange(E.n), P)
    rv2 = rv.copy()
    rv2[fut] *= 5.0
    d1 = a + (b - a) // 2
    st2 = dict(E.st)
    st2["X"] = E.st["X"].copy()
    st2["X"][E.st["pos"][d1] + 1:] = 3.0
    r2, g2 = _gs(WW.Env(st2), "W3-N1", a, b, rv2)
    k = d1 - a + 1
    _need(r2["admit"] == r1["admit"] and np.array_equal(r1["G"], r2["G"]) and np.array_equal(g1[:, :k], g2[:, :k]), "порча целей вне пула и окон после d1 меняет g дней ≤ d1")
    _need(not np.array_equal(g1[:, k:], g2[:, k:]), "проверка слепа: порча окон после d1 не видна в днях > d1")
    orig = WW.pool
    try:
        WW.pool = lambda E_, a_, s_: np.append(orig(E_, a_, s_), orig(E_, a_ + 1, s_)[-1:])
        _, g4 = _gs(E, "W3-N1", a, b, rv2)
    finally:
        WW.pool = orig
    _need(WW.pool is orig and not np.array_equal(g1, g4), "мутант «закрыто + 1» не пойман")
    print("PIT ok: год %d (пар %d, допуск %s, G %s): порча %d целей вне пула и окон после %s — допуск, G и g дней ≤ d1 побитно, g дней > d1 меняется; «закрыто + 1» меняет g"
          % (YEAR_PIT, len(P), r1["admit"], np.round(r1["G"], 5).tolist(), len(fut), pd.Timestamp(E.x["d"].iloc[d1]).date()))


def _world(E, P, kind: str, year: int = YEAR_CHK) -> np.ndarray:
    """g* синтетики по z̃ замороженного энкодера года (seed 0), компонента 0: «new» — остаток после проекции на X (нового сверх X);
    «xz» — объяснённая X часть (известное, которое z кодирует); «old» — признак s_d (первая редакция G7; z его почти не кодирует — справочно)."""
    if kind in ("new", "xz"):
        net = WM.Net(WM.artifact(year, 0))
        w, m, _ = WD.windows(E.st, np.arange(E.n))
        wP, mP, _ = WD.windows(E.st, P)
        with torch.no_grad():
            zP, zA = net.rep(wP, mP), net.rep(w, m)
            _, r = WM.ortho(zP, E.K[P], zA, E.K, True, torch.ones(1, zP.shape[1], dtype=torch.float64))
        v = (r if kind == "new" else zA - r).numpy()[:, 0]
        v = (v - v[P].mean()) / v[P].std()
    else:
        k = E.K[:, WD.NAMES.index("s")]
        v = (k - k[P].mean()) / k[P].std()
    return 0.3 * np.tanh(v)


def _gain(E, rid, P, days, rv) -> tuple:
    g = WW._g(E, rid, WW._fits(E, rid, YEAR_CHK, P, rv), P, days).mean(0)
    q = lambda lnf: float(RL.ell(rv[days], lnf).mean())
    return 100 * (q(E.lnF0[days] + g) / q(E.lnF0[days]) - 1), g


def c_known() -> None:
    E = E_()
    a, b = year_ab(E)
    P, days = WW.pool(E, a, 0), np.arange(a, b)
    gs_new, gs_old = _world(E, P, "new"), _world(E, P, "xz")
    rv = syn_rv(E, gs_new, seed=2)
    dn, gn = _gain(E, "W3-N1", P, days, rv)
    cn = float(np.corrcoef(gn, gs_new[days])[0, 1])
    q = lambda f: float(RL.ell(rv[days], f).mean())
    orc = 100 * (q(E.lnF0[days] + gs_new[days]) / q(E.lnF0[days]) - 1)
    _need(dn < 0 and cn > 0.5, "новый сигнал не восстановлен: Δ %.3f %%, corr %.3f" % (dn, cn))
    rv = syn_rv(E, gs_old, seed=3)
    do, go = _gain(E, "W3-N1", P, days, rv)
    dd, gd = _gain(E, "W3-N1d", P, days, rv)
    co, cd = float(np.corrcoef(go, gs_old[days])[0, 1]), float(np.corrcoef(gd, gs_old[days])[0, 1])
    _need(abs(co) < 0.3 and cd > 0.5 and dd < do, "известный признак не отделён: N1 corr %.3f Δ %.3f; N1d corr %.3f Δ %.3f" % (co, do, cd, dd))
    print("KNOWN ok (синтетика %d, пар %d, дней %d): новый сигнал — Δ %.3f %% (оракул %.3f %%), corr %.3f; сигнал в объяснённой X части z — N1 corr %.3f Δ %.3f %%, N1d corr %.3f Δ %.3f %%"
          % (YEAR_CHK, len(P), len(days), dn, orc, cn, co, do, cd, dd))


def c_grad() -> None:
    E = E_()
    a, _ = year_ab(E)
    P = WW.pool(E, a, 0)[-24:]
    rv = syn_rv(E, 0.0)
    w, m, _ = WD.windows(E.st, P)
    u, kap = np.log(rv[P]) - E.lnF0[P], RL.clip_stats(rv / E.F0, P)[0]
    net = WM.Net(WM.artifact(YEAR_CHK, 0))
    with torch.no_grad():
        net.w.copy_(torch.tensor([0.3, -0.2, 0.1, 0.05], dtype=torch.float64))
        net.A.add_(0.01)
    worst = 0.0
    for p, idx in ((net.A, (3, 1)), (net.b, (2,)), (net.w, (1,)), (list(net.enc.parameters())[0], (0, 0, 0))):
        net.zero_grad()
        WM.loss_of(net, w, m, E.K[P], u, kap, True).backward()
        ga = float(p.grad[idx])
        with torch.no_grad():
            h, v0 = 1e-6, float(p[idx])
            p[idx] = v0 + h
            lp = float(WM.loss_of(net, w, m, E.K[P], u, kap, True))
            p[idx] = v0 - h
            lm = float(WM.loss_of(net, w, m, E.K[P], u, kap, True))
            p[idx] = v0
        gn = (lp - lm) / (2 * h)
        rel = abs(ga - gn) / max(1e-3, abs(gn))         # ∂L/∂b ≈ 0 по построению (свободный член проецируется) — знаменатель не меньше 1e-3
        print("  grad %s%s: autograd %.10e, численно %.10e, отн. %.2e" % (tuple(p.shape), idx, ga, gn, rel))
        worst = max(worst, rel)
    _need(worst < 1e-5, "градиент ≠ численному: %.2e" % worst)
    print("GRAD ok: max относительная разность autograd / центральная разность = %.2e (A, b, w, φ)" % worst)


def _snap() -> dict:
    out = {str(p): _sha(p) for p in ARCH}
    for d in OWN:
        for p in sorted(Path(d).rglob("*")) if Path(d).exists() else []:
            if p.is_file() and p.name != "GATES.md":
                out[str(p)] = _sha(p)
    return out


def c_guard(before: dict | None = None) -> None:
    for rid in WW.IDS:
        try:
            WW.run(rid)
        except SystemExit as e:
            _need("реестр" in str(e), "%s: отказ не по реестру: %s" % (rid, e))
        else:
            raise SystemExit("ОТКАЗ: %s посчитан до регистрации" % rid)
    now = _snap()
    if before is not None:
        _need(now == before, "файлы изменились за проверку: %s" % sorted(k for k in set(now) | set(before) if now.get(k) != before.get(k)))
    print("GUARD ok: счёт до регистрации отказан для %s; архивных и своих файлов под охраной %d%s" % (list(WW.IDS), len(now), ", без изменений" if before else ""))


def c_time() -> None:
    E = E_()
    a = WW.year_bounds(E)[-1][0]
    P = WW.pool(E, a, 0)
    rv = syn_rv(E, 0.0)
    w, m, _ = WD.windows(E.st, P)
    args = (E.K[P], np.log(rv[P]) - E.lnF0[P], RL.clip_stats(rv / E.F0, P)[0])
    t0 = time.time()
    WM.fit(WM.artifact(2026, 0), w, m, *args)
    t1 = time.time()
    WM.fit(WM.artifact(2026, 0), w, m, *args, train_enc=False)
    t2 = time.time()
    print("TIME: подгонка с энкодером на %d парах (2026) %.1f с; замороженный энкодер %.1f с; 1 поток" % (len(P), t1 - t0, t2 - t1))


CHECKS = {"--inputs": c_inputs, "--coords": c_coords, "--nest": c_nest, "--pit": c_pit, "--known": c_known, "--grad": c_grad, "--time": c_time}

if __name__ == "__main__":
    torch.set_num_threads(1)
    args = sys.argv[1:]
    if "--all" in args:
        b0 = _snap()
        for k in ("--inputs", "--coords", "--nest", "--grad", "--pit", "--known"):
            CHECKS[k]()
        c_guard(b0)
        print("ALL ok")
    elif "--guard" in args:
        c_guard(_snap())
    elif args and args[0] in CHECKS:
        CHECKS[args[0]]()
    else:
        raise SystemExit("укажите --inputs | --coords | --nest | --pit | --known | --grad | --guard | --time | --all")
