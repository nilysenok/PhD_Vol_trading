"""W1-A: проверки до расчёта (карточка, разд. «Проверки до счёта», «Условие запуска»). Только чтение: ничего не пишет; λ*, G, QLIKE на целях не печатает.
`--all` = def, syn, perm, pit, nest, walkpit, la, ro (и sha архивных рядов до/после). Склад — `wa_data.load()` (до регистрации — scratchpad).
- def: Σ 1e4·r² = RV побитно (`bars_table`), d, t_plus пар окна M ⊂ склада, профиль m > 0 и конечен, Σ m дня = K.
- syn: известный ответ — синтетика из фильтра (ML восстанавливает θ); κ = 0 ⇒ κ̂ < 0,01; префиксная инвариантность (фильтр по первым n сессиям = первые n состояний, детектор утечки); corr(L(θ̂), L(θ)) > 0,99.
- perm: L^stat по переставленным барам = L^stat (≤ 1e-12 отн.), набор a дня тот же.
- pit: порча баров после d0 (боевой путь prepare/build) не меняет признаки сессий ≤ d0 побитно; мутация «θ^Y по всему складу» ловится.
- nest: ỹ ≡ 0 ⇒ C прохода = C S-RCK побитно на месяцах `NEST_M` (`--nest-full` — все месяцы, сборка, F = F S-RCK побитно).
- walkpit: порча RV пар с t⁺ > D и признака дней > D не меняет C месяца D (признак — синтетический шум, не механизм); мутация «пул месяца D+1» ловится; C > 0 и конечен.
- la: условие L-A (без целей) — печать corr и вердикт; ro: sha файлов W1/A (данные и документы) до и после.
Запуск: python3 -W ignore -m models_v2.s18.wa_chk --all | --nest-full | --la"""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)

import copy
import hashlib
import sys

import numpy as np
import pandas as pd

from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import r_walk_ctx as RC
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import wa_data as WD
from models_v2.s18 import wa_filt as WF
from models_v2.s18 import wa_walk as WW

ROOT = WD.ROOT
ARCH = [ROOT / "data/regen/harj_struct/R/rck.parquet", ROOT / "data/regen/harj_struct/RD/rcd.parquet", ROOT / "data/regen/harj_x1/W5/w5g.parquet",
        ROOT / "data/regen/harj_deep/E1/x1.parquet", REG.CKPT, REG.TRIALS]
D0 = pd.Timestamp("2023-06-15")
NEST_M, PIT_M = ("2020-08-03", "2022-05-04", "2026-10-01"), ("2021-03-01", "2024-09-02")
_C: dict = {}


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "-"


def tree_sha(*dirs) -> dict:
    return {str(p): _sha(p) for d in dirs if d.exists() for p in sorted(d.rglob("*")) if p.is_file()}


def base() -> dict:
    if not _C:
        st, md = WD.load()
        ctx = RC.make_ctx("CK")
        _C.update(st=st, md=md, ctx=ctx, F=WW.feats(st, ctx.x), rck=pd.read_parquet(WW.RCK))
    return _C


def _pos(ctx, dates) -> list:
    starts = [a for a, _ in RW.month_bounds(ctx)]
    xd = pd.DatetimeIndex(ctx.x["d"])
    return [a for a in starts if str(xd[a].date()) in dates]


def c_def() -> list:
    b, bad = base(), []
    src = Src()
    bars = src.bars("SBER", LAST_SESSION)
    p = WD.prepare(bars, src.index_days(LAST_SESSION))      # внутри: Σ 1e4·r² = RV побитно, иначе SystemExit
    m = np.exp(p["lm"])
    sm = np.add.reduceat(m, p["start"][:-1])
    bad += [] if np.isfinite(m).all() and (m > 0).all() else ["профиль m не конечен / ≤ 0"]
    bad += [] if np.allclose(sm, p["K"], rtol=1e-12, atol=0) else ["Σ m дня ≠ K (макс. %.2e)" % np.max(np.abs(sm - p["K"]))]
    bad += [] if np.array_equal(p["rv"], b["st"]["rv"].to_numpy(float)) else ["RV склада ≠ RV build_daily"]
    print("def: сессий %d, баров %d, баров по правилу профиля %d" % (len(p["K"]), p["start"][-1], int(p["n_flat"].sum())))
    _C["prep"] = p
    return bad


def _sim(th, S: int, K: int, seed: int) -> tuple:
    om, ph, ka, nu, phn = th
    g, lam, a = np.random.default_rng(seed), om, np.empty(S * K)
    for s in range(S):
        lam = om if s == 0 else om + phn * (lam - om)
        for k in range(K):
            e = g.standard_t(nu) * np.sqrt((nu - 2.0) / nu)
            a[s * K + k] = np.exp(lam) * e * e
            x = a[s * K + k] * np.exp(-lam)
            lam = om + ph * (lam - om) + ka * ((nu + 1.0) * x / (nu - 2.0 + x) - 1.0)
    start = np.arange(S + 1, dtype=np.int64) * K
    return a, np.zeros(S * K), start, np.r_[True, np.zeros(S - 1, bool)]


def c_syn() -> list:
    bad, th = [], (-3.2, 0.99, 0.06, 5.0, 0.85)
    a, lm, st, rs = _sim(th, 1500, 52, 7)
    est, _ = WF.fit(a, lm, st, rs, 1500)
    tol = (0.15, 0.004, 0.015, 0.8, 0.08)
    bad += [] if all(abs(e - t) < d for e, t, d in zip(est, th, tol)) else ["syn: θ̂ %s ≠ θ %s" % (np.round(est, 4).tolist(), th)]
    a0, _, _, _ = _sim((-3.2, 0.0, 0.0, 5.0, 0.0), 1500, 52, 8)
    e0, _ = WF.fit(a0, lm, st, rs, 1500)
    bad += [] if e0[2] < 0.01 else ["syn: при κ = 0 κ̂ = %.4f ≥ 0,01" % e0[2]]
    L = WF.filt(est, a, lm, st, rs)[1]
    Lp = WF.filt(est, a[: st[700]], lm[: st[700]], st[:701], rs[:700])[1]
    bad += [] if np.array_equal(L[:700], Lp) else ["syn: префиксная инвариантность нарушена"]
    true = WF.filt(th, a, lm, st, rs)[1]     # модель наблюдаемо-управляемая: при истинном θ фильтр = истинное состояние закрытия
    c_f = float(np.corrcoef(L, true)[0, 1])
    bad += [] if c_f > 0.99 else ["syn: corr(фильтр при θ̂, истина) %.4f ≤ 0,99" % c_f]
    print("syn: θ̂ %s (θ %s); κ̂(κ=0) %.4f; corr(L(θ̂), L(θ)) %.5f; префикс 700 сессий — побитно" % (np.round(est, 4).tolist(), th, e0[2], c_f))
    return bad


def c_perm() -> list:
    b, p = base(), _C["prep"]
    bad = []
    for Y in (2018, 2026):
        nu = b["md"]["theta"][str(Y)]["dyn"][3]
        s0, s1 = WF.static_root(p["a"], p["start"], nu), WF.static_root(p["pa"], p["start"], nu)
        rel = np.nanmax(np.abs(s1 - s0) / np.abs(s0))
        bad += [] if rel <= 1e-12 and np.array_equal(np.isnan(s0), np.isnan(s1)) else ["perm %d: L^stat(perm) ≠ L^stat, макс. %.2e" % (Y, rel)]
        bad += [] if np.array_equal(s0, b["st"]["stat_%d" % Y].to_numpy(float), equal_nan=True) else ["perm %d: L^stat ≠ склад" % Y]
    same = all(np.array_equal(np.sort(p["a"][p["start"][s]:p["start"][s + 1]]), np.sort(p["pa"][p["start"][s]:p["start"][s + 1]])) for s in range(len(p["K"])))
    return bad + ([] if same else ["perm: набор a дня изменён"])


def _corrupt(bars: pd.DataFrame, d0) -> pd.DataFrame:
    b = bars.copy()
    late = b["begin"] > d0 + pd.Timedelta(hours=18, minutes=40)
    f = np.exp(np.random.default_rng(3).normal(0, 0.02, int(late.sum())))
    for c in ("open", "high", "low", "close"):
        b.loc[late, c] = b.loc[late, c].to_numpy(float) * f
    b.loc[late, "high"] = b.loc[late, ["open", "high", "low", "close"]].max(axis=1)
    b.loc[late, "low"] = b.loc[late, ["open", "high", "low", "close"]].min(axis=1)
    return b


def c_pit() -> list:
    b, bad = base(), []
    src = Src()
    bars = src.bars("SBER", LAST_SESSION)
    p = WD.prepare(_corrupt(bars, D0), src.index_days(LAST_SESSION))
    df, _ = WD.build(p, years=(D0.year,))
    st, n = b["st"], int((b["st"]["date"] <= D0).sum())
    for k in ("LG", "s_ya", "n_flat") + tuple("%s_%d" % (v, D0.year) for v in WD.KINDS):
        if not np.array_equal(df[k].to_numpy()[:n], st[k].to_numpy()[:n], equal_nan=True):
            bad.append("pit: %s сессий ≤ %s изменился от порчи баров после" % (k, D0.date()))
    th, _ = WF.fit(p["a"], p["lm"], p["start"], p["reset"], len(p["K"]))           # мутация: θ по всему складу (с будущим)
    mut = WF.filt(th, p["a"], p["lm"], p["start"], p["reset"])[1][:n]
    bad += [] if not np.array_equal(mut, st["dyn_%d" % D0.year].to_numpy()[:n]) else ["pit: мутация «θ по всему складу» не ловится"]
    print("pit: порча баров после %s, сессий ≤ d0 %d, колонок проверено %d" % (D0.date(), n, 6))
    return bad


def c_nest(full: bool = False) -> list:
    b = base()
    ctx, rck = b["ctx"], b["rck"]
    ref = rck["C"].to_numpy(float)
    pos = None if full else _pos(ctx, NEST_M)
    parts = WW.walk(ctx, b["F"], "dyn", ref, positions=pos, zero=True, quiet=True)
    bad = [] if (full or len(parts) == len(NEST_M)) else ["nest: найдено месяцев %d" % len(parts)]
    for a, e, r in parts:
        if not np.array_equal(r["C"], ref[a:e]):
            bad.append("nest: месяц %s C ≠ S-RCK (макс. отн. %.2e)" % (ctx.x["d"].iloc[a].date(), np.max(np.abs(r["C"] / ref[a:e] - 1))))
    if full:
        df = WW.assemble(ctx, parts)
        for k in ("d", "t_plus", "rv", "C", "F"):
            if not np.array_equal(df[k].to_numpy(), rck[k].to_numpy()):
                bad.append("nest-full: колонка %s ≠ rck.parquet побитно" % k)
    print("nest: месяцев %d, ỹ ≡ 0" % len(parts))
    return bad


def _ctx_cut(ctx, D) -> object:
    late = pd.DatetimeIndex(ctx.x["t_plus"]) > D
    Dat = copy.copy(ctx.D)
    Dat.rv = np.where(late, ctx.D.rv * np.exp(np.random.default_rng(5).normal(0, 1, len(late))), ctx.D.rv)
    return RC.Ctx("CK", Dat, ctx.lv, ctx.x, ctx.gap)


def c_walkpit() -> list:
    b, bad = base(), []
    ctx, ref = b["ctx"], b["rck"]["C"].to_numpy(float)
    xd, n = pd.DatetimeIndex(ctx.x["d"]), len(ctx.x)
    bounds = dict(RW.month_bounds(ctx))
    y = np.random.default_rng(11).normal(0, 1, n)
    ok = np.ones(n, bool)
    for a in _pos(ctx, PIT_M):
        e, D = bounds[a], xd[a]
        P = RL.pool_of("CK", ctx.D, ctx.x, a)
        r0 = WW.fit_month(ctx, y, ok, P, ctx.dp[a:e], ctx.x["C"].to_numpy(float)[a:e], ref[a:e])
        yc = np.where(np.arange(n) >= e, y + 5.0, y)      # признак дней после месяца (дни месяца — законный вход своего прогноза)
        c2 = _ctx_cut(ctx, D)
        r1 = WW.fit_month(c2, yc, ok, RL.pool_of("CK", c2.D, c2.x, a), ctx.dp[a:e], ctx.x["C"].to_numpy(float)[a:e], ref[a:e])
        bad += [] if np.array_equal(r0["C"], r1["C"]) else ["walkpit %s: C изменился от порчи будущего" % D.date()]
        bad += [] if np.isfinite(r0["C"]).all() and (r0["C"] > 0).all() else ["walkpit %s: C не конечен или ≤ 0" % D.date()]
        Pm = RL.pool_of("CK", ctx.D, ctx.x, e)                                     # мутация: пул месяца D+1 («закрыто + 1» и дальше)
        m0 = WW.fit_month(ctx, y, ok, Pm, ctx.dp[a:e], ctx.x["C"].to_numpy(float)[a:e], ref[a:e])
        m1 = WW.fit_month(c2, yc, ok, Pm, ctx.dp[a:e], ctx.x["C"].to_numpy(float)[a:e], ref[a:e])
        bad += [] if not np.array_equal(m0["C"], m1["C"]) else ["walkpit %s: мутация «пул D+1» не ловится" % D.date()]
        print("walkpit %s: пул %d, активен %s; мутация ловится %s" % (D.date(), len(P), r0["active"], not np.array_equal(m0["C"], m1["C"])))
    return bad


def c_la() -> list:
    b = base()
    ctx, F = b["ctx"], b["F"]
    xd, n = pd.DatetimeIndex(ctx.x["d"]), len(ctx.x)
    yd, ys = np.full(n, np.nan), np.full(n, np.nan)
    for a, e in RW.month_bounds(ctx):
        Y = xd[a].year
        yd[a:e], ys[a:e] = F[Y]["dyn"][a:e], F[Y]["stat"][a:e]
    pos = pd.DatetimeIndex(b["st"]["date"]).get_indexer(xd)
    s = b["st"]["s_ya"].to_numpy(float)[pos]
    ok = np.isfinite(yd) & np.isfinite(ys)
    c1 = float(np.corrcoef(yd[ok], ys[ok])[0, 1])
    c2 = float(np.corrcoef(yd[ok] - ys[ok], s[ok])[0, 1])
    v = c1 < 0.95 and abs(c2) < 0.9
    print("L-A: дней %d; corr(y^dyn, y^stat) = %.4f (< 0,95); corr(y^dyn − y^stat, s_d) = %.4f (|·| < 0,9) -> условие %s" % (int(ok.sum()), c1, c2, "ИСТИННО" if v else "ЛОЖНО"))
    return []


def main(argv) -> int:
    arch0 = {str(p): _sha(p) for p in ARCH}
    own = (ROOT / "data/regen/harj_struct/W1/A", ROOT / "docs/otchety/harj_struct/W1/A")
    t0 = tree_sha(*own)
    if "--nest-full" in argv:
        steps = [("nest-full", lambda: c_nest(True))]
    elif "--la" in argv:
        steps = [("la", c_la)]
    elif "--all" in argv:
        steps = [("def", c_def), ("syn", c_syn), ("perm", c_perm), ("pit", c_pit), ("nest", c_nest), ("walkpit", c_walkpit), ("la", c_la)]
    else:
        raise SystemExit("укажите --all, --nest-full или --la")
    bad = []
    for name, f in steps:
        b = f()
        print("%s: %s" % (name, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
        bad += b
    bad += [] if {str(p): _sha(p) for p in ARCH} == arch0 else ["ro: архивные ряды / реестр изменились"]
    bad += [] if tree_sha(*own) == t0 else ["ro: проверка изменила файлы W1/A"]
    print("wa_chk: %s" % ("ok" if not bad else "FAIL %d: %s" % (len(bad), "; ".join(bad))))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
