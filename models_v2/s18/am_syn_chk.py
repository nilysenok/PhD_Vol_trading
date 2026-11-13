"""Проверки листа AM-SYN (Y.G1–Y.G4). Только чтение: входы, CSV, CHECKPOINT, ALL_TRIALS хэшируются до и после (AM-M8).
Мутации подкладываются в память на боевом пути (`am_walk.walk`), в коде режимов нет; подмены возвращаются в `finally` (класс № 43)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import ast
import hashlib
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import am_data as AD
from models_v2.s18 import am_syn as S
from models_v2.s18 import am_walk as W
from models_v2.s18 import cm_layers as CL
from models_v2.s18 import iv_syn as IS
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

ROOT, CKPT = S.ROOT, S.ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
WATCH = [S.CSV, CKPT, ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", AD.ACT_PATH, ROOT / "data/regen/harj_struct/R/rck.parquet", ROOT / "data/regen/harj_struct/CM/feat.parquet",
         ROOT / "data/regen/harj_x1/W5/w5g.parquet"] + [AD.AM_DIR / ("feat_%s.parquet" % k) for k in ("am", "amt", "amp")]
FORBIDDEN = [AD.AM_DIR / ("%s.parquet" % k) for k in ("am", "amt", "amx", "amp")]
NOT_COMPARED = {"rv", "F", "X1_R", "pi", "beta_gap", "refit_date", "refit_R"}
_pool0, _layers0, _walk0, _noise0 = RL.pool_of, CL.layers, W.walk, IS.noise


def _hashes() -> dict:
    h = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in WATCH if p.exists()}
    h.update({str(p): "СУЩЕСТВУЕТ" for p in FORBIDDEN if p.exists()})
    return h


def run(fn, name: str) -> int:
    before = _hashes()
    bad = fn()
    after = _hashes()
    if after != before:
        bad.append("входы, CSV или CHECKPOINT изменились (sha256 до ≠ после)")
    bad += ["выход прогноза %s существует (допуск до регистрации)" % p.name for p in FORBIDDEN if p.exists()]
    print("выходы и входы до и после равны: %s" % (after == before))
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


def _y(k: float = 1.0, r: int = 1, null: bool = False) -> np.ndarray:
    w = S.world()
    return np.exp(w["lnf0"] if null else S.lnF_star(S.theta_mem(k))) * S.noise_of(r)


def _all(y, kinds=W.KINDS) -> dict:
    return {k: W.walk(k, W.ctx(k, y)) for k in kinds}


def _same(a: pd.DataFrame, b: pd.DataFrame, rows, full: bool = False) -> bool:
    cols = [c for c in a.columns if c != "rv" and (full or c not in NOT_COMPARED)]     # rv — вход (Y), не прогноз
    return all(np.array_equal(a[c].to_numpy()[rows], b[c].to_numpy()[rows], equal_nan=True) for c in cols)


def check_walk() -> list:
    y, bad = _y(null=True, r=0), []
    c = W.ctx("AM", y)
    nm = len(RW.month_bounds(c))
    out = _all(y)
    print("переоценок %d" % nm)
    if nm != 106:
        bad.append("переоценок %d ≠ 106" % nm)
    for k, df in out.items():
        mo = df[df["active"]].groupby("refit_R").size()
        print("%s: активных месяцев %d, с %s; доля θ≠0 %.2f" % (k, len(mo), mo.index[0].date(), float((df[df["active"]].groupby("refit_R")[[x for x in df.columns if x.startswith(("gam_", "th_"))]].first().abs().sum(axis=1) > 0).mean())))
        if len(mo) != 75 or mo.index[0] != pd.Timestamp("2020-08-03"):
            bad.append("%s: активных месяцев %d, начало %s (ожидается 75 с 2020-08-03)" % (k, len(mo), mo.index[0].date()))
        if not np.array_equal(df["C"].to_numpy()[~df["active"].to_numpy()], df["cfg8"].to_numpy()[~df["active"].to_numpy()]):
            bad.append("%s: до включения C ≠ cfg8" % k)
        if not np.array_equal(df["n_train"].to_numpy(), out["AM"]["n_train"].to_numpy()):
            bad.append("%s: n_train ≠ S-AM (разное включение, класс № 174)" % k)
    if not (W.decide is RW.decide and W.blocks is RW.blocks):
        bad.append("decide / blocks — не объекты r_walk")
    mut = lambda G, rule: (min([l for l in RL.GRID if sum(g < 0 for g in G[l]) >= 1] or [0.0]), {l: sum(g < 0 for g in G[l]) for l in RL.GRID})    # noqa: E731
    with patched(RW, "decide", mut):
        m = W.walk("AMX", W.ctx("AMX", y))
    if _same(m, out["AMX"], slice(None)):
        bad.append("подмена r_walk.decide не меняет проход S-AMX (путь не идёт через r_walk.decide)")
    return bad


def _corrupt(y, tp, D):
    yc = y.copy()
    yc[tp > np.datetime64(D)] *= 7.3
    return yc


def _pool_plus1(arch, D, x, a):
    xd, tp = pd.DatetimeIndex(x["d"]), np.asarray(x["t_plus"], "datetime64[ns]")
    p = YA.closed_pool(tp, xd, xd[a] + pd.Timedelta(days=4))
    return p[np.argsort(tp[p], kind="stable")]


def _via_fit_month(kind, y, a) -> pd.DataFrame:
    """Мутант проверки (AM-M14): месяц считается `r_walk.fit_month` напрямую, минуя `am_walk.walk`."""
    c = W.ctx(kind, y)
    P = RL.pool_of("CK", c.D, c.x, a)
    b = dict(RW.month_bounds(c))[a]
    r = RW.fit_month(c, P, c.dp[a:b], c.x["C"].to_numpy(float)[a:b], "R")
    return pd.DataFrame({"C": r["C"], "n_train": r["n_train"]})


def check_pit() -> list:
    y, bad = _y(), []
    c0 = W.ctx("AM", y)
    tp, st = np.asarray(c0.x["t_plus"], "datetime64[ns]"), [a for a, _ in RW.month_bounds(c0)]
    ends = dict(RW.month_bounds(c0))
    base, n_calls = _all(y), [0]

    def counting(kind, c, positions=None, quiet=True):
        n_calls[0] += 1
        return _walk0(kind, c, positions, quiet)
    act = [a for a in st if base["AM"]["active"].iloc[a]]
    pick = sorted(int(a) for a in np.random.default_rng(0).choice(act[3:-3], 3, replace=False))
    with patched(W, "walk", counting):
        for a in pick:
            b, yc = ends[a], _corrupt(y, tp, c0.x["d"].iloc[a])
            print("месяц D = %s: порча Y пар с t⁺ > D" % c0.x["d"].iloc[a].date())
            for k, df in _all(yc).items():
                if not _same(df, base[k], slice(0, b)):
                    bad.append("%s %s: порча будущего меняет θ или прогноз C месяца D" % (c0.x["d"].iloc[a].date(), k))
                if not _same(df, base[k], slice(0, a + 1), full=True):
                    bad.append("%s %s: порча будущего меняет итог F до первого дня месяца D" % (c0.x["d"].iloc[a].date(), k))
    if n_calls[0] != 12:
        bad.append("проверка вызвала am_walk.walk %d раз (ожидается 12) — не боевой путь" % n_calls[0])
    a, b, yc = pick[0], ends[pick[0]], _corrupt(y, tp, c0.x["d"].iloc[pick[0]])
    n_calls[0] = 0
    with patched(W, "walk", counting):
        mm = _via_fit_month("AM", yc, a)      # мутант проверки: fit_month минуя walk — счётчик вызовов walk нулевой ⇒ детектор срабатывает
    print("мутант AM-M14 (fit_month минуя walk): вызовов walk %d (≠ 12 ⇒ ловится), строк %d" % (n_calls[0], len(mm)))
    if n_calls[0] == 12:
        bad.append("AM-M14 не ловится")
    for k in ("AM", "AMX"):
        with patched(RL, "pool_of", _pool_plus1):
            m0, m1 = _all(y, (k,))[k], _all(yc, (k,))[k]
        if _same(m0, m1, slice(0, b)):
            bad.append("AM-M6 (закрыто + 1) не ловится боевым путём у %s" % k)
    cp = W.ctx("AMP", y)     # у мутанта пул только S-AMP короче (как если бы NaN до r₀ выбрасывал пары); у честного — равен S-AM
    with patched(RL, "pool_of", lambda arch, D, x, a_: _pool0(arch, D, x, a_)[60:] if D is cp.D else _pool0(arch, D, x, a_)):
        mut = W.walk("AMP", cp, positions={a})
    if np.array_equal(mut["n_train"].to_numpy()[a:b], base["AM"]["n_train"].to_numpy()[a:b]):
        bad.append("AM-M16 (разное включение у S-AMP) не ловится по n_train")
    return bad


def check_iso() -> list:
    bad = []
    for r in (0, 1):
        z = IS.noise(np.random.default_rng(np.random.SeedSequence([20261113, 268, r])), 2198, "cal")
        if not np.array_equal(S.noise_of(r), z):
            bad.append("Z повтора %d ≠ iv_syn.noise" % r)
    calls = [0]

    def spy(rng, n, kind="cal"):
        calls[0] += 1
        return _noise0(rng, n, kind)
    with patched(IS, "noise", spy):
        S.noise_of(0)
    if calls[0] != 1:
        bad.append("noise_of не вызывает iv_syn.noise")
    y = _y(k=1.0, r=0)
    base = _all(y, ("AM", "AMX"))
    x0, gap = W.inputs()
    real = np.asarray(x0["rv"], float).copy()
    W._cache.clear()
    try:
        with patched(W, "inputs", lambda: (x0.assign(rv=np.nan), gap)):
            W._cache.clear()
            nan = _all(y, ("AM", "AMX"))
        W._cache.clear()
        for k in base:
            if not _same(nan[k], base[k], slice(None), full=True):
                bad.append("%s: замена реальной rv окна M на NaN меняет выход (синтетика читает реальную RV)" % k)
        with patched(CL, "layers", lambda x, c_v, g: _layers0(x.assign(rv=real), c_v, g)):
            mut = _all(y, ("AM",))
        if _same(mut["AM"], base["AM"], slice(None), full=True):
            bad.append("AM-M15 (слои над реальной rv) не ловится")
    finally:
        W._cache.clear()
    c = W.ctx("AM", y)
    if not (np.array_equal(c.rv, y) and np.isnan(c.D.labc).all() and np.array_equal(c.x["rv"].to_numpy(), y)):
        bad.append("ctx: rv окна M не заменена на Y или метки t⁺ не обнулены")
    for f in ("am_syn.py", "am_walk.py", "am_syn_chk.py"):
        for n in ast.walk(ast.parse((Path(__file__).parent / f).read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "ctx" and getattr(n.func.value, "id", "") == "W" and len(n.args) + len(n.keywords) < 2:
                bad.append("%s:%d: W.ctx без явной rv (чтение реальной RV)" % (f, n.lineno))
    print("Z (повторы 0, 1) = iv_syn.noise; NaN вместо реальной rv — выходы AM, AMX побитно те же; слои над реальной rv — отличаются")
    return bad


from models_v2.s18.am_syn_chk_g4 import check_syn  # noqa: E402,F401  (Y.G4 вынесена — ≤ 200 строк)


if __name__ == "__main__":
    sys.exit(run(check_syn, "--check"))
