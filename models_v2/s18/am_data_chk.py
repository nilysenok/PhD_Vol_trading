"""Проверки S-AM-DATA (`am_data`): --check (D.G1), --check-pit (D.G2), --check-shift (D.G3). Только чтение; --write пишет AM/act.parquet."""
from __future__ import annotations

import ast
import contextlib
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s17.fwd_src import LAST_SESSION, Paths, Src, limit_of
from models_v2.s18 import am_data as A

SHA_IN = {"calendar": ("6fc6fb60b8625f85", A.CAL_PATH), "SBER архив": ("b451cb48473ac15c", Paths().new_sber.parents[2] / "iss_check/bars_10m_full/SBER.parquet"),
          "SBER новые": ("d44469b4897a25c5", Paths().new_sber)}
PIT_COLS = ["v", "N", "a_raw", "a", "a_clock", "a_shift", "q22"]


def out_hash() -> str:
    return hashlib.sha256(A.ACT_PATH.read_bytes()).hexdigest() if A.ACT_PATH.exists() else "нет файла"


def same(x, y) -> bool:
    return bool(np.array_equal(np.asarray(x, float), np.asarray(y, float), equal_nan=True))


@contextlib.contextmanager
def patched(**kw):
    old = {k: getattr(A, k) for k in kw}
    for k, f in kw.items():
        setattr(A, k, f)
    try:
        yield
    finally:
        for k, f in old.items():
            setattr(A, k, f)


def ast_problems() -> list:
    tree = ast.parse(Path(A.__file__).read_text())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    strs = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    return ["RV/компоненты читаются: %s" % s for s in sorted({"build_daily"} & names) + sorted({"rv", "rv_common", "C_sessions.parquet"} & strs)]


def check() -> list:
    h0, bad = out_hash(), []
    for k, (sha, p) in SHA_IN.items():
        got = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        print("вход %-10s sha256[:16] %s" % (k, got))
        bad += [] if got == sha else ["sha входа %s: %s ≠ %s" % (k, got, sha)]
    act = A.activity()
    n, d = len(act), act.index
    r0 = d[int(np.argmax(act["a_clock"].to_numpy() != 1.0))] if (act["a_clock"] != 1.0).any() else None
    a = act["a"].dropna()
    low, high = int((act["a_raw"] < A.LO).sum()), int((act["a_raw"] > A.HI).sum())
    print("сессий %d; U1 в [0,9; 1,1]: min %.5f max %.5f (0 дней вне); v>0: %s; r0 (первая a_clock≠1) %s" % (
        n, act["u1"].min(), act["u1"].max(), bool((act["v"] > 0).all()), r0.date() if r0 is not None else None))
    print("a: %d сессий, среднее %.9f, обрезано снизу %d сверху %d; U2 дней: %d" % (len(a), a.mean(), low, high, len(A.u2_days(
        A.session_stats(Src().bars("SBER", LAST_SESSION), d)["vol"]))))
    bad += [] if n == 3124 and len(a) == 2874 else ["число сессий %d / a %d" % (n, len(a))]
    bad += [] if r0 is not None and d[A.NORM + A.SHIFT] == A.R0 else ["r0 ≠ 2016-06-03"]
    bad += [] if round(a.mean(), 3) == 0.995 and (low, high) == (65, 18) else ["среднее a / обрезка не по аудиту"]
    bad += [] if (act["v"] > 0).all() and act["u1"].between(0.9, 1.1).all() else ["v/U1"]
    bad += [] if (act["a_clock"].iloc[:A.NORM + A.SHIFT] == 1.0).all() and act["a_clock"].iloc[A.NORM + A.SHIFT:].eq(act["a"].iloc[A.NORM + A.SHIFT:]).all() else ["a_clock"]
    if A.ACT_PATH.exists():
        old = pd.read_parquet(A.ACT_PATH)
        bad += [] if same(old.to_numpy(), act.to_numpy()) and old.index.equals(act.index) else ["act.parquet ≠ пересчёт"]
    bad += ast_problems()
    h1 = out_hash()
    print("sha256 выхода до/после: %s / %s" % (h0[:16], h1[:16]))
    return bad + ([] if h0 == h1 else ["выход изменился при --check"])


def corrupt(bars: pd.DataFrame, d: pd.Timestamp, rng) -> pd.DataFrame:
    b = bars.copy()
    m = (b["begin"] > limit_of(d)).to_numpy()
    f = rng.uniform(0.3, 3.0, int(m.sum()))
    b.loc[m, "value"] = b.loc[m, "value"].to_numpy() * f
    b.loc[m, "volume"] = b.loc[m, "volume"].to_numpy() * f
    return b


def pit_diff(bars, base, d) -> list:
    rng = np.random.default_rng(int(d.strftime("%Y%m%d")))
    x = A.activity(bars=corrupt(bars, d, rng)).loc[:d]
    return [c for c in PIT_COLS if not same(x[c], base.loc[:d, c])]


def pit_run(bars, base, ds) -> dict:
    return {str(d.date()): pit_diff(bars, base, d) for d in ds}


def check_pit() -> list:
    h0, bad = out_hash(), []
    bars = Src().bars("SBER", LAST_SESSION)
    base = A.activity(bars=bars)
    rng = np.random.default_rng(0)
    ix = rng.choice(np.arange(A.NORM + A.SHIFT + 5, len(base) - 2), 5, replace=False)
    ds = [base.index[i] for i in sorted(ix)]
    res = pit_run(bars, base, ds)
    print("честный путь (порча баров после d 18:40):", {k: (v or "без отличий") for k, v in res.items()})
    bad += [] if not any(res.values()) else ["PIT нарушен честным путём: %s" % res]
    for d in ds[:2]:
        cut = A.activity(cut=d, bars=bars[bars["begin"] <= limit_of(d)])
        bad += [] if all(same(cut[c], base.loc[:d, c]) for c in A.COLS) else ["обрезка по cut ≠ префикс %s" % d.date()]
    qm = A.q22
    muts = {"AM-M1 v_{d+1} в a_d": dict(ratio=lambda v, n: np.append(v[1:], np.nan) / n),
            "AM-M2 норма по всей выборке": dict(norm=lambda v: np.full(len(v), np.nanmean(v))),
            "AM-M11 q с днём d+1": dict(q22=lambda a, s: qm(np.append(a[1:], 1.0), s)),
            "AM-M4 сдвиг −252": dict(shifted=lambda a: np.append(a[A.SHIFT:], np.ones(A.SHIFT)))}
    for name, kw in muts.items():
        with patched(**kw):
            bm = A.activity(bars=bars)
            r = pit_run(bars, bm, ds)
        caught = any(r.values())
        print("мутант %-30s ловится: %s %s" % (name, caught, sorted({c for v in r.values() for c in v})))
        bad += [] if caught else ["мутант не пойман: " + name]
    h1 = out_hash()
    return bad + ([] if h0 == h1 else ["выход изменился при --check-pit"])


def shift_problems(act: pd.DataFrame) -> list:
    a, s, i0 = act["a"].to_numpy(), act["a_shift"].to_numpy(), A.NORM + A.SHIFT
    bad = []
    bad += [] if same(s[i0:], a[i0 - A.SHIFT:len(a) - A.SHIFT]) else ["a_shift ≠ a_{r−252}"]
    bad += [] if (s[:i0] == 1.0).all() else ["a_shift ≠ 1 до r0"]
    bad += [] if same(np.sort(s[i0:]), np.sort(a[i0 - A.SHIFT:len(a) - A.SHIFT])) else ["распределение a_shift"]
    return bad


def check_shift() -> list:
    h0 = out_hash()
    bars = Src().bars("SBER", LAST_SESSION)
    act = A.activity(bars=bars)
    bad = shift_problems(act)
    i0 = A.NORM + A.SHIFT
    print("a_shift: r0 %s; n = %d; последняя строка использует a от %s; до r0 все = 1" % (act.index[i0].date(), len(act) - i0, act.index[len(act) - 1 - A.SHIFT].date()))
    for name, f in {"np.roll": lambda a: np.roll(a, A.SHIFT), "сдвиг −252": lambda a: np.append(a[A.SHIFT:], np.ones(A.SHIFT))}.items():
        with patched(shifted=f):
            r = shift_problems(A.activity(bars=bars))
        print("мутант %-10s ловится: %s %s" % (name, bool(r), r))
        bad += [] if r else ["мутант не пойман: " + name]
    h1 = out_hash()
    return bad + ([] if h0 == h1 else ["выход изменился при --check-shift"])
