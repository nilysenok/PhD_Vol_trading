"""RR-DATA: проверка PIT `--check-pit` (D.G3). Порча баров сессий ≥ s (×7 через бар и перестановка) не меняет ĉ, s сессий ≤ s и rv_star сессий < s;
perm_target — только закрытые сессии своего года, без переноса. Мутанты М1, М4, М5, М11 строятся ТУТ из готовых кадров и должны быть пойманы тем же детектором.
Ничего не пишет."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s17.fwd_src import Src
from models_v2.s18 import rr_data as RD

DATES = ["2016-06-15", "2019-03-12", "2021-09-08", "2023-05-17", "2025-06-10", "2026-05-20"]
PROBE = ("c_hat", "s_slow", "rv_star")


def corrupt(bars: pd.DataFrame, s, kind: str) -> pd.DataFrame:
    """Бары сессий ≥ s: «x7» — каждый второй бар целиком ×7; «perm» — перестановка баров (O, H, L, C) целиком. Каждый бар остаётся валидным."""
    b = bars.copy()
    idx = np.flatnonzero((b["begin"].dt.normalize() >= s).to_numpy())
    cols = ["open", "high", "low", "close"]
    v = b[cols].to_numpy(float)
    if kind == "x7":
        v[idx[::2]] *= 7.0
    else:
        v[idx] = v[idx][np.random.default_rng(0).permutation(len(idx))]
    b[cols] = v
    return b


def violations(base: pd.DataFrame, cor: pd.DataFrame, s) -> list:
    """Что изменилось в прошлом: ĉ, s — на сессиях ≤ s; rv_star — на сессиях < s. Плюс порча должна быть действенной (rr дня s меняется)."""
    b, c, bad = base.set_index("date"), cor.set_index("date"), []
    past, upto = b.index < s, b.index <= s
    for k in PROBE:
        m = upto if k != "rv_star" else past
        if not np.array_equal(b[k][m].to_numpy(), c[k][m].to_numpy(), equal_nan=True):
            bad.append("%s сессий %s %s изменился" % (k, "<" if k == "rv_star" else "≤", pd.Timestamp(s).date()))
    if b["rr"].loc[s] == c["rr"].loc[s]:
        bad.append("порча не подействовала на rr дня s")
    return bad


def m1(df: pd.DataFrame) -> pd.DataFrame:
    """Мутант М1: окно ĉ включает сам день (и ĉ, s строятся по нему)."""
    out, rv, rr = df.copy(), df["rv"].to_numpy(), df["rr"].to_numpy()
    ch = np.full(len(df), np.nan)
    for i in range(RD.W - 1, len(df)):
        ch[i] = rv[i - RD.W + 1:i + 1].sum() / rr[i - RD.W + 1:i + 1].sum()
    out["c_hat"], out["rv_star"] = ch, ch * rr
    return out


def m11(df: pd.DataFrame) -> pd.DataFrame:
    """Мутант М11: медленная часть s по окну, включающему t."""
    out, lr = df.copy(), np.log(df["rr"].to_numpy() / df["rv"].to_numpy())
    sm = np.full(len(df), np.nan)
    for i in range(RD.W - 1, len(df)):
        sm[i] = lr[i - RD.W + 1:i + 1].mean()
    out["s_slow"] = np.log(df["c_hat"].to_numpy()) + sm
    return out


def inv_violations(df: pd.DataFrame) -> list:
    ok = np.isfinite(df["c_hat"].to_numpy())
    return [] if (df["rv_star"][ok] == (df["c_hat"] * df["rr"])[ok]).all() else ["rv_star ≠ c_hat·rr (ĉ не применён)"]


def perm_mut(x, days, D, mode: str) -> np.ndarray:
    """Мутанты М5: «unclosed» — по всем сессиям года; «cross» — через границу года; «roll» — сдвиг np.roll вместо перестановки."""
    D = pd.Timestamp(D)
    d = days.set_index("date")
    delta = np.log(d["rv_star"] / d["rv"])
    tp, out = pd.DatetimeIndex(x["t_plus"]), x["rv"].to_numpy(float).copy()
    for y in sorted(set(tp.year)) if mode != "cross" else [0]:
        ym = (d.index.year == y) if mode != "cross" else np.ones(len(d), bool)
        k = d.index[ym & ((d.index <= D) if mode != "unclosed" else True) & np.isfinite(delta.to_numpy())]
        perm = np.roll(np.arange(len(k)), 1) if mode == "roll" else np.random.default_rng([y, int(D.strftime("%Y%m%d"))]).permutation(len(k))
        sel = np.flatnonzero((tp <= D) & ((tp.year == y) if mode != "cross" else True))
        out[sel] = out[sel] * np.exp(delta.reindex(k).to_numpy()[perm][k.get_indexer(tp[sel])])
    return out


def perm_violations(fn, x, days, D) -> list:
    """Закрытые пары получают δ только закрытых сессий своего года; незакрытые = RV; будущее и другие годы не влияют; совпадение с независимым оракулом."""
    D, bad = pd.Timestamp(D), []
    base, tp = fn(x, days, D), pd.DatetimeIndex(x["t_plus"])
    rv = x["rv"].to_numpy(float)
    if not np.array_equal(base[tp > D], rv[tp > D]):
        bad.append("незакрытые пары изменены")
    d = days.set_index("date")
    delta = np.log(d["rv_star"] / d["rv"])
    for y in sorted(set(tp.year)):
        cl = (tp.year == y) & (tp <= D)
        used, have = np.sort(np.log(base[cl] / rv[cl])), np.sort(delta[(d.index.year == y) & (d.index <= D)].to_numpy())
        if cl.any() and not np.allclose(used, have, rtol=0, atol=1e-12):
            bad.append("год %d: набор δ ≠ закрытым сессиям года" % y)
    fut = days.copy()
    fut.loc[fut["date"] > D, "rv_star"] *= 3.0
    oth = days.copy()
    oth.loc[oth["date"].dt.year == tp.year.min(), "rv_star"] *= 3.0
    cl = (tp <= D) & (tp.year > tp.year.min())
    for nm, alt in (("будущее", fut), ("другой год", oth)):
        if not np.array_equal(fn(x, alt, D)[cl], base[cl]):
            bad.append("цель закрытых пар зависит от: %s" % nm)
    return bad + _oracle(base, x, days, D)


def _oracle(base, x, days, D) -> list:
    d = days.set_index("date")
    delta, tp = np.log(d["rv_star"] / d["rv"]), pd.DatetimeIndex(x["t_plus"])
    want = x["rv"].to_numpy(float).copy()
    for y in sorted(set(tp.year)):
        k = d.index[(d.index.year == y) & (d.index <= D) & np.isfinite(delta.to_numpy())]
        perm = np.random.default_rng([y, int(D.strftime("%Y%m%d"))]).permutation(len(k))
        sel = np.flatnonzero((tp.year == y) & (tp <= D))
        want[sel] *= np.exp(delta.reindex(k).to_numpy()[perm][k.get_indexer(tp[sel])])
    return [] if np.array_equal(base, want) else ["perm_target ≠ оракул (rng([год, D]).permutation среди закрытых)"]


def check_pit() -> list:
    src = Src()
    bars, idays = src.bars("SBER", RD.LAST_SESSION), src.index_days(RD.LAST_SESSION)
    base = RD.from_bars(bars, idays)
    idx = pd.DatetimeIndex(base["date"])
    bad = inv_violations(base)
    if inv_violations(base.assign(rv_star=base["rr"])) == []:
        bad.append("М4 не поймана")
    pre = RD.rr_days(pd.Timestamp("2017-12-29"))
    if not pre.equals(base[base["date"] <= "2017-12-29"].reset_index(drop=True)):
        bad.append("обрезка cut 2017-12-29 даёт иной склад на общих сессиях")
    caught = {"М1": 0, "М11": 0}
    n = 0
    for s0 in DATES:
        s = idx[idx.searchsorted(pd.Timestamp(s0))]
        for kind in ("x7", "perm"):
            cor = RD.from_bars(corrupt(bars, s, kind), idays)
            v = violations(base, cor, s)
            bad += ["%s %s: %s" % (s.date(), kind, t) for t in v]
            caught["М1"] += bool(violations(m1(base), m1(cor), s))
            caught["М11"] += bool(violations(m11(base), m11(cor), s))
            n += 1
    bad += ["%s пойман %d из %d" % (k, c, n) for k, c in caught.items() if c != n]
    print("PIT: %d порч (6 дат × {x7, perm}); мутанты пойманы М1 %d/%d, М11 %d/%d" % (n, caught["М1"], n, caught["М11"], n))
    return bad + _check_perm(base)


def _check_perm(days) -> list:
    t = days[(days["date"] >= "2019-01-01") & (days["date"] <= "2023-12-29")]
    x = pd.DataFrame({"t_plus": t["date"].to_numpy(), "rv": t["rv"].to_numpy()})
    D = pd.Timestamp("2021-06-15")
    bad = ["perm_target: " + v for v in perm_violations(RD.perm_target, x, days, D)]
    got = {}
    for mode in ("unclosed", "cross", "roll"):
        got[mode] = bool(perm_violations(lambda x_, d_, D_, m=mode: perm_mut(x_, d_, D_, m), x, days, D))
        if not got[mode]:
            bad.append("М5 (%s) не поймана" % mode)
    print("perm_target: нарушений %d; мутанты М5 пойманы %s" % (len(bad), got))
    return bad


if __name__ == "__main__":
    import sys
    if "--check-pit" not in sys.argv[1:]:
        print(__doc__)
        sys.exit(2)
    res = check_pit()
    print("OK" if not res else "FAIL: " + "; ".join(res))
    sys.exit(1 if res else 0)
