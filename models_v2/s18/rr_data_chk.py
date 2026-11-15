"""RR-DATA: проверки D.G1 (`--check`) и D.G2 (`--check-def`). Только читают (склад — sha до/после); временные файлы — во временном каталоге."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import rr_data as RD

# Эталон `RR_AUDIT.md` разд. 3 (расчёт 15.11 12:38, `pre.json`), 652 строки 2015-06-03…2017-12-28, 17 знаков
REF = {"RV": (0.6322739404661742, 0.22959435677327167), "RR1": (0.6590145563539103, 0.1158452680550267)}   # (ρ, ν)
CUT_PRE = pd.Timestamp("2017-12-29")


def synth_day(n=30, seed=1, day="2019-03-04", bad=False) -> pd.DataFrame:
    """Синтетические бары одного дня (n ≥ 30): произвольные O, H, L, C с валидным OHLC."""
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, 3e-3, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, 1e-3, n))
    h, l = np.maximum(o, c) * np.exp(r.uniform(0, 2e-3, n)), np.minimum(o, c) * np.exp(-r.uniform(0, 2e-3, n))
    if bad:
        h[5] = min(o[5], c[5]) * 0.99
    t = pd.Timestamp(day) + pd.Timedelta(hours=10) + pd.to_timedelta(10 * np.arange(n), unit="min")
    return pd.DataFrame({"begin": t.astype("datetime64[ms]"), "open": o, "high": h, "low": l, "close": c, "volume": 1, "value": 1.0})


def known_answer() -> list:
    b = synth_day()
    got = RD.from_bars(b).iloc[0]
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    p = np.log(h / l) ** 2 / (4 * math.log(2))
    g = np.log(o[1:] / c[:-1]) ** 2
    want = 1e4 * (p.sum() + g.sum())
    return [] if abs(got["rr"] / want - 1) <= 1e-15 * 4 else ["известный ответ RR: %r ≠ %r" % (got["rr"], want)]


def refusals() -> list:
    bad, out = [], []
    try:
        RD.from_bars(synth_day(bad=True))
        bad.append("нарушение OHLC не отвергнуто")
    except SystemExit as e:
        out.append(str(e))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "rr_days.parquet"
        days = RD.from_bars(synth_day())
        built = (days, "x")
        if not (RD.write(p, built) and not RD.write(p, built)):
            bad.append("повторный --write: должен быть без изменений")
        other = days.copy()
        other.loc[0, "rv"] *= 1.5
        try:
            RD.write(p, (other, "x"))
            bad.append("иное содержимое не отвергнуто")
        except SystemExit:
            pass
        p2 = Path(td) / "old.parquet"
        import pyarrow as pa
        import pyarrow.parquet as pq
        t = pa.Table.from_pandas(days, preserve_index=False)
        pq.write_table(t.replace_schema_metadata({**(t.schema.metadata or {}), b"v": b"rr-0"}), p2)
        try:
            RD.load(p2)
            bad.append("load не отверг версию rr-0")
        except SystemExit:
            pass
    return bad


def check() -> list:
    sha0, bad = RD.sha_file(RD.PATH), []
    df, meta = RD.load(), RD.read_meta()
    fresh, bsha = RD.build()
    if list(df.columns) != RD.COLS:
        bad.append("колонки")
    if meta.get("rule_sha256") != RD.RULE_SHA or meta.get("v") != RD.VERSION or meta.get("bars_sha256") != bsha:
        bad.append("метаданные: %r" % {k: v[:8] for k, v in meta.items()})
    try:
        pd.testing.assert_frame_equal(df, fresh, check_exact=True)
    except AssertionError as e:
        bad.append("склад ≠ пересчёт: %s" % str(e)[:120])
    ok = np.isfinite(df["c_hat"])
    if not ((df["rr"] > 0).all() and (df["rv_star"][ok] == (df["c_hat"] * df["rr"])[ok]).all()):
        bad.append("rr > 0 / rv_star = c_hat·rr")
    bad += known_answer() + refusals()
    if RD.sha_file(RD.PATH) != sha0:
        bad.append("--check изменил склад")
    print("сессий %d (%s…%s); c_hat определён с %s; code_sha256 склада %s…, текущего %s…; bars_sha256 %s…; rule %s…%s; OHLC-нарушений 0" % (
        len(df), df["date"].min().date(), df["date"].max().date(), df["date"][ok].min().date(), meta.get("code_sha256", "")[:8],
        RD.sha_file(RD.__file__)[:8], bsha[:8], RD.RULE_SHA[:8], RD.RULE_SHA[-5:]))
    return bad


def stats(lx, lm, lp):
    cxp, cxm, cmp_ = np.cov(lx, lp)[0, 1], np.cov(lx, lm)[0, 1], np.cov(lm, lp)[0, 1]
    return float(np.corrcoef(lx, lp)[0, 1]), float(1.0 - cxp * cxm / (np.var(lx, ddof=1) * cmp_))


def check_def() -> list:
    from models_v2.s16 import x1_w3_core as W3
    bad, x, days = [], W3.load(), RD.load()
    d = days.set_index("date")
    mine = d["rv"].reindex(pd.DatetimeIndex(x["t_plus"])).to_numpy(float)
    n_m = int(np.array_equal(mine, x["rv"].to_numpy(float))) * len(x)
    print("rv склада = rv окна M побитно: %d из %d t⁺" % (n_m, len(x)))
    bad += [] if n_m == len(x) else ["rv окна M"]
    k = pd.read_parquet(RD.ROOT / "data/fwd/models/k1.parquet", columns=["target_date", "rv"])
    k = k[(pd.to_datetime(k["target_date"]) >= "2017-01-01") & (pd.to_datetime(k["target_date"]) <= CUT_PRE)]
    mk = d["rv"].reindex(pd.DatetimeIndex(pd.to_datetime(k["target_date"]).dt.normalize())).to_numpy(float)
    n_k = int((mk == k["rv"].to_numpy(float)).sum())
    print("rv склада = rv K1 побитно на t⁺ 2017: %d из %d" % (n_k, len(k)))
    bad += [] if (n_k == len(k) == 252) else ["rv K1 2017"]
    return bad + _audit_2015_2017()


def _audit_2015_2017() -> list:
    t = RD.rr_days(CUT_PRE).set_index("date")
    ok = np.isfinite(t["c_hat"].to_numpy())
    pos = np.array([i for i in range(1, len(t) - 1) if t.index[i] >= pd.Timestamp("2015-01-01") and ok[i]])
    lrv = np.log(t["rv"].to_numpy())
    lm, lp = lrv[pos - 1], lrv[pos + 1]
    got = {"RV": stats(lrv[pos], lm, lp), "RR1": stats(np.log(t["rv_star"].to_numpy()[pos]), lm, lp)}
    print("2015–2017: строк %d (%s…%s); (ρ, ν) RV %.4f %.4f; RR %.4f %.4f" % (
        len(pos), t.index[pos[0]].date(), t.index[pos[-1]].date(), *got["RV"], *got["RR1"]))
    bad = [] if len(pos) == 652 else ["набор %d ≠ 652" % len(pos)]
    for k, v in REF.items():
        bad += ["%s: |Δ|=%.2e" % (k, max(abs(a - b) for a, b in zip(got[k], v)))] if max(abs(a - b) for a, b in zip(got[k], v)) > 1e-12 else []
    return bad


if __name__ == "__main__":
    import sys
    sel = [f for k, f in (("--check", check), ("--check-def", check_def)) if k in sys.argv[1:]]
    if not sel:
        print(__doc__)
        sys.exit(2)
    res = sel[0]()
    print("OK" if not res else "FAIL: " + "; ".join(res))
    sys.exit(1 if res else 0)
