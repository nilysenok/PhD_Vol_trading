"""RR-CORE: проверки C.G1 (`--check-nest`: вложения Н1–Н3, мутант М6) и C.G2 (`--check-pit`: цель обучения / валидация по RV, PIT S-RRKp, боевой путь, мутант М3).
`--check` = обе проверки + sha256 модулей замыкания (`r_*`, `cm_*`, `rd_*`) и выходов (`R`, `RD`, `AC`, `RR`) до и после. В памяти; ничего не пишет."""
from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import rd_walk as RDW
from models_v2.s18 import rr_data as RR
from models_v2.s18 import rr_walk as RW

HERE = Path(__file__).parent
KEYS = ("lam", "w", "G", "c", "m", "theta", "C")


def quiet(f, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a)


def df_of(kind: str, target=None) -> pd.DataFrame:
    return RW.assemble(kind, quiet(RW.walk, kind, None, None, target))


def exact(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        return True
    except AssertionError:
        return False


def check_nest() -> list:
    bad, rv = [], RW.base()["x"]["rv"].to_numpy(float)
    rck, rcd = pd.read_parquet(W.R_DIR / "rck.parquet"), pd.read_parquet(RDW.RD_DIR / "rcd.parquet")
    for name, kind, ref in (("Н1", "rrk", rck), ("Н2", "rrd", rcd)):
        ok = exact(df_of(kind, rv), ref)
        print("%s: цель ≡ RV → %s побитно (check_exact): %s" % (name, "R/rck.parquet" if kind == "rrk" else "RD/rcd.parquet", ok))
        bad += ["%s: не побитно" % name] * (not ok)
    names = W.names("CK")
    for k in (0.5, 2.0):
        df = df_of("rrk", k * rv)
        same_l = np.array_equal(df["lam"].to_numpy(), rck["lam"].to_numpy(), equal_nan=True)
        dth = float(np.max(np.abs(df[names].to_numpy() - rck[names].to_numpy())))
        print("Н3: цель = %.1f·RV: λ* всех месяцев = S-RCK: %s; max |Δθ| = %.2e" % (k, same_l, dth))
        bad += ["Н3 k=%s: λ* %s, Δθ %.2e" % (k, same_l, dth)] * (not same_l or dth > 1e-9)
    caught = not exact(df_of("rrk", rv * (1.0 + 1e-7)), rck)
    print("М6 (цель ≠ RV, но близка): Н1-побитно её ловит: %s" % caught)
    return bad + ["М6 не поймана"] * (not caught)


def ctx_violations(ctx, target, Dbase) -> list:
    """ctx.rv = x.rv побитно; Data.rv = цель; ctx.x0 = цель/F(0) ≤ 1e-12; признаки Data = S-RCK побитно."""
    bad = []
    if not np.array_equal(ctx.rv, RW.base()["x"]["rv"].to_numpy(float)):
        bad.append("ctx.rv ≠ x.rv (валидация не по RV)")
    if not np.array_equal(ctx.D.rv, target):
        bad.append("Data.rv ≠ цель")
    if float(np.max(np.abs(ctx.x0 / (np.asarray(target) * np.exp(-ctx.lnf0)) - 1.0))) > 1e-12:
        bad.append("x0 ≠ цель/F(0)")
    bad += ["признак %s ≠ S-RCK" % k for k in CM.FIELDS if k != "rv" and not np.array_equal(getattr(ctx.D, k), getattr(Dbase, k))]
    return bad


def routes(src: str) -> list:
    """Путь прохода — боевой: walk -> W.walk_variant / RDW.walk / _walk_p; _walk_p -> month_p; month_p -> W.fit_month; обучающих вызовов `RL.*` в модуле нет."""
    calls = {f.name: {ast.unparse(c.func) for c in ast.walk(f) if isinstance(c, ast.Call)} for f in ast.walk(ast.parse(src)) if isinstance(f, ast.FunctionDef)}
    need = {"walk": {"W.walk_variant", "RDW.walk", "_walk_p"}, "_walk_p": {"month_p"}, "month_p": {"W.fit_month"}}
    bad = ["%s не вызывает %s" % (f, s) for f, ss in need.items() for s in sorted(ss - calls.get(f, set()))]
    return bad + ["вызов %s вне боевого пути" % c for c in sorted(set().union(*calls.values())) if c in ("RL.fit_r", "RL.loss_r", "RL.clip_stats")]


def pit_p(n_months: int = 3, seed: int = 0) -> list:
    """S-RRKp: порча целей (rv_star) сессий > D не меняет месяц D; 3 активных месяца."""
    bs, bad = RW.base(), []
    xd, ctx0 = pd.DatetimeIndex(RW.base()["x"]["d"]), RW.ctx_of("rrk")
    act = [(a, b) for a, b in W.month_bounds(ctx0) if xd[a] >= pd.Timestamp("2020-08-03") and b < len(xd)][:n_months]   # первые активные месяцы: выбор не зависит от исхода
    for a, b in act:
        days2 = bs["days"].copy()
        days2.loc[days2["date"] > xd[a], "rv_star"] *= 7.0
        r0, r2 = RW.month_p(a, b), RW.month_p(a, b, RR.perm_target(bs["x"], days2, xd[a]))
        ok = all(np.array_equal(np.asarray(r0[q]), np.asarray(r2[q]), equal_nan=True) for q in KEYS)
        print("PIT rrkp месяц D = %s: порча целей сессий > D не меняет месяц (λ*, w, G, c, m, θ, C): %s" % (xd[a].date(), ok))
        bad += ["rrkp: порча будущего изменила месяц %s" % xd[a].date()] * (not ok)
        bad += _pit_k(bs, a, b, xd)
    return bad


def _pit_k(bs, a: int, b: int, xd) -> list:
    """S-RRK: цели пар с t⁺ > D ×7 не меняют месяц D (c, m, x0, обучение берут только закрытый пул)."""
    t0 = RW.target_of("rrk")
    t2 = np.where(pd.DatetimeIndex(bs["x"]["t_plus"]) > xd[a], t0 * 7.0, t0)
    res = [W.fit_month(c, RL.pool_of("CK", c.D, c.x, a), c.dp[a:b], c.x["C"].to_numpy(float)[a:b], "R", "blocks") for c in (RW.ctx_of("rrk"), RW.ctx_of("rrk", target=t2))]
    ok = all(np.array_equal(np.asarray(res[0][q]), np.asarray(res[1][q]), equal_nan=True) for q in KEYS)
    print("PIT rrk месяц D = %s: порча целей пар t⁺ > D не меняет месяц: %s" % (xd[a].date(), ok))
    return ["rrk: порча будущих целей изменила месяц %s" % xd[a].date()] * (not ok)


def check_pit() -> list:
    bad, b = [], RW.base()
    for kind in ("rrk", "rrkl", "rrd", "rrkp"):
        D = pd.Timestamp("2021-06-01") if kind == "rrkp" else None
        ctx, tgt = RW.ctx_of(kind, D), RW.target_of(kind, D)
        v = ctx_violations(ctx, tgt, b["D"])
        print("%s: ctx.rv = x.rv побитно, Data.rv = цель, x0 = цель/F(0) ≤ 1e-12, признаки Data = S-RCK побитно: %s" % (kind, not v))
        bad += ["%s: %s" % (kind, t) for t in v]
    ctx, tgt = RW.ctx_of("rrk"), RW.target_of("rrk")
    m3, m4 = copy.copy(ctx), copy.copy(ctx)
    m3.rv = tgt
    m4.D = copy.copy(ctx.D)
    m4.D.Hc = m4.D.Hc * 1.001
    c3, c4 = bool(ctx_violations(m3, tgt, b["D"])), bool(ctx_violations(m4, tgt, b["D"]))
    print("М3 (валидация по цели): пойман %s; признаки Data изменены: пойман %s" % (c3, c4))
    bad += ["М3 не поймана"] * (not (c3 and c4))
    bad += pit_p()
    src = Path(RW.__file__).read_text()
    r, mut = routes(src), routes(src.replace("W.fit_month(", "RL.fit_r(").replace("W.walk_variant(", "RL.fit_r("))
    print("боевой путь (walk → W.walk_variant / RDW.walk / month_p → W.fit_month): нарушений %d; мутант «минует проход» пойман: %s" % (len(r), bool(mut)))
    return bad + r + ["мутант «CLI минует проход» не пойман"] * (not mut)


def sha_all() -> dict:
    root = RR.ROOT / "data/regen/harj_struct"
    files = [p for g in ("r_*.py", "cm_*.py", "rd_*.py") for p in HERE.glob(g)]
    files += [p for d in ("R", "RD", "AC", "RR") for p in (root / d).glob("*.parquet")]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def check() -> list:
    h0 = sha_all()
    bad = check_nest() + check_pit()
    h1 = sha_all()
    print("sha256 модулей r_*, cm_*, rd_* и выходов R, RD, AC, RR до/после равны: %s (%d файлов)" % (h0 == h1, len(h1)))
    return bad + ["--check изменил файлы"] * (h0 != h1)


def main(argv) -> int:
    cmds = {"--check-nest": check_nest, "--check-pit": check_pit, "--check": check}
    for k, f in cmds.items():
        if k in argv:
            bad = f()
            print("%s: %s" % (k, "ok" if not bad else "FAIL " + "; ".join(bad)))
            return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
