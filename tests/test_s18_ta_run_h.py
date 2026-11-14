"""S-TA-RUN, тестировщик: стенд прогона (тестов здесь нет). Реестр, CHECKPOINT, rck и каталог выходов — копии в tmp; `ta_core.inputs` и `ta_core.series` подменены синтетикой (реальная RV, боевой rck не читаются);
`ta_run.RCK`, `RCK_SHA16`, `OUT` и `ta_reg.CKPT/check/require` указывают на копии. Боевые ALL_TRIALS.csv, CHECKPOINT.json, rck.parquet и TA/ не пишутся (фикстура `untouched` из test_s18_ta_reg_h)."""
import numpy as np
import pandas as pd

import test_s18_ta_reg_h as H
from models_v2.s18 import ta_run as RUN

G = H.G
ORIG_CHECK, ORIG_REQUIRE = G.check, G.require
CORE = RUN.CORE
KINDS = ("TA1", "TA", "TAC", "TAX", "TAP")


def make_rck(n=24) -> pd.DataFrame:
    r = np.random.default_rng(7)
    d = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(dict(d=d, t_plus=d + pd.offsets.BDay(1), rv=np.exp(r.normal(size=n)), C=np.exp(r.normal(size=n)), pi=r.uniform(0.1, 0.9, n), X1_R=np.exp(r.normal(size=n)), F=np.exp(r.normal(size=n))))


def inputs_of(rck) -> dict:
    return dict(n=len(rck), d=rck["d"].to_numpy(), t_plus=rck["t_plus"].to_numpy(), rv=rck["rv"].to_numpy(), C=rck["C"].to_numpy())


def series_of(rck, kind) -> dict:
    """TA1 = S-RCK побитно; прочие виды — другие, различимые ряды (множитель на F и π)."""
    f = 1.0 + 0.01 * KINDS.index(kind)
    n = len(rck)
    return dict(pi=rck["pi"].to_numpy() * (1.0 if kind == "TA1" else 0.9 + 0.01 * KINDS.index(kind)), X1=rck["X1_R"].to_numpy().copy(), F=rck["F"].to_numpy() * f,
                alpha=np.full((n, 2), 0.05), alpha_eff=np.full(n, 0.04), b=np.zeros(n), abar=np.full((n, 2), 1.0))


NOW = "13.11.2026 01:00:00"     # раньше реальных mtime файлов, созданных тестом (часы машины), — иначе «реестр раньше выходов» ложно красный
SYN_OK = dict(H.SYN_OK, written_at="13.11.2026 00:00:00")
SYN_NO = dict(H.SYN_NO, written_at="13.11.2026 00:00:00")


def rig(tp, mp, mod=RUN, syn=SYN_OK, registered=True):
    t, c, s, d = H.setup(tp, syn=syn)
    if registered:
        G.register(now=NOW, trials=t, ta_dir=d, ckpt=c, spec=s)
    rck, p = make_rck(), tp / "R" / "rck.parquet"
    p.parent.mkdir()
    rck.to_parquet(p, index=False)
    mp.setattr(G, "CKPT", c)
    mp.setattr(G, "check", lambda: ORIG_CHECK(t, d, c, s))
    mp.setattr(G, "require", lambda i: ORIG_REQUIRE(i, t))
    for k, v in dict(RCK=p, RCK_SHA16=H.sha(p)[:16], OUT=d).items():
        mp.setattr(mod, k, v)
    r = dict(t=t, c=c, s=s, d=d, p=p, rck=pd.read_parquet(p), calls=[], rv_reads=[])
    inp = inputs_of(r["rck"])
    mp.setattr(CORE, "inputs", lambda rv=None: r["rv_reads"].append(rv) or dict(inp))
    mp.setattr(CORE, "series", lambda kind, rv, M=None, C=None, inp=None: r["calls"].append(kind) or series_of(r["rck"], kind))
    return r
