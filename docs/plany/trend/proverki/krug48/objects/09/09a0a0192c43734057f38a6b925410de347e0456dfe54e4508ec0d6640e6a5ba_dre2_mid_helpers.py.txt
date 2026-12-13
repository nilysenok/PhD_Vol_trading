"""E5T / лист E4a: общие данные и прогон «кадр выпуска из архива» для `tests/test_dre2_mid*.py` (сохранённые ряды, только чтение; тестов здесь нет)."""
import functools
import warnings

import numpy as np
import pandas as pd

import dre2_helpers  # noqa: F401  (torch первым, № 152)
from models_v2.s16 import x1_w3_core as XC
from models_v2.s16 import x1_w5_gap_cal as CAL
from models_v2.s16 import x1_ya_walk as YA
from models_v2.s19 import dre2_frame as FR
from models_v2.s19 import dre2_mid as M

warnings.filterwarnings("ignore")
PARAM = ["lam", "w_1e-1", "w_1e-2", "w_1e-3", "c", "m", "n_train", "active"] + list(M.CM.NAMES["CK"])


@functools.lru_cache(None)
def data():
    X = XC.load()
    return dict(X=X, PIT=CAL.load_calendar(), CANON=CAL.canonical_saturdays(), FEAT=pd.read_parquet(M.REF["feat"]), STATE=pd.read_parquet(M.REF["state"]),
                RCK=pd.read_parquet(M.REF["rck"]), W1A1=pd.read_parquet(M.REF["wa1"]), STARTS=YA.month_starts(X["d"]))


def month_start(ym):
    D = data()
    return next(p for p in D["STARTS"] if D["X"]["d"][p] >= pd.Timestamp(ym + "-01"))


def issue_nodes(n):
    """nodes архива с d до d[n-1]; строка d[n-1] — выпуск (rv = NaN), `arch_end_d` = d[n-2]."""
    X, nd = data()["X"], FR.arch_nodes()
    dl = X["d"][n - 1]
    x1, k23, k1 = nd.x1.iloc[:n].copy(), nd.k23[pd.to_datetime(nd.k23["date"]) <= dl].copy(), nd.k1[pd.to_datetime(nd.k1["d"]) <= dl].copy()
    for df, dc in ((x1, "d"), (k23, "date"), (k1, "d")):
        df.loc[pd.to_datetime(df[dc]) == dl, "rv"] = np.nan
    return type(nd)(x1=x1, k23=k23, k1=k1, t_plus_exp=None), X["d"][n - 2]


def run_issue(n, stub, frame_m=FR.frame_m, mid=M):
    """Кадр выпуска (строка n-1, rv := stub) через `frame_m(nodes)` -> w5, rck, wa1 месяца строки выпуска. Месяц: позиция a — старт месяца, в который попадает строка n-1."""
    D = data()
    nd, end = issue_nodes(n)
    x, issue = frame_m(nd, stub=stub, arch_end_d=end)
    assert issue == n - 1
    d, tp = x["d"].iloc[-1], x["t_plus"].iloc[-1]
    feat = mid.with_stub(D["FEAT"].loc[:d], tp, stub)
    state = D["STATE"][D["STATE"]["date"] <= d].reset_index(drop=True)
    w5, gap = mid.w5_at(x, D["PIT"], D["CANON"])
    a = max(p for p in D["STARTS"] if p <= n - 1)
    rck, ctx = mid.rck_at(x, gap, feat, w5, positions={a})
    wa1 = mid.wa1_at(ctx, state, rck, w5=w5, positions={a})
    return dict(x=x, w5=w5, gap=gap, rck=rck, wa1=wa1, a=a, ctx=ctx, state=state)


def same(a, b):
    try:
        pd.testing.assert_frame_equal(pd.DataFrame(a).reset_index(drop=True), pd.DataFrame(b).reset_index(drop=True), check_exact=True)
        return True
    except AssertionError:
        return False
