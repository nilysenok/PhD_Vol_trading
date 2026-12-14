"""Typed output and local invariants for the C131 author's saved-view analysis."""
from math import isclose, isfinite
import pandas as pd

P = ("BASE", "LEFT", "RIGHT", "OLD", "T", "DAY", "REF118")
Q, H = P[:4], P[:5]
PARTS = ("R1", "R2")
TICKERS = sorted("AFLT IRAO MGNT MTSS PHOR TATN ALRS LKOH MOEX NVTK RTKM VTBR HYDR LSRG MTLR OGKB SBER".split())
VIEWS = ("original_unmasked_standard", "original_cut_standard", "normalized_cut_standard",
         "normalized_cut_fullraw")
EPS = 2e-12
COLUMNS = {
    "flow": "p i at|source route g free occupied sold spent active prev_sell first own legacy entry exit cap end wait_signal wait_open gap delay held",
    "loss": "p r first|n",
    "hours": "r hour mask|reached ready discount anchor missing zero cold nonpositive",
    "night": "p i d|slice own ref result cause",
    "pair": "p i at|ft fp gt gp bt bp e side",
    "member": "p r side i d|at regime net",
    "cell": "p r side hour regime|n dates tickers total mean both",
    "joint": "p d|nu nv union_n sum_u sum_v",
    "daily": "p i d|buy route net fee exp rf x negatives inside sync",
    "risk": "p i|peak bottom dd positive negative sync moved",
    "trade": "p i d|route entry exit net fee rank removed k x1 x2",
    "amount": "p r route state|buys net fee k x",
    "match": "p i d|kind removed_t removed_p dk_common k_t_other k_p_other",
    "delta": "p r|dx dk common other_t other_p",
    "gate": "id test|lhs rhs diff oriented_diff op bound status reason",
}
TYPES = {
    "datetime64[ns]": "d at prev_sell entry exit cap buy peak bottom",
    "bool": "g free occupied sold spent active ft fp gt gp bt bp e inside moved removed",
    "boolean": "both removed_t removed_p",
    "int64": "hour mask reached ready discount anchor missing zero cold nonpositive n dates tickers nu nv union_n negatives rank buys",
    "Int64": "wait_signal wait_open delay held",
    "float64": "gap net total mean sum_u sum_v fee exp rf x sync dd positive negative k x1 x2 dk_common k_t_other k_p_other dx dk common other_t other_p lhs rhs diff oriented_diff bound",
}
DTYPE = {k: t for t, cols in TYPES.items() for k in cols.split()}


def require(ok, message):
    if not ok:
        raise ValueError(f"C131 analysis: {message}")


def equal(x, y, field):
    require(isclose(x, y, rel_tol=0., abs_tol=EPS) and isfinite(x), field)


def part(day):
    return "R1" if day.year <= 2018 else "R2"


def finish(name, rows):
    left, right = COLUMNS[name].split("|")
    keys = left.split()
    cols = keys + right.split()
    df = pd.DataFrame.from_records(rows, columns=cols)
    for col in cols:
        kind = DTYPE.get(col, "string[python]")
        df[col] = df[col].astype(kind)
    require(not df.duplicated(keys).any() and not df[keys].isna().any().any(), name)
    return df.sort_values(keys, ignore_index=True)


def index(df, *fields):
    result = {}
    for row in df.itertuples(index=False):
        k = tuple(getattr(row, field) for field in fields)
        require(k not in result and not any(pd.isna(v) for v in k), f"duplicate or missing {fields}")
        result[k] = row
    return result
