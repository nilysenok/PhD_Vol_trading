"""Independent output types and shared invariants of the C131 saved-view audit."""
from math import isfinite

import pandas as pd

Q = ('BASE', 'LEFT', 'RIGHT', 'OLD')
H = Q+('T',)
P = H+('DAY', 'REF118')
HALVES = ('R1', 'R2')
CTRL = ('original_unmasked_standard', 'original_cut_standard',
        'normalized_cut_standard', 'normalized_cut_fullraw')
LOW = pd.Timestamp('2015-01-01')
HIGH = pd.Timestamp('2021-12-31')
TOL = 2.e-12

LAYOUT = {
    'flow': ('p i at', 'source route g free occupied sold spent active prev_sell first own legacy entry exit cap end wait_signal wait_open gap delay held'),
    'loss': ('p r first', 'n'),
    'hours': ('r hour mask', 'reached ready discount anchor missing zero cold nonpositive'),
    'night': ('p i d', 'slice own ref result cause'),
    'pair': ('p i at', 'ft fp gt gp bt bp e side'),
    'member': ('p r side i d', 'at regime net'),
    'cell': ('p r side hour regime', 'n dates tickers total mean both'),
    'joint': ('p d', 'nu nv union_n sum_u sum_v'),
    'daily': ('p i d', 'buy route net fee exp rf x negatives inside sync'),
    'risk': ('p i', 'peak bottom dd positive negative sync moved'),
    'trade': ('p i d', 'route entry exit net fee rank removed k x1 x2'),
    'amount': ('p r route state', 'buys net fee k x'),
    'match': ('p i d', 'kind removed_t removed_p dk_common k_t_other k_p_other'),
    'delta': ('p r', 'dx dk common other_t other_p'),
    'gate': ('id test', 'lhs rhs diff oriented_diff op bound status reason'),
}
TYPES = {field: kind for kind, fields in [
    ('string[python]', 'p r i source route first own legacy end slice ref result cause side regime state kind id test op status reason'),
    ('datetime64[ns]', 'at d prev_sell entry exit cap buy peak bottom'),
    ('bool', 'g free occupied sold spent active ft fp gt gp bt bp e inside moved removed'),
    ('boolean', 'both removed_t removed_p'),
    ('Int64', 'wait_signal wait_open delay held'),
    ('int64', 'n hour mask reached ready discount anchor missing zero cold nonpositive dates tickers nu nv union_n negatives rank buys'),
    ('float64', 'gap net total mean sum_u sum_v fee exp rf x sync dd positive negative k x1 x2 dk_common k_t_other k_p_other dx dk common other_t other_p lhs rhs diff oriented_diff bound'),
] for field in fields.split()}


def require(ok, message):
    if not ok:
        raise ValueError('C131 independent '+message)


def agrees(a, b, message):
    require(isfinite(a) and isfinite(b) and abs(a-b) <= TOL, message)


def half(d):
    return 'R1' if d.year < 2019 else 'R2'


def make(name, rows):
    index, fields = LAYOUT[name]
    keys = index.split()
    columns = keys + fields.split()
    table = pd.DataFrame.from_records(rows, columns=columns)
    table = table.astype({c: TYPES[c] for c in columns})
    require(not table[keys].isnull().values.any() and not table.duplicated(keys).any(), name+' keys')
    return table.sort_values(keys, ignore_index=True)


def keyed(table, *fields):
    records = {tuple(getattr(row, f) for f in fields): row for row in table.itertuples(index=False)}
    require(len(records) == len(table), 'duplicate '+str(fields))
    return records
