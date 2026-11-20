"""E5T / лист E4a, `dre2_frame` (К5): E4a-ARX1 (frame_m = x1_w3_core.load() побитно), строка выпуска и заглушка Д4, отказы, R-ARX (сохранённые строки, а не nodes). Мутанты — копии модуля."""
import functools
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dre2_helpers import assert_caught, guard, refuses  # noqa: F401
from models_v2.s16 import x1_w3_core as XC
from models_v2.s19 import dre2_frame as FR

N = 2000


@functools.lru_cache(None)
def _arch():
    return FR.arch_nodes(), XC.load()


def issue_nodes(n=N, corrupt_head=0):
    """nodes: архив до d[n-1] включительно; строка d[n-1] — выпуск (rv = NaN в x1, k23, k1)."""
    nd, X = _arch()
    dl = X["d"][n - 1]
    x1, k23, k1 = nd.x1.iloc[:n].copy(), nd.k23[pd.to_datetime(nd.k23["date"]) <= dl].copy(), nd.k1[pd.to_datetime(nd.k1["d"]) <= dl].copy()
    for df, dc in ((x1, "d"), (k23, "date"), (k1, "d")):
        df.loc[pd.to_datetime(df[dc]) == dl, "rv"] = np.nan
    if corrupt_head:
        x1.loc[:corrupt_head - 1, "F"] *= 3.0
    return SimpleNamespace(x1=x1, k23=k23, k1=k1, t_plus_exp=None), X["d"][n - 2]


def ref_frame(n, stub):
    r = _arch()[1].iloc[:n].copy().reset_index(drop=True)
    r.loc[n - 1, "rv"] = stub
    return r


def same(a, b):
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        return True
    except AssertionError:
        return False


def test_arx1_frame_m_equals_load_bitwise_two_boundaries():
    assert FR.check_arx() == []
    x, issue = FR.frame_m(FR.arch_nodes())
    assert issue is None and list(x.columns) == list(XC.load().columns) and list(x.dtypes) == list(XC.load().dtypes)


def test_issue_row_gets_stub_rest_equals_archive():
    nd, end = issue_nodes()
    for stub in (1.0, 7.0):
        x, issue = FR.frame_m(nd, stub=stub, arch_end_d=end)
        assert issue == N - 1 and same(x, ref_frame(N, stub))


@pytest.mark.parametrize("stub", [float("nan"), 0.0, -1.0, float("inf")])
def test_stub_must_be_finite_positive(stub):
    nd, end = issue_nodes()
    refuses(SystemExit, FR.frame_m, nd, stub=stub, arch_end_d=end)


def test_issue_row_must_be_single_and_last():
    nd, end = issue_nodes()
    bad = SimpleNamespace(x1=nd.x1.copy(), k23=nd.k23, k1=nd.k1, t_plus_exp=None)
    bad.x1.loc[N - 10, "rv"] = np.nan                       # NaN не только в последней строке
    refuses(SystemExit, FR.frame_m, bad, arch_end_d=FR.pd.Timestamp(nd.x1["d"][N - 20]))
    dup = SimpleNamespace(x1=pd.concat([nd.x1, nd.x1.iloc[[-1]]], ignore_index=True), k23=nd.k23, k1=nd.k1, t_plus_exp=None)
    refuses(SystemExit, FR.frame_m, dup, arch_end_d=end)    # дубль d


def test_missing_k_and_rv_mismatch_refused():
    nd, end = issue_nodes()
    k23 = nd.k23[pd.to_datetime(nd.k23["date"]) != nd.x1["d"][N - 5]]
    refuses(SystemExit, FR.frame_m, SimpleNamespace(x1=nd.x1, k23=k23, k1=nd.k1, t_plus_exp=None), arch_end_d=nd.x1["d"][N - 20])
    k23b = nd.k23.copy()
    k23b.loc[k23b.index[-5], "rv"] *= 1.001
    refuses(SystemExit, FR.frame_m, SimpleNamespace(x1=nd.x1, k23=k23b, k1=nd.k1, t_plus_exp=None), arch_end_d=nd.x1["d"][N - 20])


def test_saved_rows_come_from_files_not_from_nodes_before_end_d():
    nd, end = issue_nodes(corrupt_head=100)                  # nodes искажены в первых 100 строках (d <= end) — сохранённые файлы главнее (R-ARX)
    x, _ = FR.frame_m(nd, arch_end_d=end)
    assert same(x, ref_frame(N, 1.0))
    nd2, end2 = issue_nodes()
    nd2.x1.loc[N - 3, "F"] *= 3.0                            # строка после end_d берётся из nodes
    x2, _ = FR.frame_m(nd2, arch_end_d=nd2.x1["d"][N - 10])
    assert x2["F"][N - 3] == nd2.x1["F"][N - 3]


def c_stub(m):
    nd, end = issue_nodes()
    for stub in (1.0, 7.0):
        x, issue = m.frame_m(nd, stub=stub, arch_end_d=end)
        assert issue == N - 1 and same(x, ref_frame(N, stub))


def c_stub_valid(m):
    nd, end = issue_nodes()
    refuses(SystemExit, m.frame_m, nd, stub=float("nan"), arch_end_d=end)


def c_single_last(m):
    nd, end = issue_nodes()
    bad = SimpleNamespace(x1=nd.x1.copy(), k23=nd.k23, k1=nd.k1, t_plus_exp=None)
    bad.x1.loc[N - 10, "rv"] = np.nan
    refuses(SystemExit, m.frame_m, bad, arch_end_d=pd.Timestamp(nd.x1["d"][N - 20]))


def c_rv_match(m):
    nd, _ = issue_nodes()
    k23b = nd.k23.copy()
    k23b.loc[k23b.index[-5], "rv"] *= 1.001
    refuses(SystemExit, m.frame_m, SimpleNamespace(x1=nd.x1, k23=k23b, k1=nd.k1, t_plus_exp=None), arch_end_d=nd.x1["d"][N - 20])


def c_saved(m):
    nd, end = issue_nodes(corrupt_head=100)
    assert same(m.frame_m(nd, arch_end_d=end)[0], ref_frame(N, 1.0))


def c_m_check(m):
    nd, end = issue_nodes()
    nd.x1.loc[N - 3, "M"] *= 1.5
    refuses(SystemExit, m.frame_m, nd, arch_end_d=nd.x1["d"][N - 10])


CASES = [
    ("stub_hardcoded", c_stub, [('x.loc[iss, "rv"] = float(stub)', 'x.loc[iss, "rv"] = 1.0')]),
    ("stub_not_validated", c_stub_valid, [("if not (np.isfinite(stub) and stub > 0):", "if False:")]),
    ("issue_row_anywhere", c_single_last, [("if iss.sum() > 1 or (iss.any() and not iss[-1]):", "if False:")]),
    ("rv_not_compared", c_rv_match, [('if not np.allclose(x.loc[~iss, c], x.loc[~iss, "rv"], rtol=1e-12, atol=0):', "if False:")]),
    ("nodes_instead_of_saved", c_saved, [('out = pd.concat([saved[saved["d"] <= end], new[new["d"] > end][list(saved.columns)]], ignore_index=True)', 'out = pd.concat([new[new["d"] <= end][list(saved.columns)], new[new["d"] > end][list(saved.columns)]], ignore_index=True)')]),
    ("m_identity_not_checked", c_m_check, [('if not np.allclose(np.sqrt(x["K2"] * x["K3"]), x["M"], rtol=1e-10, atol=0):', "if False:")]),
]


@pytest.mark.parametrize("tag,check,edits", CASES, ids=[c[0] for c in CASES])
def test_frame_mutant_is_caught(tag, check, edits):
    assert_caught(check, "dre2_frame", edits, tag)
