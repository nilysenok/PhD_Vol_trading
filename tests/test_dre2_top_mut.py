"""E5T / лист E4b, мутанты `dre2_top` (копии модуля в DRE2_MUT_DIR): отказы R-ARX, пары, F_A, дубль target_date, неверный вариант, архивная часть склада."""
import numpy as np
import pandas as pd
import pytest

from dre2_helpers import assert_caught, guard, refuses  # noqa: F401
from dre2_top_helpers import CUT, WDD, WKD, saved, stores
from models_v2.s19 import dre2_io as IO


def c_dup(m):
    k1 = pd.DataFrame({"target_date": pd.to_datetime(["2026-01-05", "2026-01-05"]), "sigma2": [1.0, 2.0]})
    refuses(IO.Refusal, m.k1_target_series, k1)


def c_arx_keys(m):
    S = stores()
    k1m = WKD.k1_by_target().copy()
    k1m.iloc[-5] *= 1.0000001
    refuses(IO.Refusal, m.k_store_at, CUT, S["src"], k1m, S["ka"])


def c_arx_dates(m):
    S = stores()
    refuses(IO.Refusal, m.k_store_at, CUT, S["src"], WKD.k1_by_target(), {**S["ka"], "dates": pd.DatetimeIndex(S["ka"]["dates"]) + pd.Timedelta(days=1)})


def c_frame_tplus(m):
    a = saved()["rck"].copy()
    a.loc[5, "t_plus"] = a.loc[3, "t_plus"]
    refuses(IO.Refusal, m.k_frame, a, stores()["ka"])


def c_frame_rv(m):
    c = saved()["rck"].copy()
    c.loc[len(c) - 1, "rv"] = 0.0
    refuses(IO.Refusal, m.k_frame, c, stores()["ka"])


def c_w9_pairs(m):
    bad = saved()["wa1"].copy()
    bad.loc[3, "t_plus"] = bad.loc[4, "t_plus"]
    refuses(IO.Refusal, m.w9_at, saved()["rck"], stores()["ka"], bad)


def c_w9_fa(m):
    nf = saved()["wa1"].copy()
    nf.loc[10, "F"] = np.nan
    refuses(IO.Refusal, m.w9_at, saved()["rck"], stores()["ka"], nf)


def c_wdr_check(m):
    S = stores()
    bad = {k: (np.array(v, copy=True) if k != "dates" else v) for k, v in S["wa"].items() if k in WDD.ARR}
    bad["rv"][5] *= 1.000001
    refuses(IO.Refusal, m.wdr_store_at, CUT, S["src"], bad)


def c_wdr_prefix(m):
    S = stores()
    arch = {k: (np.array(v, copy=True) if k != "dates" else v) for k, v in S["wa"].items() if k in WDD.ARR}
    arch["E"][3] = arch["E"][3] + 1.0
    got = m.wdr_store_at(CUT, S["src"], arch)
    assert np.array_equal(np.asarray(got["E"])[3], arch["E"][3]), "архивная часть склада не взята из архива"


def c_var(m):
    sv = saved()
    refuses(IO.Refusal, m.dr_at, "wdrx", sv["rck"], sv["w9"], stores()["wa"])


def c_dr_pairs(m):
    sv = saved()
    w9b = sv["w9"].copy()
    w9b.loc[3, "d"] = w9b.loc[4, "d"]
    refuses(IO.Refusal, m.dr_at, "wdre", sv["rck"], w9b, stores()["wa"])


def c_dr_f0(m):
    sv = saved()
    w9c = sv["w9"].copy()
    w9c.loc[9, "F"] = -1.0
    refuses(IO.Refusal, m.dr_at, "wdre", sv["rck"], w9c, stores()["wa"])


CASES = [
    ("k1_duplicate_accepted", c_dup, [('if k1["target_date"].duplicated().any():', "if False:")]),
    ("arx_values_not_compared", c_arx_keys, [("    if bad:\n        raise Refusal(\"склад ≠ архиву побитно по ключам %s — отказ\" % bad)", "    if False:\n        pass")]),
    ("arx_dates_not_compared", c_arx_dates, [('if not _same(sd[:n].to_numpy(_NS), ad[:n].to_numpy(_NS)):', "if False:")]),
    ("k_frame_tplus_unchecked", c_frame_tplus, [("if not (tp.is_monotonic_increasing and tp.is_unique and (d < tp).all()):", "if False:")]),
    ("k_frame_rv_unchecked", c_frame_rv, [('if not (np.isfinite(F0).all() and (F0 > 0).all() and (x["rv"].to_numpy(float) > 0).all()):', "if False:")]),
    ("w9_pairs_unchecked", c_w9_pairs, [('    _same_pairs(rck, wa1, "W1-A1")', "    pass")]),
    ("w9_fa_unchecked", c_w9_fa, [("if not (np.isfinite(FA).all() and (FA > 0).all()):", "if False:")]),
    ("wdr_archive_unchecked", c_wdr_check, [('if not _same(sd[:m].to_numpy(_NS), ad[:m].to_numpy(_NS)) or not (_same(p["rv"][:m], np.asarray(arch["rv"])[:m]) and _same(p["K"][:m], np.asarray(arch["K"])[:m])):', "if False:")]),
    ("wdr_prefix_not_from_arch", c_wdr_prefix, [('st[k][:m] = np.asarray(arch[k])[:m]', "pass")]),
    ("dr_var_unchecked", c_var, [("if var not in DR_VARS:", "if False:")]),
    ("dr_pairs_unchecked", c_dr_pairs, [('    _same_pairs(x, w9, "W9-U1n")', "    pass")]),
    ("dr_w9_nonpositive_accepted", c_dr_f0, [("if not (np.isfinite(F0).all() and (F0 > 0).all()):\n        raise Refusal(\"W9 не конечен", "if False:\n        raise Refusal(\"W9 не конечен")]),
]


@pytest.mark.parametrize("tag,check,edits", CASES, ids=[c[0] for c in CASES])
def test_top_mutant_is_caught(tag, check, edits):
    assert_caught(check, "dre2_top", edits, tag)
