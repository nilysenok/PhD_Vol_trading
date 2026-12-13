"""E5T / лист E4b, `dre2_top` (К7): E4b-ARX1…4 (склад K, W8-U1, W9-U1n, склад wdr, DRe, DRr = сохранённым побитно), R-ARX, отказы до расчёта. Сохранённые ряды — только чтение."""
import numpy as np
import pandas as pd

from dre2_helpers import guard, refuses  # noqa: F401
from dre2_top_helpers import CUT, H, WDD, WDW, WKD, arr_equal, cut_arch, saved, stores
from models_v2.s18 import wk_walk as WK
from models_v2.s19 import dre2_io as IO
from models_v2.s19 import dre2_run as RUN
from models_v2.s19 import dre2_top as TOP


def test_arx1_k_store_built_from_bars_equals_saved_store_bitwise():
    S = stores()
    assert len(S["k"]["K"]) == len(S["ka"]["K"]) == 3124 and arr_equal(S["k"], S["ka"], WKD.ARR)


def test_arx1_k_store_with_archive_prefix_and_truncated_archive():
    S = stores()
    full = TOP.k_store_at(CUT, S["src"], WKD.k1_by_target(), arch=S["ka"])
    assert arr_equal(full, S["ka"], WKD.ARR) and set(full) == set(WKD.ARR)
    part = TOP.k_store_at(CUT, S["src"], WKD.k1_by_target(), arch=cut_arch(S["ka"], 2))      # две новые сессии: префикс из архива, хвост из баров
    assert arr_equal(part, S["ka"], WKD.ARR)


def test_arx1_k_frame_equals_wk_walk_build_bitwise():
    S, rck = stores(), saved()["rck"]
    D1, D0 = TOP.k_frame(rck, S["ka"]), WK.load(st=S["ka"])
    assert set(D1) == set(D0)
    for k in D0:
        if k == "x":
            assert IO.frames_equal(D1[k], D0[k])
        elif k in ("Z", "masks"):
            assert all(np.ascontiguousarray(D1[k][kk]).tobytes() == np.ascontiguousarray(D0[k][kk]).tobytes() for kk in D0[k]), k
        else:
            assert np.ascontiguousarray(D1[k]).tobytes() == np.ascontiguousarray(D0[k]).tobytes(), k


def test_arx2_w8_w9_equal_saved_exact_and_lnT_invariant():
    S, sv = stores(), saved()
    w8, w9 = TOP.w9_at(sv["rck"], S["ka"], sv["wa1"])
    assert IO.frames_equal(w8, sv["w8"]) and IO.frames_equal(w9, sv["w9"])
    w8b, w9b = TOP.w9_at(sv["rck"], S["ka"], sv["wa1"], lnT=np.full(len(sv["rck"]), 5.0))
    assert IO.frames_equal(w8, w8b) and IO.frames_equal(w9, w9b), "W8-U1 / W9-U1n не должны зависеть от W6-Q2 (lnT)"


def test_arx3_wdr_store_equals_saved_bitwise_and_store_sha():
    S = stores()
    assert arr_equal(S["w"], S["wa"], WDD.ARR) and WDD.store_sha(S["w"]) == WDW.STORE_SHA


def test_arx3_new_sessions_via_build_prep_equal_full_build_and_arch_prefix_wins():
    S = stores()
    part = TOP.wdr_store_at(CUT, S["src"], cut_arch(S["wa"], 2))
    assert arr_equal(part, S["wa"], WDD.ARR), "две новые сессии через build_prep(sessions=…) ≠ полной сборке"
    arch = {k: np.array(v, copy=True) if k != "dates" else v for k, v in S["wa"].items() if k in WDD.ARR}
    arch["E"][3] = arch["E"][3] + 1.0
    got = TOP.wdr_store_at(CUT, S["src"], arch)
    assert np.array_equal(np.asarray(got["E"])[3], np.asarray(arch["E"])[3]) and not np.array_equal(np.asarray(got["E"])[3], np.asarray(S["w"]["E"])[3]), "архивная часть склада берётся из архива (R-ARX)"
    bad = {k: (np.array(v, copy=True) if k != "dates" else v) for k, v in arch.items()}
    bad["rv"][5] *= 1.000001
    refuses(IO.Refusal, TOP.wdr_store_at, CUT, S["src"], bad)


def test_arx4_dre_drr_equal_saved_exact_prop_ok():
    S, sv = stores(), saved()
    w8, w9 = TOP.w9_at(sv["rck"], S["ka"], sv["wa1"])
    for var, nm in (("wdre", "dre"), ("wdrr", "drr")):
        assert IO.frames_equal(TOP.dr_at(var, sv["rck"], w9, S["wa"]), sv[nm]), var
    refuses(IO.Refusal, TOP.dr_at, "wdrx", sv["rck"], w9, S["wa"])


def test_top_arx_whole_stage_kinds_exact():
    r = RUN.top_arx(CUT)
    assert r["kinds"] == {"w8": "exact", "w9": "exact", "dre": "exact", "drr": "exact"}, r["kinds"]


def test_k1_target_series_duplicate_refused_and_values():
    k1 = pd.DataFrame({"target_date": pd.to_datetime(["2026-01-05", "2026-01-06"]), "sigma2": [1.5, 2.5]})
    s = TOP.k1_target_series(k1)
    assert list(s.index) == list(k1["target_date"]) and list(s.values) == [1.5, 2.5]
    refuses(IO.Refusal, TOP.k1_target_series, pd.concat([k1, k1.iloc[[0]]], ignore_index=True))


def test_k_store_arx_mismatch_refused():
    S = stores()
    k1m = WKD.k1_by_target().copy()
    k1m.iloc[-5] *= 1.0000001
    refuses(IO.Refusal, TOP.k_store_at, CUT, S["src"], k1m, S["ka"])           # склад ≠ архиву побитно
    refuses(IO.Refusal, TOP.k_store_at, CUT, S["src"], WKD.k1_by_target(), {**S["ka"], "dates": pd.DatetimeIndex(S["ka"]["dates"]) + pd.Timedelta(days=1)})


def test_k_frame_refuses_nonincreasing_tplus_missing_date_nonpositive_rv():
    S, rck = stores(), saved()["rck"]
    a = rck.copy()
    a.loc[5, "t_plus"] = a.loc[3, "t_plus"]
    refuses(IO.Refusal, TOP.k_frame, a, S["ka"])
    b = rck.copy()
    b.loc[7, "d"] = pd.Timestamp("2018-01-06")                                 # дня нет в складе
    refuses(IO.Refusal, TOP.k_frame, b, S["ka"])
    c = rck.copy()
    c.loc[len(c) - 1, "rv"] = 0.0
    refuses(IO.Refusal, TOP.k_frame, c, S["ka"])


def test_w9_dr_refuse_pair_mismatch_and_nonfinite_input():
    S, sv = stores(), saved()
    w9 = sv["w9"]
    bad = sv["wa1"].copy()
    bad.loc[3, "t_plus"] = bad.loc[4, "t_plus"]
    refuses(IO.Refusal, TOP.w9_at, sv["rck"], S["ka"], bad)
    nf = sv["wa1"].copy()
    nf.loc[10, "F"] = np.nan
    refuses(IO.Refusal, TOP.w9_at, sv["rck"], S["ka"], nf)
    w9b = w9.copy()
    w9b.loc[3, "d"] = w9b.loc[4, "d"]
    refuses(IO.Refusal, TOP.dr_at, "wdre", sv["rck"], w9b, S["wa"])
    w9c = w9.copy()
    w9c.loc[9, "F"] = -1.0
    refuses(IO.Refusal, TOP.dr_at, "wdre", sv["rck"], w9c, S["wa"])
