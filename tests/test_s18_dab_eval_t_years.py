"""AB, Т-В, `dab_eval_t.years` (STAT_PLAN разд. 8): Σ c_p = Δ, вклад 24.02.2022, «без 22 лучших дат» по СВОИМ датам AB-j для базы своей строки, срезы R1–R4 с интервалом и p DM, совпадающие ряды; мутанты
(22 худших / по |g| / не своей строки, 24.02.2022, знак, потерянная дата). Seeds мира 49900…; реальных данных нет."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_dab_eval_helpers import CAUGHT, ctx, lag, mutant, own_dm, tol  # noqa: E402
from s18_dab_helpers import guard  # noqa: E402,F401
from _pytest.outcomes import Failed  # noqa: E402
from models_v2.s18 import dab_eval_t as T  # noqa: E402
from models_v2.s18 import w15_eval as E  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
XJ, RGE = T.XJ, T.RGE
BASES = (T.W9, "K1", "K2", "K3", RGE)
RIDS = (("R1", RGE), ("R2", T.XA), ("R3", T.XB), ("R4", T.XC))
PARTS = [str(y) for y in range(2018, 2026)] + ["2026_до_27.02", "2026_F"]


@pytest.fixture(autouse=True)
def _tol():
    with tol():
        yield


def pct(lh, lb, keep):
    return 100.0 * (lh[keep].mean() / lb[keep].mean() - 1.0)


def chk_years(mod, c, F=None, ls=None):
    ls, F, tp, n = ls or c["ls"], F or c["F"], c["tp"], c["n"]
    y = mod.years(ls, F, tp)
    one = lambda **kw: T.UT._one(y, **kw)                                                          # noqa: E731
    day = np.asarray(tp == E.DAY)
    assert day.sum() == 1
    lh = ls[XJ]
    for b in BASES:
        lb = ls[b]
        d_all = pct(lh, lb, np.ones(n, bool))
        per = y[(y["base"] == b) & (y["item"] == "period")]
        assert per[per["key"].isin(PARTS)]["contrib_pct"].sum() == pytest.approx(d_all, abs=1e-10)           # Σ c_p = Δ
        assert per[per["key"].isin(["h1_2018-2021", "h2_2022-2026"])]["contrib_pct"].sum() == pytest.approx(d_all, abs=1e-10)
        dd = one(base=b, item="day_2022-02-24")
        assert dd["delta_pct"] == pytest.approx(d_all, abs=1e-10)
        assert dd["value"] == pytest.approx(float((lh[day] - lb[day]).sum()) / n, abs=1e-15)               # вклад даты в Q-разность
        assert dd["contrib_pct"] == pytest.approx(100.0 * dd["value"] / lb.mean(), abs=1e-10)
        nd = one(base=b, item="no_day")
        assert nd["n"] == n - 1 and nd["delta_pct"] == pytest.approx(pct(lh, lb, ~day), abs=1e-10)
        for k in (22, 110):
            keep = np.ones(n, bool)
            keep[np.argsort(-(lb - lh), kind="stable")[:k]] = False                                        # лучшие даты AB-j: наибольшее l_b − l_AB-j
            o = one(base=b, item="no_top_g", key=str(k))
            assert o["n"] == n - k and o["delta_pct"] == pytest.approx(pct(lh, lb, keep), abs=1e-10)
            assert o["p_dm"] == pytest.approx(own_dm(lb[keep], lh[keep], lag(n - k)), rel=1e-6, abs=1e-12)
    for rid, b in RIDS:
        lb, differ = ls[b], np.asarray(F[XJ]) != np.asarray(F[b])
        top = np.zeros(n, bool)
        top[np.argsort(-(lb - lh), kind="stable")[:22]] = True                                             # свои лучшие даты для базы СВОЕЙ строки
        for item, keep in (("ci_all", np.ones(n, bool)), ("ci_no_day", ~day), ("ci_no_top22", ~top)):
            o = one(rid=rid, item=item)
            assert o["base"] == b and o["n"] == keep.sum() and o["n_differ"] == differ[keep].sum()
            if differ[keep].any():
                assert o["delta_pct"] == pytest.approx(pct(lh, lb, keep), abs=1e-10)
                assert o["p_dm"] == pytest.approx(own_dm(lb[keep], lh[keep], lag(int(keep.sum()))), rel=1e-6, abs=1e-12)
                assert o["lo90_pct"] <= o["delta_pct"] <= o["hi90_pct"]
            else:
                assert o["delta_pct"] == 0 and np.isnan(o["p_dm"]) and o["lo90_pct"] == o["hi90_pct"] == 0 and T.SAME in o["note"]
    assert "базы своей строки" in one(rid="R2", item="ci_no_top22")["note"] and "22 лучших для AB-j дат" in one(rid="R2", item="ci_no_top22")["note"]
    return y


@pytest.mark.parametrize("kind", ["base", "strong"])
def test_years_known_answer(kind):
    y = chk_years(T, ctx(kind))
    assert len(y[y["item"].str.startswith("ci_")]) == 12 and sorted(y[y["item"].str.startswith("ci_")]["rid"].unique()) == ["R1", "R2", "R3", "R4"]


def test_years_before_inclusion_contribute_zero_equal_rg():
    c = ctx("base")
    y = T.years(c["ls"], c["F"], c["tp"])
    per = y[(y["base"] == RGE) & (y["item"] == "period") & y["key"].isin(["2018", "2019", "2020", "2021"])]
    assert (per["contrib_pct"] == 0).all()                                                             # до включения AB-j = RG-e — вклад 0


def coincide(c):
    F2 = dict(c["F"], **{"AB-a": c["F"]["AB-j"].copy()})
    return F2, dict(c["ls"], **{"AB-a": c["ls"]["AB-j"].copy()})


def test_coincident_series_rows_nan_and_note():
    c = ctx("base")
    F2, ls2 = coincide(c)
    y = chk_years(T, c, F2, ls2)
    r2 = y[y["rid"] == "R2"]
    assert (r2["n_differ"] == 0).all() and r2["p_dm"].isna().all() and (r2["delta_pct"] == 0).all()


YM = [
    ("22 худших вместо лучших", [('np.argsort(-(lb - lh), kind="stable")[:H.TOPK]', 'np.argsort((lb - lh), kind="stable")[:H.TOPK]')]),
    ("по |g|", [('np.argsort(-(lb - lh), kind="stable")[:H.TOPK]', 'np.argsort(-np.abs(lb - lh), kind="stable")[:H.TOPK]')]),
    ("ранжирование по базе RG-e, не своей строки", [('np.argsort(-(lb - lh), kind="stable")[:H.TOPK]', 'np.argsort(-(ls[RGE] - lh), kind="stable")[:H.TOPK]')]),
    ("отбрасывается 110, не 22", [('np.argsort(-(lb - lh), kind="stable")[:H.TOPK]', 'np.argsort(-(lb - lh), kind="stable")[:110]')]),
    ("«без 24.02.2022» ничего не убирает", [('"2022-02-24", ~day,', '"2022-02-24", np.ones(n, bool),')]),
    ("24.02.2022 выброшена из «все даты»", [('("ci_all", str(n), np.ones(n, bool),', '("ci_all", str(n), ~day,')]),
    ("знак разности в срезе", [("r = H._sub(lh, lb, keep, trg)", "r = H._sub(lb, lh, keep, trg)")]),
    ("различия по RG-e вместо базы строки", [("differ = np.asarray(F[XJ]) != np.asarray(F[b])", "differ = np.asarray(F[XJ]) != np.asarray(F[RGE])")]),
    ("совпадающие ряды: p = 0 и без пометки", [("dict(n=int(keep.sum()), delta_pct=0.0, lo90_pct=0.0, hi90_pct=0.0, p_dm=NAN)", "dict(n=int(keep.sum()), delta_pct=0.0, lo90_pct=0.0, hi90_pct=0.0, p_dm=0.0)")]),
    ("совпадающие ряды: пометка «ряды совпадают» снята", [('("; " + SAME if not differ[keep].any() else "")', '""')]),
    ("годы: другой основной ряд (AB-a вместо AB-j)", [("main=XJ, ctl=RGE", "main=XA, ctl=RGE")]),
    ("выбывшая дата в потерях AB-j", [('E.years_rows("AB", dict(ls=ls, tp=tp', 'E.years_rows("AB", dict(ls=dict(ls, **{XJ: np.where(np.arange(len(tp)) == 305, ls[RGE], ls[XJ])}), tp=tp')]),
    ("база строк R1–R4 перепутана (R2 против AB-b)", [('("R2", XA), ("R3", XB)', '("R2", XB), ("R3", XA)')]),
]


@pytest.mark.parametrize("name,pairs", YM, ids=[m[0] for m in YM])
def test_years_mutants_caught(name, pairs):
    mt = mutant("dab_eval_t", pairs, tag=name)
    with pytest.raises(CAUGHT + (Failed,)):
        for kind in ("base", "strong"):
            chk_years(mt, ctx(kind))
        c = ctx("base")
        F2, ls2 = coincide(c)
        chk_years(mt, c, F2, ls2)
