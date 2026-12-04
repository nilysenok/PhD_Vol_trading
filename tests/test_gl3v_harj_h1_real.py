"""HARJ-H1: проверки на реальных рядах — контроль воспроизведения 1в и 2 (Т6), порядок «выбор раньше full выше», окна, числа выходов равны пересчёту из рядов, `--out-check` не пишет (Т10)."""
from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from models_v2.gl3v.harj_h1 import calc, ctl, metr, out, run, spec as S
from models_v2.gl3v.t1 import engine

HAVE_RUN = run.WALK_JSON.exists() and run.VYBOR.exists() and (S.DOCS / "STUPENI.csv").exists()
need_run = pytest.mark.skipif(not HAVE_RUN, reason="счёт лестницы ещё не выполнен")


@pytest.mark.parametrize("n", ["1v", "2"])
def test_controls_dev_series_reproduce_saved_within_1e9(n):
    fr, _ = calc.series_of(engine.panel("dev"), S.BY_N[n], "dev")
    c = ctl.compare(metr.clip(fr, "dev"), ctl.saved(n, "dev"))
    assert c["ok"] and c["max_rel_f"] <= S.TOL_REPRO and c["keys_equal"] and c["rv_equal"] and c["tp_equal"], c
    assert ctl.recorded_check(n, "dev", metr.m17_of(fr, "dev"))["ok"]


def test_controls_mutant_perturbed_series_caught():
    sv = ctl.saved("2", "dev")
    bad = sv.assign(f=sv["f"] * (1 + 1e-6))
    assert not ctl.compare(bad, sv)["ok"]
    assert not ctl.compare(sv.iloc[1:], sv)["ok"]  # потеряна строка
    assert not ctl.recorded_check("2", "dev", 0.2842)["ok"]  # записано 0,284095


@need_run
def test_controls_full_recorded_and_reproduced():
    w = json.loads(run.WALK_JSON.read_text())["full"]
    for n in ("1v", "2"):
        c = w[n]["info"]["control"]
        assert c["ok"] and c["max_rel_f"] <= S.TOL_REPRO and c["keys_equal"], (n, c)
        assert w[n]["info"]["recorded_check"]["ok"]
    assert abs(w["6"]["m17_full"] - S.RECORDED["6"]["full"]) <= S.TOL_REC


@need_run
def test_order_selection_written_before_full_of_steps_above_chosen():
    w = json.loads(run.WALK_JSON.read_text())
    t_sel = run.VYBOR.stat().st_mtime
    chosen = w["chosen"]
    assert chosen is not None and f"{S.BY_N[chosen].name}" in run.VYBOR.read_text(encoding="utf-8")
    order = [s.n for s in S.STEPS]
    for n in order[order.index(chosen) + 1:]:
        f = S.series_path(n, "full")
        if f.exists():
            assert f.stat().st_mtime >= t_sel, f"full ступени {n} записан раньше выбора"
        assert w["role"][n] == "справочно, на выбор не влияет"
    for n in order[: order.index(chosen) + 1]:
        assert w["role"][n] == "ворота"
    assert abs(float(run.VYBOR.read_text(encoding="utf-8").split("М17 full = ")[1].split(" ")[0]) - w["full"][chosen]["m17_full"]) < 5e-7


@need_run
def test_window_series_have_no_dates_after_boundaries():
    for s in S.STEPS:
        for w in ("dev", "full"):
            p = S.series_path(s.n, w)
            if not p.exists():
                assert s.n == "6"
                continue
            d = pd.read_parquet(p)
            calc.check_window(d, w)
            assert pd.to_datetime(d["date"]).dt.year.min() == 2017
            if w == "full":
                assert pd.to_datetime(d["date"]).max() <= pd.Timestamp("2025-12-31") and len(d) == 39492


@need_run
def test_stupeni_numbers_equal_recompute_from_series_and_choice_is_first_passing():
    st = pd.read_csv(S.DOCS / "STUPENI.csv")
    for r in st.itertuples():
        assert abs(r.m17_full - metr.m17_of(out.frame_of(r.n, "full"), "full")) < 1e-12 and abs(r.m17_dev - metr.m17_of(out.frame_of(r.n, "dev"), "dev")) < 1e-12
    first = next(r.n for r in st.itertuples() if r.admitted and r.m17_full <= S.GOAL)
    assert st.loc[st["chosen"], "n"].tolist() == [first]
    anchors = st["k"].map({2: (3, 5), 1: (5, 9)})  # якорей на dev / full
    assert len(st) == 8 and (st["estimates_dev"] == st["params"] * anchors.str[0]).all() and (st["estimates_full"] == st["params"] * anchors.str[1]).all()


@need_run
def test_out_check_writes_nothing_and_is_green():
    from models_v2.gl3v.harj_h1 import report

    files = [S.DOCS / f for f in (*report.FILES, "REZULTAT.md", "VYBOR.md")] + [run.WALK_JSON, run.DEV]
    h = lambda: [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]  # noqa: E731
    before = h()
    assert report.check() == []
    assert h() == before


@need_run
def test_razlozhenie_chain_sums_to_path():
    rz = pd.read_csv(S.DOCS / "RAZLOZHENIE.csv")
    for w, g in rz.groupby("window"):
        assert abs(g["chain_sum_minus_path"].iloc[0]) < 1e-12, w
        chain = g[g["in_chain"]]
        assert abs(chain["share_of_path_pct"].sum() - 100.0) < 1e-9
        assert (g["rows"] > 0).all() and g["rows"].nunique() == 1
