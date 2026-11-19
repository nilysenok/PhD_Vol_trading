"""W15-E-T, `w15_eval.py` (разд. 4–8, 11): строки 6а/6б/6в, границы, годы / 24.02.2022 / без лучших дат, сверка с оценщиком, запись и `--check`.
Мир — синтетический с точными Q по OSNOVA (`s18_w15_helpers`); N команд разные (1091 / 1100) — N берётся из СВОЕГО ключа. Мутанты в памяти (№ 103, 125, 123, 151, 158, 160, 178)."""
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from s18_w15_helpers import QK3, QW, THR, W9, fake_paths, inp_of, mutant, tp_index, world_res  # noqa: E402
from models_v2.s18 import w15_eval as E  # noqa: E402

SRC = Path(E.__file__)


@pytest.fixture(scope="module")
def res():
    return world_res()


def _stub_row(monkeypatch, delta_pct, p_dm):
    monkeypatch.setattr(E.AT, "_row", lambda *a, **k: dict(first="2018-01-04", last="2019-08-01", lag=5, qlike_h=1.0, qlike_b=2.0, delta_pct=delta_pct, p_dm=p_dm, p_dm_lag5=p_dm, p_boot=p_dm))


def _stub_spa(monkeypatch, p_c):
    monkeypatch.setattr(E.T, "spa_blocks", lambda ls, fam: {fam[0][2]: (None, {"p_c": p_c})})


def _pair(n=400, seed=1):
    rng = np.random.default_rng(seed)
    b = rng.gamma(2, 0.1, n)
    return {"h": b * 0.97 + 0.001 * rng.standard_normal(n), "b": b}, tp_index(n)


# ---------- вердикт: знак, «подтверждено» только при p < 0,05 (№ 125, 158) ----------

@pytest.mark.parametrize("delta,p_dm,p_adj,p_spa,start", [
    (-1.0, 0.001, 0.01, 0.01, "подтверждено"), (-1.0, 0.001, 0.05, 0.01, "номинально"), (-1.0, 0.001, 0.01, 0.05, "номинально"), (-1.0, 0.001, 0.2, 0.2, "номинально"),
    (-1.0, 0.05, 0.9, 0.9, "численно лучше"), (-1.0, 0.2, 0.9, 0.9, "численно лучше"), (0.0, 0.001, 0.0, 0.0, "пользы не показала"), (2.0, 1e-9, 1e-9, 1e-9, "пользы не показала")])
def test_verdict_grid(delta, p_dm, p_adj, p_spa, start):
    assert E._verdict(delta, p_dm, p_adj, p_spa, 0.05, "").startswith(start)


def test_verdict_confirmed_wording_and_control_prefix():
    v = E._verdict(-1.0, 1e-4, 1e-3, 1e-3, 0.05, "W15-DRr", "геометрия диапазона")
    assert v.startswith("вклад механизма «геометрия диапазона» сверх W15-DRr: подтверждено") and "не независимое подтверждение" in v


@pytest.mark.parametrize("old,new", [("if not delta < 0:", "if not delta > 0:"), ("if p_adj < a and p_spa < a:", "if p_adj <= a and p_spa <= a:"), ("if p_adj < a and p_spa < a:", "if p_adj < a or p_spa < a:"),
                                     ("if p_adj < a and p_spa < a:", "if p_adj < a:"), ("if not delta < 0:", "if not delta <= 0:")])
def test_verdict_mutants_are_caught(old, new):
    m = mutant("w15_eval", old, new)
    grid = [(-1.0, 0.001, 0.01, 0.01), (-1.0, 0.001, 0.05, 0.01), (-1.0, 0.001, 0.01, 0.05), (-1.0, 0.001, 0.05, 0.05), (0.0, 0.001, 0.0, 0.0), (2.0, 1e-9, 1e-9, 1e-9), (-1.0, 0.2, 0.9, 0.9)]
    assert any(m._verdict(*g, 0.05, "") != E._verdict(*g, 0.05, "") for g in grid)


# ---------- row: определения ----------

def test_row_known_answers_and_signs():
    ls, tp = _pair()
    o = E.row("DR", "6а", "архив", "H", "h", "b", ls, tp, 1091, spa=True)
    qh, qb = float(ls["h"].mean()), float(ls["b"].mean())
    assert o["delta_abs"] == pytest.approx(qh - qb, abs=1e-15) and o["delta_abs"] < 0
    assert o["qlike_h"] == pytest.approx(qh, abs=1e-15) and o["qlike_b"] == pytest.approx(qb, abs=1e-15)
    assert o["delta_pct"] == pytest.approx(100 * (qh / qb - 1), abs=1e-12) and o["delta_pct"] < 0
    assert o["lo90_abs"] < 0 < 1 and o["lo90_pct"] == pytest.approx(100 * o["lo90_abs"] / qb, abs=1e-12) and o["lo99_abs"] <= o["lo95_abs"] <= o["lo90_abs"] <= o["hi90_abs"] <= o["hi99_abs"]
    assert o["n_holm"] == 1091 and o["n"] == 400


def test_row_holm_n_known_answer_not_raw_not_rows(monkeypatch):
    """p Холма N одной строки = min(1, N·p) с N из ключа (1091), а не сырой p и не число дат (№ 103)."""
    ls, tp = _pair()
    _stub_row(monkeypatch, -1.0, 4e-4)
    _stub_spa(monkeypatch, 0.5)
    o = E.row("DR", "6а", "архив", "H", "h", "b", ls, tp, 1091, spa=True)
    assert o["p_adj"] == pytest.approx(1091 * 4e-4, abs=1e-12) and o["p_adj_method"].startswith("Холм N")
    assert E.row("DR", "6а", "архив", "H", "h", "b", ls, tp, 1091, spa=True)["p_adj"] != 400 * 4e-4
    _stub_row(monkeypatch, -1.0, 0.9)
    assert E.row("DR", "6а", "архив", "H", "h", "b", ls, tp, 1091, spa=True)["p_adj"] == 1.0
    ob = E.row("DR", "6б", "архив", "ref", "h", "b", ls, tp, 1091)
    assert ob["p_adj"] == 1.0 and ob["p_adj_method"].startswith("Бонферрони") and ob["verdict"] == "справочно, только числа" and "confirmed_05" not in ob
    _stub_row(monkeypatch, -1.0, 4e-4)
    assert E.row("DR", "6б", "архив", "ref", "h", "b", ls, tp, 1091)["p_adj"] == pytest.approx(1091 * 4e-4)
    assert E.row("DR", "6б", "архив", "ref", "h", "h", ls, tp, 1091)["verdict"] == ""


@pytest.mark.parametrize("delta,p_dm,p_spa,conf05,nom05", [
    (-1.0, 1e-6, 0.01, True, True), (-1.0, 1e-6, 0.05, False, True), (-1.0, 0.05, 0.01, False, False), (1.0, 1e-6, 0.01, False, False)])
def test_row_confirmed_flags_boundary_p_equal_alpha(monkeypatch, delta, p_dm, p_spa, conf05, nom05):
    """N = 1: p Холма = p; p = 0,05 ровно — НЕ подтверждено и не номинально (строго <); SPA 0,05 ровно — не подтверждено (№ 158)."""
    ls, tp = _pair()
    _stub_row(monkeypatch, delta, p_dm)
    _stub_spa(monkeypatch, p_spa)
    o = E.row("DR", "6а", "архив", "H", "h", "b", ls, tp, 1, spa=True)
    assert (o["confirmed_05"], o["nominal_05"]) == (conf05, nom05)
    assert o["confirmed_10"] == bool(delta < 0 and p_dm < 0.10 and p_spa < 0.10) and o["confirmed_01"] == bool(delta < 0 and p_dm < 0.01 and p_spa < 0.01)
    assert o["verdict"].startswith("подтверждено" if conf05 else ("пользы" if delta >= 0 else "номинально" if nom05 else "численно"))


@pytest.mark.parametrize("old,new", [
    ('o["p_adj"], o["p_adj_method"] = float(S.holm_n([r["p_dm"]], N)[0]), "Холм N (однострочный) = min(1, N·p)"', 'o["p_adj"], o["p_adj_method"] = r["p_dm"], "Холм N (однострочный) = min(1, N·p)"'),
    ('float(S.holm_n([r["p_dm"]], N)[0])', 'float(S.holm_n([r["p_dm"]], n)[0])'),
    ('min(1.0, N * r["p_dm"])', 'r["p_dm"]'), ('min(1.0, N * r["p_dm"])', 'min(1.0, n * r["p_dm"])'),
    ('bool(r["delta_pct"] < 0 and o["p_adj"] < a and o["p_spa_c"] < a)', 'bool(r["delta_pct"] < 0 and o["p_adj"] <= a and o["p_spa_c"] < a)'),
    ('bool(r["delta_pct"] < 0 and o["p_adj"] < a and o["p_spa_c"] < a)', 'bool(r["delta_pct"] < 0 and (o["p_adj"] < a or o["p_spa_c"] < a))'),
    ('bool(r["delta_pct"] < 0 and r["p_dm"] < a)', 'bool(r["delta_pct"] > 0 and r["p_dm"] < a)'),
    ("d = ls[h] - ls[b]", "d = ls[b] - ls[h]"),
    ('qlike_h=r["qlike_h"]', 'qlike_h=float(np.mean([ls[h][np.asarray(tp.year) == y].mean() for y in sorted(set(tp.year))]))'),            # № 160
    ('delta_pct=r["delta_pct"])', 'delta_pct=-r["delta_pct"])'),
])
def test_row_mutants_are_caught(monkeypatch, old, new):
    m = mutant("w15_eval", old, new)
    ls, tp = _pair()
    ls["h"] = ls["h"] * np.where(tp.year == 2018, 1.2, 0.8)       # годы разного размера и разного уровня: среднее годовых ≠ среднее дат
    diffs = []
    for dp, p, spa in ((-1.0, 4e-4, 0.01), (-1.0, 0.05, 0.01), (-1.0, 0.0001, 0.2), (1.0, 4e-4, 0.01), (-1.0, 0.0457, 0.01)):
        _stub_row(monkeypatch, dp, p)
        _stub_spa(monkeypatch, spa)
        for blk in ("6а", "6б"):
            for N in (1, 1091):
                a, b = E.row("DR", blk, "t", "H", "h", "b", ls, tp, N, spa=True), m.row("DR", blk, "t", "H", "h", "b", ls, tp, N, spa=True)
                diffs.append({k: (a[k], b[k]) for k in a if k in b and a[k] != b[k] and not (a[k] != a[k] and b[k] != b[k])})
    assert any(diffs), "мутант не отличим от кода"


def test_row_qlike_is_date_mean_not_mean_of_years():
    ls, tp = _pair()
    ls["h"] = ls["h"] * np.where(tp.year == 2018, 1.2, 0.8)
    o = E.row("DR", "6а", "t", "H", "h", "b", ls, tp, 1091, spa=True)
    assert o["qlike_h"] == pytest.approx(ls["h"].mean(), abs=1e-15)
    assert o["qlike_h"] != pytest.approx(np.mean([ls["h"][tp.year == y].mean() for y in (2018, 2019)]), abs=1e-6)


# ---------- сборка: N из своего ключа, структура ----------

def test_world_has_blocks_and_own_n(res):
    m = res["main"]
    for x, N in (("DR", 1091), ("BD", 1100)):
        mm = m[m["team"] == x]
        assert set(mm["n_holm"]) == {N} and {"H-%s:U1n" % x, "H-%s:ctl" % x} <= set(mm["hypothesis"]) and (mm["block"] == "6а").sum() == 2
        assert all(h.startswith(("ref|", "ctl|", "num|", "H-")) for h in mm["hypothesis"])
        assert set(mm[mm["block"] == "6б-ч"]["base"]) == set(E.NUM_ONLY) and set(mm[mm["hypothesis"].str.startswith("ref|")]["base"]) == set(E.REFS)
    assert set(res["bound"]["n_holm"]) == {1091, 1100} and list(res["bound"]["N"]) == [1091, 1100]
    a6 = m[m["block"] == "6а"].iloc[0]
    assert a6["p_adj"] == pytest.approx(min(1.0, 1091 * a6["p_dm"]), abs=1e-12) and a6["base"] == W9
    assert res["info"] == {"DR": dict(main="W15-DR1", ctl="W15-DRr", N=1091), "BD": dict(main="W15-BD1", ctl="W15-BDx", N=1100)}


def test_compute_takes_n_from_each_key_mutant_typed_n_is_caught(tmp_path, monkeypatch, res):
    inps = res["_inps"]
    m = mutant("w15_eval", "data[x] = _team(x, inp)", "data[x] = _team(x, dict(inp, N=1100))")
    for mod in (E, m):
        monkeypatch.setattr(mod, "avail", lambda x, ps, cp: x in inps)
        monkeypatch.setattr(mod, "load", lambda x, ps: inps[x])
    ps = fake_paths(tmp_path)
    assert set(E.compute(ps)["bound"]["N"]) == {1091, 1100}
    assert list(m.compute(ps)["bound"]["N"]) == [1100, 1100]


def test_team_without_key_or_without_series_dir_is_absent(tmp_path):
    ps = fake_paths(tmp_path, {"S.W15.DR.eval": {}})
    assert E.avail("DR", ps, {"S.W15.DR.eval": {}}) is False                     # ключ есть, каталога нет
    d = ps.team_dir("DR")
    d.mkdir(parents=True)
    assert E.avail("DR", ps, {"S.W15.DR.eval": {}}) is False                     # каталог без parquet
    (d / "a.parquet").write_bytes(b"x")
    assert E.avail("DR", ps, {"S.W15.DR.eval": {}}) is True and E.avail("DR", ps, {}) is False and E.avail("BD", ps, {"S.W15.DR.eval": {}}) is False
    m = mutant("w15_eval", 'return C.eval_key(x, WAVE) in cp and d.is_dir() and any(d.glob("*.parquet"))', 'return C.eval_key(x, WAVE) in cp or (d.is_dir() and any(d.glob("*.parquet")))')
    assert m.avail("DR", ps, {}) is True                                          # мутант виден: без ключа считал бы


def test_team_refuses_wrong_main_control(res):
    inp = dict(res["_inps"]["DR"])
    inp["rows"] = [dict(role="main", id="W15-DR1"), dict(role="abl", id="W15-DRx")]
    with pytest.raises(SystemExit):
        E._team("DR", inp)
    m = mutant("w15_eval", "if x in CTL and ctl != CTL[x]:", "if False:")
    m._team("DR", inp)                                                            # мутант молча принимает


# ---------- границы ----------

def test_bound_row_known_answer(res):
    b = res["bound"].set_index("team").loc["DR"]
    assert (b["thr_3"], b["thr_4"], b["thr_5"]) == pytest.approx((THR[3], THR[4], THR[5]), abs=1e-9)
    assert b["A_K3"] == pytest.approx(4.5, abs=1e-8) and b["binding"] == "K3" and b["A_min"] == pytest.approx(b["A_K3"]) and b["A_K2"] > b["A_K3"]
    assert b["G_K2_w9"] == pytest.approx(3.388410, abs=1e-6) and b["G_K3_w9"] == pytest.approx(3.699712, abs=1e-6) and b["N"] == 1091
    assert b["L_min"] <= b["A_min"] and b["LN_min"] <= b["L_min"] and 0 < b["active_dates"] < 2198 and "0,85" in b["caution"]
    assert b["st_point_3"] and b["st_point_4"] and not b["st_point_5"]


def test_bound_2197_is_diagnostic_without_day_and_independent(res):
    inp = res["_inps"]["DR"]
    t = E._team("DR", inp)
    keep = np.asarray(t["tp"] != pd.Timestamp("2022-02-24"))
    assert keep.sum() == 2197
    ls2 = {k: np.asarray(t["ls"][k])[keep] for k in (W9, t["main"], "K2", "K3")}
    from models_v2.s18 import w15_bound as B
    a = B.adds(ls2, t["main"])
    b = res["bound"].set_index("team").loc["DR"]
    assert b["A_min_2197"] == pytest.approx(a["A_min"], abs=1e-12) and b["A_min_2197"] != b["A_min"] and "binding_2197" not in b.index and "N_2197" not in b.index
    for old, new in (("keep = np.asarray(tp != DAY)", "keep = np.asarray(tp == DAY) | True"), ("keep = np.asarray(tp != DAY)", "keep = np.asarray(tp != pd.Timestamp('2022-02-25'))")):
        bad = mutant("w15_eval", old, new).bound_rows("DR", t)
        assert bad["A_min_2197"] != pytest.approx(a["A_min"], abs=1e-9)


# ---------- годы / 24.02.2022 / без лучших дат ----------

def _years(res, x="DR"):
    return res["years"][res["years"]["team"] == x]


def test_years_identity_day_row_and_no_day(res):
    t = E._team("DR", res["_inps"]["DR"])
    y, n = _years(res), 2198
    day = np.asarray(t["tp"] == pd.Timestamp("2022-02-24"))
    assert day.sum() == 1
    for b in (W9, "K1", "K2", "K3", "W15-DRr"):
        lh, lb = t["ls"]["W15-DR1"], t["ls"][b]
        r = y[(y["base"] == b) & (y["item"] == "day_2022-02-24")].iloc[0]
        assert r["value"] == pytest.approx(float((lh - lb)[day].sum()) / n, abs=1e-15)
        assert r["contrib_pct"] == pytest.approx(100 * r["value"] / lb.mean(), abs=1e-12) and r["delta_pct"] == pytest.approx(100 * (lh.mean() / lb.mean() - 1), abs=1e-12)
        nd = y[(y["base"] == b) & (y["item"] == "no_day")].iloc[0]
        assert nd["n"] == 2197 and nd["delta_pct"] == pytest.approx(100 * (lh[~day].mean() / lb[~day].mean() - 1), abs=1e-12)
        per = y[(y["base"] == b) & (y["item"] == "period") & (y["note"] == "period")]
        assert per["contrib_pct"].sum() == pytest.approx(r["delta_pct"], abs=1e-9)           # Σ c_p = Δ
        gl = y[(y["base"] == b) & (y["item"] == "gain_loss")].set_index("key")["value"]
        assert gl["G"] == pytest.approx(-r["delta_pct"], abs=1e-9) and gl["G+"] - gl["G-"] == pytest.approx(gl["G"], abs=1e-12) and gl["G+"] >= 0 <= gl["G-"]


def test_no_top_g_is_ranked_by_compared_hybrid_gain(res):
    """«Без 22/110 лучших дат»: ранжирование по g = l_b − l_h ТОЙ ЖЕ пары (гибрид против своей базы); независимый расчёт."""
    t = E._team("DR", res["_inps"]["DR"])
    y = _years(res)
    for b in (W9, "K2", "W15-DRr"):
        lh, lb = t["ls"]["W15-DR1"], t["ls"][b]
        g = lb - lh
        for k in (22, 110):
            top = np.argsort(-g, kind="stable")[:k]
            kp = np.ones(2198, bool)
            kp[top] = False
            r = y[(y["base"] == b) & (y["item"] == "no_top_g") & (y["key"] == str(k))].iloc[0]
            assert r["n"] == 2198 - k and r["delta_pct"] == pytest.approx(100 * (lh[kp].mean() / lb[kp].mean() - 1), abs=1e-12) and "не тест" in r["note"]
    r22 = y[(y["base"] == "K2") & (y["item"] == "no_top_g") & (y["key"] == "22")].iloc[0]["delta_pct"]
    assert r22 > y[(y["base"] == "K2") & (y["item"] == "day_2022-02-24")].iloc[0]["delta_pct"]         # удаление лучших дат ухудшает


def test_years_mutants_ranking_and_threshold_are_caught(res):
    t = E._team("DR", res["_inps"]["DR"])
    good = pd.DataFrame(E.years_rows("DR", t))
    for old, new in (("order = np.argsort(-g, kind=\"stable\")", "order = np.argsort(-(t[\"ls\"][W9] - lh), kind=\"stable\")"),
                     ("order = np.argsort(-g, kind=\"stable\")", "order = np.argsort(g, kind=\"stable\")"),
                     ("g, dall, day = lb - lh,", "g, dall, day = lh - lb,")):
        try:
            bad = pd.DataFrame(mutant("w15_eval", old, new).years_rows("DR", t))
        except SystemExit:
            continue                                                                 # собственная проверка G⁺ − G⁻ = G поймала мутанта
        a, b = good[good["item"] == "no_top_g"]["delta_pct"].to_numpy(), bad[bad["item"] == "no_top_g"]["delta_pct"].to_numpy()
        assert not np.allclose(a, b, atol=1e-9, equal_nan=True)


def _near_zero_team():
    """main ≈ W9 в среднем (|Δ| < 0,10 %), но 24.02.2022 даёт вклад: доля дня в % нестабильна, абсолютный вклад — нет."""
    inp = inp_of("DR", "W15-DR1", "W15-DRr", 1091, 21, QW)
    L = inp["L"]
    day = np.asarray(inp["tp"] == pd.Timestamp("2022-02-24"))
    base = L[W9].copy()
    base[day] += 0.5
    L[W9] = base * (QW / base.mean())
    h = L[W9] * 1.0
    h[day] += 0.05
    L["W15-DR1"] = h * (QW * 1.0004 / h.mean())
    return E._team("DR", inp), day


def test_day_share_not_printed_when_delta_near_zero_but_absolute_is():
    t, day = _near_zero_team()
    y = pd.DataFrame(E.years_rows("DR", t))
    r = y[(y["base"] == W9) & (y["item"] == "day_2022-02-24")].iloc[0]
    assert abs(r["delta_pct"]) < 0.10 and r["note"] == "|Δ| < 0,10 % — доля нестабильна" and r["value"] == pytest.approx(float((t["ls"]["W15-DR1"] - t["ls"][W9])[day].sum()) / 2198, abs=1e-15)
    bad = pd.DataFrame(mutant("w15_eval", "if abs(dall) >= 0.10 else", "if True else").years_rows("DR", t))
    nb = bad[(bad["base"] == W9) & (bad["item"] == "day_2022-02-24")].iloc[0]["note"]
    assert nb.startswith("доля дня в Δ") and nb != r["note"]
    far = y[(y["base"] == "K3") & (y["item"] == "day_2022-02-24")].iloc[0]
    assert far["note"].startswith("доля дня в Δ, %")


def test_years_refuses_when_day_missing_or_identity_broken(res, monkeypatch):
    inp = dict(res["_inps"]["DR"])
    keep = np.asarray(inp["tp"] != pd.Timestamp("2022-02-24"))
    cut = dict(inp, rv=inp["rv"][keep], tp=inp["tp"][keep], d=inp["d"][keep], F={k: v[keep] for k, v in inp["F"].items()}, L={k: v[keep] for k, v in inp["L"].items()})
    with pytest.raises(SystemExit):
        E.years_rows("DR", E._team("DR", cut))
    monkeypatch.setattr(E.AY, "identity_gap", lambda y: 1.0)                       # тождество Σ c_p = Δ нарушено
    with pytest.raises(SystemExit):
        E.years_rows("DR", E._team("DR", inp))
    m = mutant("w15_eval", "if AY.identity_gap(yrs) > 1e-10:", "if AY.identity_gap(yrs) > 1e10:")
    m.AY = E.AY
    assert m.years_rows("DR", E._team("DR", inp))                                   # мутант без проверки молча проходит — виден этим тестом


# ---------- 6в, сверка с оценщиком ----------

def test_cross_row_tw_against_drr_and_refusal(res, monkeypatch):
    inps = dict(res["_inps"])
    inps["TW"] = inp_of("TW", "W15-TW1", "", 1091, 31, QW - 0.04 * QK3)
    inps["TW"]["rows"].append(dict(role="abl", id="W15-TW0"))
    inps["TW"]["L"]["W15-TW0"] = inps["TW"]["L"]["S-RCK"]
    inps["TW"]["F"]["W15-TW0"] = inps["TW"]["F"]["S-RCK"]
    data = {x: E._team(x, inps[x]) for x in ("DR", "TW")}
    monkeypatch.setattr(E.T, "spa_blocks", lambda ls, fam: {fam[0][2]: (None, {"p_c": 0.3})})
    r = E._cross("TW", data)
    assert len(r) == 1 and r[0]["block"] == "6в" and r[0]["base"] == "W15-DRr" and r[0]["series"] == "W15-TW1" and r[0]["hypothesis"] == "H-TW:ctl" and r[0]["n_holm"] == 1091
    lh, lb = data["TW"]["ls"]["W15-TW1"], data["DR"]["ls"]["W15-DRr"]
    assert r[0]["delta_pct"] == pytest.approx(100 * (lh.mean() / lb.mean() - 1), abs=1e-12)
    assert E._cross("DR", data) == [] and E._cross("TW", {"TW": data["TW"]}) == []
    data["TW"]["rv"] = data["TW"]["rv"] * 1.0000001
    with pytest.raises(SystemExit):
        E._cross("TW", data)


def _stats_csv(ps, x, rows, scale_p=1.0):
    recs = []
    for r in rows:
        if r["block"] != "6а":
            continue
        recs.append(dict(kind="main", hypothesis=("ref|%s|%s" % (r["series"], W9)) if r["base"] == W9 else "main-row", series=r["series"], base=r["base"], qlike_h=r["qlike_h"], qlike_b=r["qlike_b"],
                         delta_pct=r["delta_pct"], p_dm=r["p_dm"] * scale_p, lo90=r["lo90_pct"], hi90=r["hi90_pct"]))
    ps.team_rep(x).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_csv(ps.team_rep(x) / "EVAL_STATS.csv", index=False, float_format="%.17g")


def test_tie_with_evaluator_rows_12_digits(res, tmp_path):
    ps = fake_paths(tmp_path)
    t = E._team("DR", res["_inps"]["DR"])
    rows = E._rows_team("DR", t)
    E._tie("DR", t, rows, ps)                                                      # файла нет — не сверяет
    _stats_csv(ps, "DR", rows)
    E._tie("DR", t, rows, ps)                                                      # совпало
    _stats_csv(ps, "DR", rows, scale_p=1 + 3e-9)
    with pytest.raises(SystemExit):
        E._tie("DR", t, rows, ps)
    _stats_csv(ps, "DR", rows[:1])
    with pytest.raises(SystemExit):
        E._tie("DR", t, rows, ps)                                                  # нет строки оценщика для ctl
    m = mutant("w15_eval", 'if "%.12g" % r[a] != "%.12g" % float(e[b]):', 'if "%.6g" % r[a] != "%.6g" % float(e[b]):')
    _stats_csv(ps, "DR", rows, scale_p=1 + 3e-9)
    m._tie("DR", t, rows, ps)                                                      # мутант не видит расхождения на 9-й цифре


# ---------- тексты, запись, --check ----------

def test_texts_header_status_sha_n_and_precision(res):
    tx = E.texts(res)
    assert set(tx) == {"W15_MAIN.csv", "W15_BOUND.csv", "W15_YEARS.csv"}
    sha = E.sha_text("w15_bound.py", "w15_eval.py")
    for n, s in tx.items():
        h = [ln for ln in s.splitlines() if ln.startswith("#")]
        assert len(h) == 3 and "не независимое подтверждение" in h[0] and sha in h[1] and "[1091, 1100]" in h[1] and "ab" * 32 in h[2] and "D_M 2198" in h[1]
        assert E.MAIN_V in tx["W15_MAIN.csv"].splitlines()[0] and E.BOUND_V in tx["W15_BOUND.csv"].splitlines()[0] and E.YEARS_V in tx["W15_YEARS.csv"].splitlines()[0]
        body = pd.read_csv(__import__("io").StringIO(s), comment="#")
        assert len(body) > 0
        for tok in re.findall(r"(?<![\w.])-?\d+\.\d+(?![\w.])", s.split("\n", 3)[3]):
            assert len(tok.replace("-", "").replace(".", "").lstrip("0")) <= 12, tok                 # 12 значащих цифр
    assert pd.read_csv(__import__("io").StringIO(tx["W15_BOUND.csv"]), comment="#")["thr_3"][0] == pytest.approx(THR[3], abs=1e-11)


def _patch_compute(monkeypatch, res, mod=E):
    monkeypatch.setattr(mod, "compute", lambda ps=None: res)


def _shas(ps):
    return {p.name: p.read_bytes() for p in (ps.ckpt, ps.trials)}


def test_write_atomic_only_three_files_and_check_roundtrip(tmp_path, monkeypatch, res):
    _patch_compute(monkeypatch, res)
    ps = fake_paths(tmp_path)
    before = _shas(ps)
    E.write_tables(ps)
    assert sorted(p.name for p in ps.rep.iterdir()) == ["W15_BOUND.csv", "W15_MAIN.csv", "W15_YEARS.csv"] and _shas(ps) == before
    assert E.check_tables(ps) == []


def test_check_detects_substituted_number_missing_file_and_never_writes(tmp_path, monkeypatch, res):
    _patch_compute(monkeypatch, res)
    ps = fake_paths(tmp_path)
    E.write_tables(ps)
    f = ps.rep / "W15_MAIN.csv"
    txt = f.read_text(encoding="utf-8")
    m = re.search(r"\n(?!#)[^\n]*?,(\d\.\d{4,})", txt)
    f.write_text(txt.replace(m.group(1), m.group(1)[:-1] + ("0" if m.group(1)[-1] != "0" else "1"), 1), encoding="utf-8")
    tampered = f.read_text(encoding="utf-8")
    bad = E.check_tables(ps)
    assert any("W15_MAIN.csv" in b for b in bad) and f.read_text(encoding="utf-8") == tampered           # нашёл и не переписал
    (ps.rep / "W15_YEARS.csv").unlink()
    assert any("W15_YEARS.csv" in b for b in E.check_tables(ps)) and not (ps.rep / "W15_YEARS.csv").exists()
    mut = mutant("w15_eval", "    before, res = _hashes(ps), compute(ps)\n    bad = []", "    before, res = _hashes(ps), compute(ps)\n    write_tables(ps)\n    bad = []")       # № 123: --check пишет
    _patch_compute(monkeypatch, res, mut)
    mut.check_tables(ps)
    assert (ps.rep / "W15_YEARS.csv").exists()                                   # мутант пересоздал файл — тест «не пишет» его ловит


def test_check_and_write_detect_checkpoint_change(tmp_path, monkeypatch, res):
    ps = fake_paths(tmp_path)

    def touching(p=None):
        ps.ckpt.write_text('{"x": 1}', encoding="utf-8")
        return res
    monkeypatch.setattr(E, "compute", touching)
    with pytest.raises(SystemExit, match="до записи"):
        E.write_tables(ps)
    assert list(ps.rep.glob("W15_*")) == [] and not list(ps.rep.glob("*.tmp"))          # ни одной таблицы (№ 174)
    ps.ckpt.write_text("{}", encoding="utf-8")
    mu = mutant("w15_eval",'    if _hashes(ps) != before:                                    # до первой записи (№ 174)\n        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились во время расчёта — отказ до записи")\n', "")
    monkeypatch.setattr(mu, "compute", touching)
    with pytest.raises(SystemExit):
        mu.write_tables(ps)
    assert len(list(ps.rep.glob("W15_*"))) == 3                                          # мутант «запись до сверки» оставил таблицы
    for f in ps.rep.glob("W15_*"):
        f.unlink()
    ps.ckpt.write_text("{}", encoding="utf-8")
    assert any("CHECKPOINT" in b for b in E.check_tables(ps))


def test_main_dispatch(monkeypatch, capsys):
    monkeypatch.setattr(E, "write_tables", lambda *a: None)
    monkeypatch.setattr(E, "check_tables", lambda *a: [])
    assert E.main(["--write"]) == 0 and E.main(["--check"]) == 0 and "OK" in capsys.readouterr().out and E.main([]) == 2 and E.main(["--x"]) == 2
    monkeypatch.setattr(E, "check_tables", lambda *a: ["плохо"])
    assert E.main(["--check"]) == 1


# ---------- число вписано в генератор (№ 151) ----------

def typed_numbers(src: str) -> list:
    """Литералы, похожие на результат: float с ≥ 4 значащими цифрами / «3,0097» в строках. Служебные (1e-10, 0.05, 0.10, 0.01) допустимы."""
    bad = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Constant) and isinstance(n.value, float) and len(("%.10g" % n.value).replace("-", "").replace(".", "").lstrip("0").split("e")[0]) >= 4 and n.value > 1e-6:
            bad.append(n.value)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.search(r"(?<![\d.,])\d[.,]\d{4,}", n.value):
            bad.append(n.value)
    return bad


def test_no_result_numbers_typed_into_generator_and_scanner_catches_mutants():
    assert typed_numbers(SRC.read_text(encoding="utf-8")) == []
    for tail in ('x = 0.204812', 'x = "A_K2 = 3,0097"'):
        assert typed_numbers(SRC.read_text(encoding="utf-8") + "\n" + tail)
