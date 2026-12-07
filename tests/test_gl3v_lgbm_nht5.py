"""В29-T19E: смеси видов h5 теста 2019 (28 кандидатов), выбор по валидации 2018, одноразовая команда теста. Синтетика; сеть и настоящие данные не читаются."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common.data import TICKERS
from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_nh5 import fit as fit5, spec as S5
from models_v2.gl3v.lgbm_nhs import layer as slayer
from models_v2.gl3v.lgbm_nht import chain, guard as gt
from models_v2.gl3v.lgbm_nht5 import __main__ as cli, members, mix, spec, t19, val18
from models_v2.gl3v.lgbm_nhv import guard, h5v, spec as Sv

SP = {"boost": "gbdt", "hp": {"min_split_gain": 0.0, "min_child_samples": 20, "num_leaves": 8, "max_depth": 4}, "hp_by_year": {}, "metric": "l2", "ntrees": None, "split": "P", "esy": 2,
      "refit": None, "perm": None, "feat": "pit_med"}
NT = 12
SEEDS = (42, 43)


@pytest.fixture(autouse=True)
def short_ensembles(monkeypatch):
    monkeypatch.setattr(fit5, "CFG", fit5.gbm.LCfg(NT, "fit", S5.REFIT, S5.GROUP, S5.SEEDS))


def world(seed: int = 0):
    """Панель 17 бумаг 2016-01…2020-01 (h = 5): (sp, пары pr, F15, ln y, опора m, якоря). Строки 2019 года есть в панели."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-01-04", "2020-01-31")
    parts = []
    for t in TICKERS:
        lv = np.zeros(len(days))
        for i in range(1, len(days)):
            lv[i] = 0.9 * lv[i - 1] + 0.3 * rng.standard_normal()
        d = pd.DataFrame({"date": days, "ticker": t, "rv": np.exp(lv - 8.0)})
        d["tp"], d["y"] = d["date"].shift(-5), d["rv"].shift(-5)
        parts.append(d)
    P = pd.concat(parts, ignore_index=True)
    pr = P.dropna(subset=["tp"]).reset_index(drop=True)
    Xs = np.column_stack([np.log(pr["rv"])] + [rng.standard_normal(len(pr)) for _ in range(14)])
    m = pd.DataFrame({"ticker": pr["ticker"], "date": pr["date"], "f": pr["rv"].to_numpy() * np.exp(0.1 * rng.standard_normal(len(pr))), "repl": False, "rannij": 0,
                      "t_max": pr["date"] - pd.Timedelta(days=1), "tp_max": pr["date"] - pd.Timedelta(days=1)})
    for c in ("v_den", "v_nedelya", "v_mesyac", "v_skachok"):
        m[c] = 0.1 * rng.random(len(pr))
    return SP, pr, Xs, np.log(pr["y"].to_numpy() + 1e-10), m, chain.anchors_of(P[["date", "ticker", "rv"]])


@pytest.fixture(scope="module")
def W():
    return world()


@pytest.fixture
def MEM(W):
    return {v: members.member(W, v, test=False, seeds=SEEDS) for v in spec.MEMBERS}


def frame(g, n=None, seed=0):
    n = len(g)
    return pd.DataFrame({"date": pd.bdate_range("2018-01-03", periods=n), "ticker": "T", "rv": 1.0, "tp": pd.bdate_range("2018-01-10", periods=n), "G": np.asarray(g, float)})


# ---- список кандидатов и правило выбора ----------------------------------------------------------------------------------------------------------------------
def test_28_candidates_14_mixes_each_with_and_without_s():
    cs = spec.candidates()
    assert len(cs) == 28 and len({c.name for c in cs}) == 28 and len({c.members for c in cs}) == 14
    assert ("N",) not in {c.members for c in cs} and all(set(c.members) - {"N"} for c in cs)
    assert sum(c.s for c in cs) == 14 and cs[0].name == "P" and cs[1].name == "P_S" and cs[-1].name == "N+P+O+PO_S"
    assert spec.by_name("N+P+PO_S").members == ("N", "P", "PO") and spec.by_name("N+P+PO_S").s


def _scores(**kw):
    sc = {c.name: 1.0 for c in spec.candidates()}
    sc.update(kw)
    return sc


def test_rule_smallest_and_ties_prefer_fewer_members_then_no_s():
    assert spec.select(_scores(**{"N+O": 0.5})).name == "N+O"
    assert spec.select(_scores(**{"N+P+O": 0.5, "P+O": 0.5004})).name == "P+O"  # в пределах 0,1 %: меньше членов
    assert spec.select(_scores(**{"P_S": 0.5, "P": 0.5004})).name == "P"  # одинаково членов: без S раньше
    assert spec.select(_scores(**{"N+P+O+PO_S": 0.5, "P+O": 0.5006})).name == "N+P+O+PO_S"  # разность больше 0,1 % — не равны
    assert spec.select(_scores(**{"O_S": 0.5, "PO_S": 0.4999})).name == "PO_S"  # равны по членам и S — меньшая М17
    with pytest.raises(ValueError):
        spec.select({"P": 1.0})


# ---- известный ответ смеси -------------------------------------------------------------------------------------------------------------------------------------
def test_mix_known_answer_geometric_mean_and_single_member_bitwise():
    a, b, c = frame([1.0, 4.0, 9.0]), frame([4.0, 1.0, 1.0]), frame([2.0, 2.0, 27.0])
    assert np.allclose(mix.mix_ln([a, b]), [2.0, 2.0, 3.0], rtol=1e-14)
    assert np.allclose(mix.mix_ln([a, b, c]), [(1 * 4 * 2) ** (1 / 3), (4 * 1 * 2) ** (1 / 3), (9 * 1 * 27) ** (1 / 3)], rtol=1e-14)
    assert (mix.mix_ln([a]) == a["G"].to_numpy()).all()


def test_mix_goes_seed_to_seed_and_refuses_misaligned_members():
    per = {"P": [frame([1.0, 1.0]), frame([16.0, 16.0])], "O": [frame([4.0, 4.0]), frame([1.0, 1.0])]}
    cand = spec.Cand(("P", "O"), False)
    assert np.allclose(mix.candidate_frame(cand, per, 0, None)["G"], 2.0) and np.allclose(mix.candidate_frame(cand, per, 1, None)["G"], 4.0)
    bad = {"P": per["P"], "O": [frame([4.0, 4.0]).iloc[::-1].reset_index(drop=True)] * 2}
    with pytest.raises(mix.MixError):
        mix.candidate_frame(cand, bad, 0, None)


def _s_world(n=150):
    d = pd.bdate_range("2018-01-03", periods=n)
    return pd.DataFrame({"date": d, "ticker": "T", "rv": 1.0, "tp": d.shift(5), "G": 3.0}), pd.DataFrame({"ticker": "T", "date": d, "hj": 1.0})


def test_layer_s_known_answer_perfect_har_gets_weight_one_after_60_closed_pairs():
    base, hj = _s_world()
    out = mix.candidate_frame(spec.Cand(("P",), True), {"P": [base]}, 0, hj)
    n_closed = np.minimum(np.arange(len(base)) + 1 - 5, len(base))
    early, late = n_closed < 60, n_closed >= 61
    assert (out.loc[early, "w"] == 0).all() and (out.loc[early, "G"] == 3.0).all()  # меньше 60 закрытых пар — w = 0
    assert (out.loc[late, "w"] == 1.0).all() and np.allclose(out.loc[late, "G"], 1.0, rtol=1e-12)
    with pytest.raises(mix.MixError):
        mix.candidate_frame(spec.Cand(("P",), True), {"P": [base]}, 0, hj.assign(hj=np.nan))


# ---- смесь из одного члена P = ряд P; члены = ряды lgbm_nhv ---------------------------------------------------------------------------------------------
def test_single_member_p_equals_nhv_series_p_bitwise(W, MEM):
    ref = h5v.run_view(W, "P", seeds=SEEDS)["frames"]
    for i in range(len(SEEDS)):
        assert (MEM["P"]["val"][i]["G"].to_numpy() == ref[i]["G"].to_numpy()).all()
    hj = mix.hj_of(W[4])
    got = mix.candidate_frames(spec.by_name("P"), {v: d["val"] for v, d in MEM.items()}, hj)
    assert mix.m17(got) == chain.m17(ref, "G")
    for v in ("N", "O", "PO"):
        r = h5v.run_view(W, v, seeds=(42,))["frames"][0]
        assert (MEM[v]["val"][0]["G"].to_numpy() == r["G"].to_numpy()).all()


def test_all_28_candidates_score_on_2018_rows_only_and_rows_equal_across_members(W, MEM):
    sc = val18.score_all(MEM, mix.hj_of(W[4]))
    assert len(sc) == 28 and all(np.isfinite(v["m17"]) and v["rows"] > 3000 for v in sc.values())
    keys = [tuple(MEM[v]["val"][0][["date", "ticker"]].itertuples(index=False, name=None)) for v in spec.MEMBERS]
    assert all(k == keys[0] for k in keys) and pd.to_datetime(MEM["N"]["val"][0]["date"]).dt.year.eq(2018).all()
    assert all(sc[c.name]["w_mean"] == 0.0 for c in spec.candidates() if not c.s)


# ---- мутант: в выбор попала строка 2019 года -------------------------------------------------------------------------------------------------------------------
def _perturb_late_targets(W):
    sp, pr, Xs, y, m, A = W
    late = (pr["tp"] > "2018-12-31").to_numpy()
    y2, pr2 = y.copy(), pr.copy()
    y2[late] += 3.0
    pr2.loc[late, "y"] = pr.loc[late, "y"].to_numpy() * np.exp(3.0)
    return sp, pr2, Xs, y2, m, A


def test_validation_scores_do_not_depend_on_targets_after_2018(W, MEM):
    sc0 = val18.score_all(MEM, mix.hj_of(W[4]))
    W2 = _perturb_late_targets(W)
    per2 = {v: members.member(W2, v, test=False, seeds=SEEDS) for v in spec.MEMBERS}
    sc2 = val18.score_all(per2, mix.hj_of(W2[4]))
    assert all(sc0[k]["m17"] == sc2[k]["m17"] for k in sc0)


def test_mutant_2019_row_in_selection_is_caught(W, monkeypatch):
    orig = members.predict_year
    monkeypatch.setattr(members, "predict_year", lambda pr, D, mod, year: orig(pr, D, mod, 2019))  # мутант: прогноз строк 2019 вместо 2018 года
    with pytest.raises((guard.GuardError, gt.GuardError)):  # фильтр пула снимает всё: пусто — отказ
        members.member(W, "N", test=False, seeds=(42,))
    monkeypatch.setattr(chain, "pool_of", lambda pred: pred)  # и без фильтра пула — вторая охрана (`check_val`)
    with pytest.raises(guard.GuardError):
        members.member(W, "N", test=False, seeds=(42,))
    late = W[1][W[1]["date"] >= "2019-01-01"].head(10)
    with pytest.raises(guard.GuardError):
        guard.check_val(late, "оценка")


# ---- мутант: вес S увидел незакрытую пару ---------------------------------------------------------------------------------------------------------------------
def _s_noise(seed=3, n=400):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2018-01-03", periods=n)
    rv = np.exp(0.5 * rng.standard_normal(n))
    return d, d.shift(5), rv, rv * np.exp(0.6 * rng.standard_normal(n)), rv * np.exp(0.25 * rng.standard_normal(n))


def test_s_weight_of_date_ignores_targets_closing_after_it_and_mutant_is_caught(monkeypatch):
    d, tp, rv, F, hj = _s_noise()
    d0 = d[75]
    w0, _ = slayer.weights(d, tp, rv, F, hj)
    rv2 = np.where(tp > d0, F, rv)  # цели, закрывающиеся позже d0, подменены на прогноз F (для них он безошибочен)
    w1, _ = slayer.weights(d, tp, rv2, F, hj)
    assert (w0[d <= d0] == w1[d <= d0]).all() and len(set(w0)) > 1
    monkeypatch.setattr(slayer, "make_pairs", lambda date, tp_, y, frozen=False: Ly.Pairs(date, tp_ - pd.Timedelta(days=30), y))  # мутант: пара считается закрытой на 30 дней раньше
    m0, _ = slayer.weights(d, tp, rv, F, hj)
    m1, _ = slayer.weights(d, tp, rv2, F, hj)
    assert (m0[d <= d0] != m1[d <= d0]).any()


# ---- мутант: обучающая пара с целью в 2018 году -----------------------------------------------------------------------------------------------------------------
def test_training_pairs_end_2017_and_mutant_2018_is_caught(W, monkeypatch):
    pr = W[1]
    idx = h5v.train_idx(pr)
    assert len(idx) > 1000 and pr.loc[idx, "tp"].max() <= pd.Timestamp("2017-12-31")
    monkeypatch.setattr(Sv, "TRAIN_END", pd.Timestamp("2018-12-31"))
    with pytest.raises(guard.GuardError):
        members.member(W, "N", test=False, seeds=(42,))
    monkeypatch.setattr(h5v, "train_idx", lambda p: p.index[pd.to_datetime(p["tp"]) <= pd.Timestamp("2018-06-30")].to_numpy())
    with pytest.raises(guard.GuardError):
        members.member(W, "P", test=False, seeds=(42,))


# ---- команда теста: замок, разрешение, сухой прогон, отказ ------------------------------------------------------------------------------------------------
def _paths(tmp_path, allow=None, sha=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    vc = tmp_path / "VOROTA.csv"
    rows = ["candidate,status,code_sha256,date,note"] + ([f"{spec.gate_id(allow)},разрешено,{sha},2026-12-07,тест"] if allow else [])
    vc.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return t19.Paths(vorota_csv=vc, out=tmp_path / "out")


def _boom(ext, log):
    raise AssertionError("данные читались")


def test_t19_refuses_without_row_wrong_sha_opened_p_and_unknown_and_reads_nothing(tmp_path):
    P = _paths(tmp_path)
    for name in ("N+P", "P", "X+Y"):
        with pytest.raises(t19.Refusal):
            t19.run(name, tmp_path, P=P, loader=_boom, sha="s1")
    P2 = _paths(tmp_path, "N+P", "other")
    with pytest.raises(t19.Refusal, match="sha256"):
        t19.run("N+P", tmp_path, P=P2, loader=_boom, sha="s1")
    P3 = _paths(tmp_path, "P", "s1")
    with pytest.raises(t19.Refusal, match="уже открыт"):
        t19.run("P", tmp_path, P=P3, loader=_boom, sha="s1")
    assert not (tmp_path / "out").exists()


@pytest.fixture
def no_table(monkeypatch):
    monkeypatch.setattr(t19, "table_value", lambda name: None)


def test_t19_runs_once_on_synthetic_lock_blocks_repeat_and_failure_keeps_lock(tmp_path, W, monkeypatch, no_table):
    P = _paths(tmp_path, "N+P_S", "s1")
    res = t19.run("N+P_S", tmp_path, P=P, loader=lambda e, log: W, sha="s1")
    assert res["rows_test"] > 3000 and np.isfinite(res["m17_t19"]) and np.isfinite(res["m17_val18"]) and P.lock("N+P_S").exists() and P.series("N+P_S").exists()
    assert json.loads(P.result("N+P_S").read_text())["candidate"] == "H5-T2.N+P_S.t19"
    with pytest.raises(t19.Refusal):
        t19.run("N+P_S", tmp_path, P=P, loader=lambda e, log: W, sha="s1")
    P4 = _paths(tmp_path / "b", "O", "s1")
    with pytest.raises(RuntimeError):
        t19.run("O", tmp_path, P=P4, loader=lambda e, log: (_ for _ in ()).throw(RuntimeError("сбой")), sha="s1")
    assert P4.lock("O").exists() and P4.abort("O").exists()


def test_t19_validation_part_equals_val18_series_and_series_hold_2018_and_2019(tmp_path, W, monkeypatch, no_table):
    P = _paths(tmp_path, "P+O", "s1")
    res = t19.run("P+O", tmp_path, P=P, loader=lambda e, log: W, sha="s1")
    per = {v: members.member(W, v, test=False) for v in ("P", "O")}
    want = mix.m17(mix.candidate_frames(spec.by_name("P+O"), {v: d["val"] for v, d in per.items()}, mix.hj_of(W[4])))
    assert res["m17_val18"] == want
    ser = pd.read_parquet(P.series("P+O"))
    assert set(pd.to_datetime(ser["date"]).dt.year) == {2018, 2019}


def test_dry_run_removes_2019_computes_no_2019_loss_and_takes_no_lock(tmp_path, W, monkeypatch, no_table):
    monkeypatch.setattr(t19, "evaluate_test", lambda *a, **k: (_ for _ in ()).throw(AssertionError("потери 2019 года")))
    P = _paths(tmp_path)
    seen = {}
    orig = members.member
    monkeypatch.setattr(members, "member", lambda W_, v, test=False, seeds=SEEDS: (seen.setdefault("max", pd.to_datetime(W_[1]["date"]).max()), orig(W_, v, test, seeds))[1])
    r = t19.run("N+P", tmp_path, dry=True, P=P, loader=lambda e, log: W, sha="s1")
    assert seen["max"] <= pd.Timestamp("2018-12-31") and r["rows_2019_removed_from_memory"] > 0 and r["rows_2019_without_opora"] == 0 and r["loss_2019_computed"] is False
    assert set(r["val"]) == {"N+P", "N+P_S"} and not P.lock("N+P").exists() and P.dry("N+P").exists()


def test_cli_unknown_flag_rc2_and_refusal_rc3_without_writing():
    with pytest.raises(SystemExit) as e:
        cli.main(["--t19", "--cand", "N+P", "--bogus"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        cli.main(["--t19"])
    assert e.value.code == 2
    assert cli.main(["--t19", "--cand", "N+P", "--data-root", "/nonexistent"]) == 3
    assert not list(spec.OUT.glob("GATE_STARTED.H5-T2.N+P.t19.lock"))


def test_table_width_and_rule_line():
    res = {"cands": {c.name: {"m17": 0.4 + 0.001 * i, "rows": 1, "w_mean": 0.0} for i, c in enumerate(spec.candidates())}, "pick": "P"}
    df, text = val18.table(res)
    assert len(df) == 28 and val18.width_ok(text) and "по правилу: P" in text and text.count("\n| ") >= 28


# ---- Т82 (Л-037): вес S в прогоне теста 2019 заморожен на 31.12.2018 -----------------------------------------------------------------------------------------
def _t82_world(spoil: bool):
    rng = np.random.default_rng(7)
    d = pd.bdate_range("2018-01-03", periods=420)
    y19 = d.year == 2019
    fs, hs = [], []
    for t in TICKERS:
        rv = np.exp(0.5 * rng.standard_normal(len(d)))
        G = rv * np.exp(0.5 * rng.standard_normal(len(d)))
        hj = rv * np.exp(0.5 * rng.standard_normal(len(d)))  # шум равный — вес слоя промежуточный и меняется по датам
        if spoil:
            rv = np.where(y19, hj, rv)  # цели 2019 года подменены на прогноз HAR-J (для него он безошибочен)
        fs.append(pd.DataFrame({"date": d, "ticker": t, "rv": rv, "tp": d.shift(5), "G": G}))
        hs.append(pd.DataFrame({"ticker": t, "date": d, "hj": hj}))
    f, h = pd.concat(fs, ignore_index=True), pd.concat(hs, ignore_index=True)
    yy = f["date"].dt.year == 2019
    per = {"P": {"val": [f[~yy].reset_index(drop=True)], "test": [f[yy].reset_index(drop=True)]}}
    return per, h, d


def test_t82_s_weight_in_2019_is_frozen_at_end_2018_and_ignores_2019_targets():
    c = spec.Cand(("P",), True)
    per, hj, d = _t82_world(False)
    ev = t19.evaluate_test(c, per, hj)
    fr = ev["frames"][0]
    yr = pd.to_datetime(fr["date"]).dt.year.to_numpy()
    w19, w18 = fr.loc[yr == 2019, "w"].to_numpy(), fr.loc[yr == 2018, "w"].to_numpy()
    assert len(set(w19)) == 1 and len(set(w18)) > 1 and w19[0] > 0  # один вес на 2019 год, не нулевой, PIT у 2018
    assert (fr.loc[yr == 2019, "w"].to_numpy() == fr.loc[fr["date"] == fr.loc[yr == 2018, "date"].max(), "w"].iloc[0]).all()  # равен весу на последнюю дату 2018 года
    ev2 = t19.evaluate_test(c, _t82_world(True)[0], hj)
    assert (ev2["frames"][0]["w"].to_numpy() == fr["w"].to_numpy()).all()
