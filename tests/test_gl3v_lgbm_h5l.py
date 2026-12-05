"""Лист В20-H5L (`models_v2/gl3v/lgbm_h5l`): синтетика + мутанты. Сети и реальных данных нет (обучения — на малой синтетической панели)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h5a import layer as HL
from models_v2.gl3v.lgbm_h5b import judge, train as T5
from models_v2.gl3v.lgbm_h5c import fit as F5C, inputs as I5C, spec as S5C
from models_v2.gl3v.lgbm_h5l import __main__ as cli, checks, fit, frames, spec, tables, target
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.upr8 import gbm

TICKERS = list(data.TICKERS)
DATES = pd.bdate_range("2014-06-09", "2020-12-31")


SMALL = ("AFLT", "HYDR", "IRAO", "LKOH", "MTLR", "SBER")  # обучающие тесты — на 6 бумагах (быстро); тесты строк приёма и теста 2019 — на всех 17


def synth_panel(tickers=TICKERS, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for k, t in enumerate(tickers):
        n = len(DATES)
        rv = np.exp(-8 + 0.1 * k + rng.normal(0, 0.5, n))
        parts.append(pd.DataFrame({"date": DATES, "ticker": t, "rv": rv}))
    return pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def W():
    P = synth_panel(SMALL)
    P["rv_pit"] = P["rv"]
    P["y"], P["tp"] = P.groupby("ticker")["rv"].shift(-5), P.groupby("ticker")["date"].shift(-5)
    pr = P[P["y"].notna()].reset_index(drop=True)
    X15 = np.random.default_rng(5).normal(size=(len(pr), 15))
    X15[:, 0] = np.log(pr["rv_pit"].to_numpy())
    win = {w: target.attach_window(pr, P, *w) for w in spec.WINDOWS}
    excl = np.zeros(len(pr), bool)
    excl[pr.index[(pr["ticker"] == "IRAO") & (pr["date"] >= "2014-12-10")][:23]] = True
    return fit.World(P, pr, X15, np.log(pr["y"].to_numpy() + 1e-10), win, excl)


# ---- цель окна: известный ответ вручную, мутанты ---------------------------------------------------------------------------------
def test_window_target_known_answer_by_hand_and_tickers_do_not_mix():
    d = pd.bdate_range("2020-01-01", periods=12)
    rv = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], float)
    P = pd.concat([pd.DataFrame({"date": d, "ticker": "AFLT", "rv": rv}), pd.DataFrame({"date": d, "ticker": "SBER", "rv": rv * 100})], ignore_index=True)
    c = target.window_columns(P, 3, 7)
    a = c[c["ticker"] == "AFLT"].reset_index(drop=True)
    for t in range(12):
        if t + 7 < 12:
            assert np.isclose(a.loc[t, "yw"], np.mean(np.log(rv[t + 3:t + 8] + 1e-10))) and a.loc[t, "tpw"] == d[t + 7]
        else:
            assert np.isnan(a.loc[t, "yw"]) and pd.isna(a.loc[t, "tpw"])  # окно выходит за ряд бумаги — пусто, а не соседняя бумага
    s = c[c["ticker"] == "SBER"].reset_index(drop=True)
    assert np.isclose(s.loc[0, "yw"], np.mean(np.log(rv[3:8] * 100 + 1e-10)))
    assert np.isclose(a.loc[0, "yw"], np.mean(np.log(rv[3:8]))) and not np.isclose(a.loc[0, "yw"], np.log(rv[5]))  # это не ln RV(t+5)


def test_attach_window_aligns_with_pairs_by_key(W):
    yw, tpw = W.win[(3, 7)]
    assert len(yw) == len(W.pr) == len(tpw) and np.isnan(yw).sum() > 0
    i = 4321
    t, d = W.pr["ticker"].iloc[i], W.pr["date"].iloc[i]
    own = W.P[W.P["ticker"] == t].reset_index(drop=True)
    j = own.index[own["date"] == d][0]
    assert np.isclose(yw[i], np.log(own["rv"].to_numpy()[j + 3:j + 8] + 1e-10).mean()) and tpw[i] == own["date"].to_numpy()[j + 7]


def test_chain_rows_are_closed_by_t_plus_7_not_t_plus_5_and_mutant_is_caught(W, monkeypatch):
    sp, cfg, A = T5.gf_spec(), spec.CONFIGS["H5-62"], 2019
    rows, info = fit.train_rows(cfg, W, A, sp)
    yw, tpw = W.win[(3, 7)]
    edge = info["edge"]
    assert edge == pd.Timestamp(2016, 12, 31) and target.closure_problems(rows, tpw, edge) == []
    base, _ = F5C.fit_rows(W.pr, A, sp, np.zeros(len(W.pr), bool))
    assert W.pr.loc[base, "tp"].max() <= edge  # у базы закрыт t+5
    late = base[tpw[base] > np.datetime64(edge)]
    assert len(late) > 0 and info["n_window_dropped"] >= len(late) and len(rows) == len(base) - info["n_window_dropped"]  # строки t+5 закрыт, t+7 нет — сняты
    assert W.pr.loc[late, "tp"].max() <= edge  # именно такие строки: по t+5 они «закрыты» и прошли бы мутант
    monkeypatch.setattr(target, "window_rows", lambda fit_, yw_, tpw_, edge_: (fit_, 0))  # мутант «закрытие по t+5»
    with pytest.raises(AssertionError):
        fit.train_rows(cfg, W, A, sp)


def test_closure_problems_flags_late_and_empty_window_rows():
    tpw = np.array(["2016-12-30", "2017-01-03", "NaT"], dtype="datetime64[ns]")
    bad = target.closure_problems(np.array([0, 1, 2]), tpw, pd.Timestamp(2016, 12, 31))
    assert len(bad) == 2 and target.closure_problems(np.array([0]), tpw, pd.Timestamp(2016, 12, 31)) == []


def test_edge_matches_chain_split_for_all_anchors(W):
    sp = T5.gf_spec()
    for A in spec.ANCHORS:
        fit_, es, _, _ = eng.make_split(W.pr, A, sp)
        edge = target.edge_of(W.pr, es, A)
        assert W.pr.loc[fit_, "tp"].max() <= edge and len(fit_) == int((W.pr["tp"] <= edge).sum())


# ---- TR: закрытие по t⁺, мутант «по дате» ----------------------------------------------------------------------------------------
def test_tr_rows_are_all_pairs_closed_by_tp_and_date_mutant_is_caught(W):
    for Y, skip in ((2018, 0), (2019, 0), (2019, 1)):
        rows = target.tr_rows(W.pr, Y, skip)
        assert target.tr_problems(W.pr, rows, Y, skip) == [] and W.pr.loc[rows, "tp"].max() <= pd.Timestamp(Y - 1 - skip, 12, 31)
        mutant = W.pr.index[W.pr["date"].dt.year < Y - skip].to_numpy()  # по дате t: пары конца года с t⁺ в следующем году
        assert target.tr_problems(W.pr, mutant, Y, skip) != [] and len(mutant) > len(rows)
        assert target.tr_problems(W.pr, rows[:-10], Y, skip) != []  # потеря закрытых пар тоже ловится


def test_tr_step_trains_year_Y_on_closed_pairs_and_control_is_one_year_older(W):
    out = {c: fit.step(spec.CONFIGS[c], W, 2019, 42) for c in ("H5-64", "H5-64.C")}
    a, b = out["H5-64"], out["H5-64.C"]
    assert a["meta"]["max_tp_fit"] <= "2018-12-31" and b["meta"]["max_tp_fit"] <= "2017-12-31" and a["meta"]["n_fit"] > b["meta"]["n_fit"]
    assert (a["test"]["date"].dt.year == 2019).all() and (b["test"]["date"].dt.year == 2019).all()  # TR: один год, не два
    assert a["meta"]["n_fit"] == int((W.pr["tp"] <= "2018-12-31").sum()) and a["meta"]["n_excluded"] == 0 and a["meta"]["n_trees"] == 175
    assert not np.allclose(a["test"]["f"], b["test"]["f"])
    ch = fit.step(spec.CONFIGS["B0W"], W, 2019, 42)
    assert set(ch["test"]["date"].dt.year) == {2019, 2020} and ch["meta"]["max_tp_fit"] <= "2016-12-31" and len(a["test"]) < len(ch["test"])


# ---- обёртка = закрытый путь побитно; цель окна; gamma; L2 --------------------------------------------------------------------------
def test_plain_wrapper_equals_lgb_fit_model_and_f5c_step_bitwise(W):
    A, seed = 2019, 42
    got = fit.step(spec.CONFIGS["B0W"], W, A, seed)
    m0, _, _ = gbm.lgb_fit_model(W.pr, W.X15, W.y, A, T5.gf_spec(), seed, T5.lgb_cfg())
    te = W.pr.index[W.pr["date"].dt.year.isin([2019, 2020])].to_numpy()
    assert np.array_equal(np.sort(got["test"]["f"].to_numpy()), np.sort(eng._pred(m0, W.X15, te))) and got["meta"]["n_excluded"] == 0
    h5w = I5C.World(W.P, W.pr, W.X15, W.y, pd.DataFrame())
    ref = F5C.step(S5C.Config("X", "pool", excl=True), h5w, W.X15, None, W.excl, 2017, seed)
    mine = fit.step(spec.CONFIGS["B0XW"], W, 2017, seed)
    assert np.array_equal(mine["test"]["f"].to_numpy(), ref["test"]["f"].to_numpy()) and mine["meta"]["n_excluded"] == ref["meta"]["n_excluded"]


def test_window_step_is_model_fitted_on_window_target_by_hand(W):
    A, seed, cfg = 2019, 43, spec.CONFIGS["H5-62"]
    sp = T5.gf_spec()
    rows, _ = fit.train_rows(cfg, W, A, sp)
    import lightgbm as lgb
    m = lgb.LGBMRegressor(**F5C.params(sp, seed, A)).fit(W.X15[rows], W.win[(3, 7)][0][rows])
    out = fit.step(cfg, W, A, seed)
    te = W.pr.index[W.pr["date"].dt.year.isin([2019, 2020])].to_numpy()
    assert np.array_equal(np.sort(out["test"]["f"].to_numpy()), np.sort(F5C.predict(m, W.X15, te)))
    plain = fit.step(spec.CONFIGS["B0W"], W, A, seed)
    ctrl = fit.step(spec.CONFIGS["H5-62.C"], W, A, seed)
    assert not np.allclose(out["test"]["f"], plain["test"]["f"]) and not np.allclose(out["test"]["f"], ctrl["test"]["f"])
    assert out["meta"]["n_window_dropped"] > 0 and ctrl["meta"]["n_window_dropped"] > out["meta"]["n_window_dropped"] and ctrl["meta"]["n_fit"] < out["meta"]["n_fit"]


class Syn:
    """Мини-мир для fit_predict: X15, pr['y'] = RV с известным условным средним."""

    def __init__(self, n=6000, seed=1):
        r = np.random.default_rng(seed)
        self.X15 = r.normal(size=(n, 15))
        self.mu = np.exp(-6 + 0.8 * self.X15[:, 0])
        sh = 2.0
        self.pr = pd.DataFrame({"y": r.gamma(sh, self.mu / sh)})
        self.y = np.log(self.pr["y"].to_numpy() + 1e-10)
        self.win = {}


def params():
    return F5C.params(T5.gf_spec(), 42, 2019)


def test_gamma_forecast_is_conditional_mean_and_init_score_is_log_mean_of_fit_rows():
    s = Syn()
    rows, te = np.arange(0, 4500), np.arange(4500, 6000)
    pred, m, info = fit.fit_predict(spec.CONFIGS["H5-63"], s, rows, params())
    f = pred(te)
    assert np.isclose(info["init_score"], np.log(s.pr["y"].to_numpy()[rows].mean())) and m.booster_.num_trees() == 175
    assert abs(f.mean() / s.pr["y"].to_numpy()[te].mean() - 1) < 0.15 and np.corrcoef(np.log(f), np.log(s.mu[te]))[0, 1] > 0.8
    pl, _, _ = fit.fit_predict(spec.CONFIGS["B0W"], s, rows, params())
    assert pl(te).mean() < 0.9 * f.mean()  # L2 по ln — геометрическая оценка, ниже ожидания: это и снимает КЛ1


def test_gamma_outlier_row_is_removed_by_irao_exclusion_and_changes_fit(W):
    sp, cfg = T5.gf_spec(), spec.CONFIGS["H5-63"]
    rows, info = fit.train_rows(cfg, W, 2019, sp)
    base, _ = F5C.fit_rows(W.pr, 2019, sp, np.zeros(len(W.pr), bool))
    assert info["n_excluded"] == int(W.excl[base].sum()) > 0 and not W.excl[rows].any()
    pr2 = W.pr.copy()
    pr2.loc[W.excl, "y"] = 1e3 * pr2["y"].median()  # дефектные пары: RV во много раз выше обычного
    w2 = W._replace(pr=pr2)
    f_ex = fit.step(cfg, w2, 2019, 42)["test"]["f"].to_numpy()
    f_in = fit.step(spec.Config("H5-63.X", loss="gamma", excl=False), w2, 2019, 42)["test"]["f"].to_numpy()  # мутант: без исключения
    assert np.abs(np.log(f_ex / f_in)).max() > 0.02  # выброс обучения меняет прогноз — исключение нужно
    f_clean = fit.step(cfg, W, 2019, 42)["test"]["f"].to_numpy()
    assert np.array_equal(f_ex, f_clean)  # с исключением выброс невидим: ряд = ряду без выброса


def test_l2_control_is_scaled_positive_and_not_constant():
    s = Syn()
    rows, te = np.arange(0, 4500), np.arange(4500, 6000)
    pred, m, info = fit.fit_predict(spec.CONFIGS["H5-63.L"], s, rows, params())
    f = pred(te)
    assert np.isclose(info["scale"], s.pr["y"].to_numpy()[rows].mean()) and (f > 0).all() and f.std() > 0.05 * f.mean() and abs(f.mean() / s.pr["y"].to_numpy()[te].mean() - 1) < 0.3


# ---- строки приёма: без КЛ1, ансамбль, тест 2019 ----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def world_frames():
    P = synth_panel()[lambda d: d["date"] <= "2020-06-30"].reset_index(drop=True)
    P["tp"], P["y"] = P.groupby("ticker")["date"].shift(-5), P.groupby("ticker")["rv"].shift(-5)
    A = HL.anchor_m252(P)
    r = np.random.default_rng(9)
    pr = P[P["y"].notna() & (P["date"].dt.year <= 2019)]
    raw = lambda k: [pr[["date", "ticker", "tp"]].assign(rv=pr["y"].to_numpy(), f=pr["y"].to_numpy() * np.exp(r.normal(-0.2 + k, 0.4, len(pr)))).sort_values(["date", "ticker"]).reset_index(drop=True) for _ in range(2)]  # noqa: E731
    return P, A, raw(0.0), raw(0.1)


def test_without_kl1_F_equals_raw_forecast_and_kl1_does_not(world_frames):
    P, A, base, cand = world_frames
    nk, kl = frames.staged_nokl1(cand, P, A), judge.staged_frames(cand, P, A)
    assert all(np.array_equal(n["F"].to_numpy(), c["f"].to_numpy()) for n, c in zip(nk, cand))
    assert not np.allclose(kl[0]["F"], cand[0]["f"]) and np.isfinite(nk[0]["G"]).all()


def test_half_without_kl1_is_geometric_mean_of_calibrated_base_and_raw_candidate(world_frames):
    P, A, base, cand = world_frames
    bs = judge.staged_frames(base, P, A)
    fr = frames.row_frames(cand, base, P, A, True, False, bs)
    want = np.sqrt(bs[0]["F"].to_numpy() * cand[0]["f"].to_numpy())
    assert np.allclose(fr[0]["F"].to_numpy(), want, rtol=1e-12, atol=0)
    half_kl = frames.row_frames(cand, base, P, A, True, True, bs)  # с КЛ1: √(f_B0·f) → КЛ1
    assert not np.allclose(half_kl[0]["F"], want)
    with pytest.raises(ValueError):
        frames.ens_nokl1_raw(bs, [c.iloc[1:].reset_index(drop=True) for c in cand])


def test_protocol_without_kl1_and_t19_row_run_and_differ_from_kl1(world_frames):
    P, A, base, cand = world_frames
    pf = frames.protocol_nokl1(cand, base, P, A, False)
    assert all(np.array_equal(f["F"].to_numpy(), f["f"].to_numpy()) for f in pf)
    half = frames.protocol_nokl1(cand, base, P, A, True)
    bf = frames.T19.protocol_frames(base, P, A)
    assert np.allclose(half[0]["F"], np.sqrt(bf[0]["F"] * pf[0]["f"]))
    r0, r1 = frames.t19_row(cand, base, P, A, False, False), frames.t19_row(cand, base, P, A, False, True)
    assert np.isfinite(r0["t19"]) and np.isfinite(r1["t19"]) and r0["t19"] != r1["t19"] and r0["планка"] == 0.3794


def test_rows_definition_and_counts():
    assert [r[0] for r in spec.ROWS["H5-62"]] == ["сама", "½ с GF175"] and len(spec.ROWS["H5-63"]) == 4 and len(spec.ROWS["H5-64"]) == 2
    assert tables.row_def("H5-63", "½ с GF175, без КЛ1") == (True, False) and tables.row_def("H5-62", "сама") == (False, True)
    with pytest.raises(KeyError):
        tables.row_def("H5-62", "сама, без КЛ1")
    assert spec.N_MODELS == sum(len(spec.SEEDS) * len(spec.anchors_of(spec.CONFIGS[c])) for c in spec.STORED) == 66


# ---- ключ Д5, возобновление, порядок, граница dev, CLI -----------------------------------------------------------------------------
def test_key_depends_on_config_seed_anchor_and_data():
    ks = {c: fit.key_of(spec.CONFIGS[c], 42, 2019, "d", "c") for c in spec.CONFIGS}
    assert len(set(ks.values())) == len(ks)
    k = spec.CONFIGS["H5-62"]
    assert len({fit.key_of(k, 42, 2019, "d1", "c"), fit.key_of(k, 42, 2019, "d2", "c"), fit.key_of(k, 43, 2019, "d1", "c"), fit.key_of(k, 42, 2017, "d1", "c"), fit.key_of(k, 42, 2019, "d1", "c2")}) == 5


def test_run_config_resumes_without_retraining_and_data_change_misses_cache(W, tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "SEEDS", (42,))
    monkeypatch.setattr(spec, "ANCHORS", (2017,))
    monkeypatch.setattr(fit, "data_sha", lambda paths: "D1")
    assert fit.run_config("H5-62", None, 600, tmp_path, W)[:2] == (1, 1)
    files = sorted(p.name for p in tmp_path.iterdir())
    assert len(files) == 2 and fit.run_config("H5-62", None, 600, tmp_path, W)[:2] == (1, 1) and sorted(p.name for p in tmp_path.iterdir()) == files  # возобновление: шаг не обучается заново
    frames_, metas = fit.load_raw("H5-62", None, tmp_path)
    assert len(frames_) == 1 and metas[0]["n_window_dropped"] >= 0 and frames_[0]["date"].dt.year.isin([2017, 2018]).all()
    monkeypatch.setattr(fit, "data_sha", lambda paths: "D2")  # подмена входа при том же коде: промах кэша
    with pytest.raises(SystemExit):
        fit.load_raw("H5-62", None, tmp_path)
    assert fit.status(None, tmp_path)[2] == 1  # файл со старым ключом — устаревший, в готовые не входит
    with pytest.raises(SystemExit):
        fit.run_config("B0", None, 1, tmp_path, W)


def test_load_refuses_series_after_dev_cut(tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "SEEDS", (42,))
    monkeypatch.setattr(fit, "data_sha", lambda paths: "D")
    cfg = spec.CONFIGS["H5-64"]
    for A in spec.anchors_of(cfg):
        key = fit.key_of(cfg, 42, A, "D")
        late = pd.Timestamp("2022-01-03") if A == 2021 else pd.Timestamp(f"{A}-06-01")
        pd.DataFrame({"date": [late], "ticker": "AFLT", "rv": 1.0, "tp": [late], "f": 1.0}).to_parquet(T5.path_of("H5-64", 42, A, key, "parquet", tmp_path))
        T5.path_of("H5-64", 42, A, key, "json", tmp_path).write_text('{"n_models": 1}')
    with pytest.raises(SystemExit):
        fit.load_raw("H5-64", None, tmp_path)


def test_order_check_catches_changed_card_and_early_training_file(tmp_path):
    doc, out = tmp_path / "doc", tmp_path / "out"
    doc.mkdir()
    out.mkdir()
    lines = []
    for cid, fn in checks.REG_IDS.items():
        (doc / fn).write_text(f"карточка {cid}")
        lines.append(f"| {cid} | `{fn}` | {hashlib.sha256((doc / fn).read_bytes()).hexdigest()} | 2099-01-01 00:00:00 MSK |")
    (doc / "REGISTR.md").write_text("\n".join(lines))
    assert checks.order_problems(doc, out) == []
    (doc / "H5-63.md").write_text("изменена")
    (out / "H5-62.h5.s42.a2017.abc.json").write_text("{}")
    bad = checks.order_problems(doc, out)
    assert any("H5-63.md" in b for b in bad) and any("раньше регистрации" in b for b in bad)


def test_guard_and_reads_checks_are_alive(W):
    assert checks.guard_problems(W) == []
    late = W._replace(pr=W.pr.assign(tp=W.pr["tp"].where(W.pr.index != 0, pd.Timestamp("2022-01-03"))))
    assert any("позже границы dev" in b for b in checks.guard_problems(late))
    ok = [{"file": "/x/features_all.parquet"}, {"file": "/x/DEFEKT/PARY.csv"}, {"file": str(spec.OUT / "x")}]
    assert checks.reads_problems(ok) == []
    assert checks.reads_problems([{"file": "/x/VOROTA_REZULTAT.csv"}]) != [] and checks.reads_problems([{"file": "/x/GF175_add_s42.parquet"}]) != []


def test_t19_refuses_unaccepted_row_without_reading_series():
    with pytest.raises(SystemExit):
        checks.t19_stage("H5-62", "сама", False, None)


def test_cli_refuses_gate_and_full_and_unknown():
    for a in (["--gate", "--data-root", "x"], ["--full", "--data-root", "x", "--status"], ["--data-root", "x", "--bogus"], ["--data-root", "x", "--fit", "B0"]):
        assert cli.main(a) == 2
    assert cli.parse(["--data-root", "r", "--fit", "H5-64.C", "--budget", "3"]) == ("--fit", "H5-64.C", "r", 180.0)
