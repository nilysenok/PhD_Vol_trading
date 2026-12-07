"""В27-VAL18: валидация 2018 прогона теста 2019 (h5 на синтетике; общие охраны всех горизонтов). Сеть и настоящие данные не читаются."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common.data import TICKERS
from models_v2.gl3v.lgbm_nh5 import fit as fit5, spec as S5
from models_v2.gl3v.lgbm_nht import chain, fit as fitt, spec as St
from models_v2.gl3v.lgbm_nhv import guard, h5v, h22v, spec, tables
from models_v2.gl3v.t3s4 import fit as lf

SP = {"boost": "gbdt", "hp": {"min_split_gain": 0.0, "min_child_samples": 20, "num_leaves": 8, "max_depth": 4}, "hp_by_year": {}, "metric": "l2", "ntrees": None, "split": "P", "esy": 2,
      "refit": None, "perm": None, "feat": "pit_med"}
NT = 12


@pytest.fixture(autouse=True)
def short_ensembles(monkeypatch):
    monkeypatch.setattr(fit5, "CFG", fit5.gbm.LCfg(NT, "fit", S5.REFIT, S5.GROUP, S5.SEEDS))


def world(seed: int = 0):
    """Панель 17 бумаг 2016-01…2020-01 (h = 5): (sp, пары pr, матрица, ln y, опора m, якоря). Строки 2019 года есть в панели — охраны обязаны их не пускать в оценку."""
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
    m = pd.DataFrame({"date": pr["date"], "f": pr["rv"].to_numpy() * np.exp(0.1 * rng.standard_normal(len(pr))), "repl": False, "rannij": 0, "t_max": pr["date"] - pd.Timedelta(days=1), "tp_max": pr["date"] - pd.Timedelta(days=1)})
    for c in ("v_den", "v_nedelya", "v_mesyac", "v_skachok"):
        m[c] = 0.1 * rng.random(len(pr))
    return SP, pr, Xs, np.log(pr["y"].to_numpy() + 1e-10), m, chain.anchors_of(P[["date", "ticker", "rv"]])


@pytest.fixture(scope="module")
def W():
    return world()


# ---- обучающие пары: цель не позже 31.12.2017 -------------------------------------------------------------------------------------------------------------
def test_train_pairs_end_2017(W):
    pr = W[1]
    idx = h5v.train_idx(pr)
    assert len(idx) > 1000 and pr.loc[idx, "tp"].max() <= pd.Timestamp("2017-12-31")
    assert not pr.loc[pr["tp"] > "2017-12-31"].index.isin(idx).any()
    guard.check_train(pr, idx)


def test_mutant_train_end_2018_is_caught(W, monkeypatch):
    pr = W[1]
    monkeypatch.setattr(spec, "TRAIN_END", pd.Timestamp("2018-12-31"))
    with pytest.raises(guard.GuardError):
        guard.check_train(pr, h5v.train_idx(pr))
    with pytest.raises(guard.GuardError):
        h5v.run_view(W, "N", seeds=(42,))


def test_train_guard_refuses_empty_and_late_pair(W):
    pr = W[1]
    with pytest.raises(guard.GuardError):
        guard.check_train(pr, np.array([], dtype=int))
    with pytest.raises(guard.GuardError):
        guard.check_train(pr, pr.index[pr["tp"] > "2017-12-31"][:5])


# ---- в оценку валидации не попадает строка 2019 года ---------------------------------------------------------------------------------------------------------
def test_validation_rows_are_2018_closed_pairs_only(W):
    res = h5v.run_view(W, "P", seeds=(42,))
    f = res["frames"][0]
    assert len(f) > 3000
    assert pd.to_datetime(f["date"]).dt.year.eq(2018).all() and (pd.to_datetime(f["tp"]) <= pd.Timestamp("2018-12-31")).all()


def test_mutant_2019_row_in_evaluation_is_caught(W, monkeypatch):
    pr = W[1]

    def with_2019(pr_, D, mod):  # мутант: прогноз и по строкам 2019 года
        idx = pr_.index[((pr_["date"] >= "2018-01-01") & (pr_["date"] < "2019-06-01")).to_numpy()].to_numpy()
        return pr_.loc[idx, ["date", "ticker", "tp"]].assign(rv=pr_.loc[idx, "y"].to_numpy(), f=h5v.fit.predict(mod, D, idx)).reset_index(drop=True)

    monkeypatch.setattr(h5v, "predict_2018", with_2019)
    ok = h5v.run_view(W, "N", seeds=(42,))["frames"][0]  # фильтр пула (первая охрана) снимает строки 2019 года
    assert pd.to_datetime(ok["date"]).dt.year.eq(2018).all()
    monkeypatch.setattr(chain, "pool_of", lambda pred: pred)  # мутант: пул без фильтра по году и цели — вторая охрана (`check_val`) обязана отказать
    with pytest.raises(guard.GuardError):
        h5v.run_view(W, "N", seeds=(42,))
    late = pr[pr["date"] >= "2019-01-01"].head(10)
    with pytest.raises(guard.GuardError):
        guard.check_val(late, "оценка")
    mixed = pr[(pr["date"] >= "2018-12-01") & (pr["date"] < "2019-02-01")]
    assert not guard.val_mask(mixed).all() and guard.val_mask(mixed).any()
    with pytest.raises(guard.GuardError):
        guard.check_val(mixed, "оценка")


def test_loaded_frames_refuse_dates_after_2018(W):
    pr = W[1]
    guard.check_loaded(pr[pr["tp"] <= "2018-12-31"], "пары")
    with pytest.raises(guard.GuardError):
        guard.check_loaded(pr, "пары")


def test_reads_problems_flags_late_boundaries_and_target_reads():
    ok = [("f.parquet", "2019-01-01"), {"file": "x", "until": "2019-01-01", "max_date": "2018-12-31"}, {"file": "o", "date_until": "2019-01-01", "tp_max": "2018-12-31"}]
    assert guard.reads_problems(ok) == []
    assert guard.reads_problems([("f.parquet", "2019-12-31")]) and guard.reads_problems([{"file": "x", "max_date": "2019-03-01"}]) and guard.reads_problems([{"file": "t", "target_only": True}])


# ---- опора: строки 2018 года — файл прогона, обучающие — общий ---------------------------------------------------------------------------------------------
def _op_files(tmp_path):
    d = pd.bdate_range("2017-06-01", "2019-03-29")
    base = pd.DataFrame({"ticker": "AAA", "date": d, "tp": d + pd.Timedelta(days=7), "rv": 1.0})
    g = base.assign(f=1.0)  # общий файл: f = 1 (в том числе строки 2018 года — их читать нельзя)
    r = base.assign(f=2.0)  # файл прогона: f = 2 (в том числе строки до 2018 — их читать нельзя)
    g.to_parquet(tmp_path / "g.parquet")
    r.to_parquet(tmp_path / "r.parquet")
    return tmp_path / "g.parquet", tmp_path / "r.parquet"


def test_opora_rows_2018_from_run_file_training_from_general_and_no_2019_targets(tmp_path):
    g, r = _op_files(tmp_path)
    log: list = []
    op = guard.read_opora(g, r, ["ticker", "date", "tp", "rv", "f"], log)
    d = pd.to_datetime(op["date"])
    assert (op.loc[d < "2018-01-01", "f"] == 1.0).all() and (op.loc[d >= "2018-01-01", "f"] == 2.0).all()
    assert op["date"].max() <= pd.Timestamp("2018-12-31") and op["tp"].max() <= pd.Timestamp("2018-12-31")
    assert guard.reads_problems(log) == []


def test_mutant_run_estimate_applied_to_training_row_is_caught(tmp_path):
    g, r = _op_files(tmp_path)
    with pytest.raises(guard.GuardError):  # мутант: граница раздела на год раньше — файл прогона отдаёт обучающие строки 2017 года
        guard.read_opora(g, r, ["ticker", "date", "tp", "rv", "f"], None, split=pd.Timestamp("2017-07-01"))
    gen, run = pd.read_parquet(g), pd.read_parquet(r)
    with pytest.raises(guard.GuardError):  # мутант: общий файл отдаёт строки 2018 года (прогон там не используется)
        guard.check_opora_split(gen, run[run["date"] >= "2018-01-01"])
    with pytest.raises(guard.GuardError):  # мутант: оценка прогона на строках до 2018 года
        guard.check_opora_split(gen[gen["date"] < "2018-01-01"], run)


# ---- известный ответ: вид N этого кода = ряд 2018 года lgbm_nht (h5) -------------------------------------------------------------------------------------------
def test_known_answer_view_n_equals_nht_series_2018_bitwise(W):
    sp, pr, Xs, y, m, A = W
    refs = {}
    for s in (42, 43):
        p = lf.params(sp, s, 2019, NT)
        point = St.Point("T", int(p["num_leaves"]), float(p["learning_rate"]), NT)
        refs[s] = fitt.predict(fitt.fit_point(pr, Xs, y, sp, point, s), Xs, pr, (pr["date"].dt.year == 2018).to_numpy())
        D = fit5.Design(Xs, y, m, "N")
        mod, _ = fit5.fit_on(pr, D, h5v.train_idx(pr), 2018, sp, s)
        mine = h5v.predict_2018(pr, D, mod)
        assert len(mine) == len(refs[s]) and (mine["date"].to_numpy() == refs[s]["date"].to_numpy()).all()
        assert np.abs(np.log(mine["f"].to_numpy()) - np.log(refs[s]["f"].to_numpy())).max() == 0.0  # допуск: побитно
    res = h5v.run_view(W, "N", seeds=(42,))
    want = chain.m17([chain.val_frame(chain.pool_of(refs[42]), W[5])], "G")
    assert abs(chain.m17(res["frames"], "G") - want) < 1e-12  # слои и М17 — те же функции `lgbm_nht.chain`


def test_views_o_and_po_exclude_rows_without_opora_from_training(W):
    sp, pr, Xs, y, m, A = W
    m2 = m.copy()
    m2.loc[pr["date"] < "2016-06-01", "f"] = np.nan
    D = fit5.Design(Xs, y, m2, "O")
    tr = h5v.train_idx(pr)
    mod, n = fit5.fit_on(pr, D, tr, 2018, sp, 42)
    assert n == int(D.ok[tr].sum()) < len(tr)


# ---- правило выбора и таблица ---------------------------------------------------------------------------------------------------------------------------------
def test_rule_picks_smallest_and_uses_only_scores():
    assert spec.select({"P": 0.45, "O": 0.40, "PO": 0.44}) == "O"
    assert spec.select({"P": 0.45, "O": 0.46, "PO": 0.30}) == "PO"


def test_rule_tie_within_0_1_percent_prefers_order_p_o_po():
    assert spec.select({"P": 0.4001, "O": 0.4000, "PO": 0.4000}) == "P"  # 0,025 % — равенство, порядок P, O, PO
    assert spec.select({"P": 0.4041, "O": 0.4040, "PO": 0.4000}) == "PO"  # 1,0 % и 1,0 % — не равенство
    assert spec.select({"P": 0.5, "O": 0.4003, "PO": 0.4000}) == "O"  # O в пределах 0,1 % от PO, P — нет
    with pytest.raises(ValueError):
        spec.select({"P": 0.4, "O": 0.4})


def test_table_width_and_rule_lines():
    rs = [{"h": h, "view": v, "m17_val18": 0.40 + 0.01 * i, "rows": 4233, **{f"s{s}": 0.4 for s in spec.SEEDS}} for h in spec.HORIZONS for i, v in enumerate(spec.ALL_VIEWS)]
    text = tables.md(rs)
    assert max(len(x) for x in text.splitlines()) <= 60
    assert len(tables.rule_lines(rs)) == 3 and "h22 по правилу: P" in text


def test_h22_m17_ignores_rows_of_2019_and_open_pairs():
    d = pd.bdate_range("2018-11-01", "2019-02-28")
    D = pd.concat([pd.DataFrame({"date": d, "ticker": t, "rv": np.exp(np.random.default_rng(i).normal(-8, 0.3, len(d)))}) for i, t in enumerate(TICKERS)], ignore_index=True)
    D["tp"] = D["date"] + pd.Timedelta(days=30)
    f = D["rv"].to_numpy() * 1.1
    vm = guard.val_mask(D)
    assert 0 < vm.sum() < len(D) and not guard.val_mask(D[D["date"] >= "2019-01-01"]).any()
    v1, n1 = h22v.m17_of(D, f)
    keep = D[vm]
    v2, n2 = h22v.m17_of(keep.reset_index(drop=True), f[vm])
    assert n1 == n2 == int(vm.sum()) and v1 == v2
