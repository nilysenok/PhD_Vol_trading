"""Тесты листа В26-H22 (`models_v2/gl3v/lgbm_nh22`): синтетика с известным ответом, мутанты опоры, кэш, команды ворот. В сеть не ходят; настоящие данные — только dev, тест пропускается без них."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22bag import define as DEF
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.lgbm_nh22 import __main__ as CLI, fit as FT, spec as S, store, sup as SU, vorota as V

COLS = ["rv", "rv_d", "x1", "x2", "x3"]


def make_pr(seed: int = 0, tickers=("AAA", "BBB", "CCC"), start="2014-06-02", end="2021-12-31", h: int = 22):
    """Пары: по бумаге рабочие дни, t⁺ = дата + h сессий, y = положительная; цель зависит от x1 (известный ответ)."""
    rng = np.random.default_rng(seed)
    parts = []
    for t in tickers:
        d = pd.bdate_range(start, end)
        n = len(d)
        x = rng.normal(size=(n, len(COLS)))
        y = np.exp(0.8 * x[:, 2] + 0.1 * rng.normal(size=n) - 3.0)
        df = pd.DataFrame({"date": d, "ticker": t, "y": y, "tp": pd.Series(d).shift(-h).to_numpy()})
        df[COLS] = x
        parts.append(df.iloc[:-h])
    pr = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    return pr, pr[COLS].to_numpy(float), np.log(pr["y"].to_numpy(float) + 1e-10)


def opora_file(pr: pd.DataFrame, lnf: np.ndarray, no_support_before="2015-10-01") -> pd.DataFrame:
    """Файл опоры: у каждой строки пары своя строка; опора есть с `no_support_before`; t_max / tp_max — раньше даты (честная)."""
    has = (pr["date"] >= pd.Timestamp(no_support_before)).to_numpy()
    f = np.where(has, np.exp(lnf), np.nan)
    d = pr[["ticker", "date", "tp"]].assign(rv=pr["y"].to_numpy(), f=f)
    for i, c in enumerate(S.P_SRC):
        d[c] = np.where(has, 0.1 * (i + 1), np.nan)
    d["t_max"] = np.where(has, (d["date"] - pd.Timedelta(days=60)).to_numpy(), np.datetime64("NaT"))
    d["tp_max"] = np.where(has, (d["date"] - pd.Timedelta(days=30)).to_numpy(), np.datetime64("NaT"))
    return d


@pytest.fixture(scope="module")
def world():
    pr, X, y = make_pr()
    lnf = 0.8 * X[:, 2] - 3.0  # честная «опора»: знает структуру, но не шум
    return pr, X, y, lnf


def sup_of(pr, lnf, **kw):
    return SU.align(pr, opora_file(pr, lnf, **kw))


# ---- известный ответ ------------------------------------------------------------------------------------------------------------
def test_base_equals_closed_probe_bitwise(world):
    pr, X, y, _ = world
    for member in S.MEMBERS:
        mine = FT.fit_step(member, S.BASE, pr, X, y, COLS, 2017, 42)["raw"]
        ref = P.fit_model(pr, X, y, COLS, 2017, 42, mono=member == "MON")["raw"]
        assert np.array_equal(mine, ref), member


def test_O_with_perfect_support_returns_support(world):
    """Опора = точное условное среднее цели без шума: остаток ≈ шум, прогноз O близок к ln f, не к нулю."""
    pr, X, y, lnf = world
    ysh = lnf + 0.0  # цель = опора: остаток тождественно 0
    r = FT.fit_step("F3", "O", pr, X, ysh, COLS, 2019, 42, sup_of(pr, lnf))
    te = P.split(pr, 2019)[2]
    assert np.allclose(r["raw"], lnf[te], atol=1e-9)


def test_O_beats_base_when_support_is_informative(world):
    pr, X, y, lnf = world
    te = P.split(pr, 2019)[2]
    sup = sup_of(pr, lnf)
    e_o = np.mean((FT.fit_step("F3", "O", pr, X, y, COLS, 2019, 42, sup)["raw"] - y[te]) ** 2)
    e_b = np.mean((FT.fit_step("F3", S.BASE, pr, X, y, COLS, 2019, 42)["raw"] - y[te]) ** 2)
    assert e_o <= e_b * 1.05  # опора содержит структуру: остаток не хуже прямой цели


# ---- виды: состав обучения -----------------------------------------------------------------------------------------------------
def test_O_excludes_rows_without_support_and_P_keeps_them(world):
    pr, X, y, lnf = world
    sup = sup_of(pr, lnf)
    fit_idx = P.split(pr, 2017)[0]
    n_no = int((~sup.has[fit_idx]).sum())
    assert n_no > 0
    mo = FT.fit_step("F3", "O", pr, X, y, COLS, 2017, 42, sup)["meta"]
    mp = FT.fit_step("F3", "P", pr, X, y, COLS, 2017, 42, sup)["meta"]
    assert mo["n_no_sup_dropped"] == n_no and mo["n_use"] == mo["n_use0"] - n_no
    assert mp["n_no_sup_dropped"] == 0 and mp["n_use"] == mp["n_use0"] and mp["n_inputs"] == len(COLS) + len(S.P_COLS)


def test_O_rows_without_support_do_not_influence(world):
    """Отравление цели строк без опоры не меняет прогноз O (строки вне обучения) и меняет прогноз P (строки в обучении)."""
    pr, X, y, lnf = world
    sup = sup_of(pr, lnf)
    bad = ~sup.has
    y2 = np.where(bad, y + 25.0, y)
    a, b = (FT.fit_step("F3", "O", pr, X, yy, COLS, 2017, 42, sup)["raw"] for yy in (y, y2))
    assert np.array_equal(a, b)
    c, d = (FT.fit_step("F3", "P", pr, X, yy, COLS, 2017, 42, sup)["raw"] for yy in (y, y2))
    assert not np.array_equal(c, d)


def test_P_has_nan_columns_where_no_support(world):
    pr, X, y, lnf = world
    sup = sup_of(pr, lnf)
    assert np.isnan(sup.Pm[~sup.has]).all() and np.isfinite(sup.Pm[sup.has]).all()
    assert sup.Pm.shape == (len(pr), len(S.P_COLS))


def test_mono_only_on_original_rv_columns(world):
    pr, X, y, lnf = world
    X2, c2, _ = FT.inputs("PO", X, COLS, sup_of(pr, lnf))
    p = P.params(c2, 42, 2017, mono=True)["monotone_constraints"]
    assert p[:2] == [1, 1] and sum(p) == 2 and len(p) == len(COLS) + len(S.P_COLS)


# ---- мутанты: заглядывание ------------------------------------------------------------------------------------------------------
def test_mutant_in_sample_support_is_caught(world):
    """Опора, оценённая по выборке, видевшей цель строки (t_max / tp_max не раньше даты), — отказ."""
    pr, X, y, lnf = world
    d = opora_file(pr, lnf)
    d["tp_max"] = d["tp"]  # оценка видела цель самой строки
    with pytest.raises(SU.SupportError):
        SU.align(pr, d)
    d = opora_file(pr, lnf)
    d["t_max"] = d["date"]
    with pytest.raises(SU.SupportError):
        SU.align(pr, d)


def test_mutant_row_without_support_in_O_training_is_caught(world, monkeypatch):
    pr, X, y, lnf = world
    monkeypatch.setattr(FT, "select_rows", lambda vid, use, sup: use)
    with pytest.raises(FT.GuardError):
        FT.fit_step("F3", "O", pr, X, y, COLS, 2017, 42, sup_of(pr, lnf))


def test_mutant_support_shifted_by_one_row_is_caught(world, monkeypatch):
    pr, X, y, lnf = world
    d = opora_file(pr, lnf)
    real = pd.MultiIndex.get_indexer

    def shifted(self, target, *a, **k):
        r = real(self, target, *a, **k)
        return np.where(r >= 0, np.minimum(r + 1, len(self) - 1), r)

    monkeypatch.setattr(pd.MultiIndex, "get_indexer", shifted)
    with pytest.raises(SU.SupportError):
        SU.align(pr, d)


def test_support_date_limit_and_duplicates(world):
    pr, X, y, lnf = world
    d = opora_file(pr, lnf)
    d.loc[d.index[-1], "date"] = pd.Timestamp("2026-02-04")
    with pytest.raises(SU.SupportError):
        SU.check_file(d)
    d2 = pd.concat([opora_file(pr, lnf), opora_file(pr, lnf).iloc[:1]])
    with pytest.raises(SU.SupportError):
        SU.check_file(d2)


def test_missing_key_row_is_refused(world):
    pr, X, y, lnf = world
    with pytest.raises(SU.SupportError):
        SU.align(pr, opora_file(pr, lnf).iloc[5:])


def test_step_pit_borders_hold(world):
    """Обучение шага Y — цель не позже 31.12.(Y−2); мутант «граница Y−1» ловится check_use."""
    pr, X, y, lnf = world
    fit, _, test = P.split(pr, 2019)
    DEF.check_use(pr, fit, test, 2019, S.CUT_DEV)
    bad = np.concatenate([fit, test[:5]])
    with pytest.raises(ValueError):
        DEF.check_use(pr, bad, test, 2019, S.CUT_DEV)


# ---- разброс -------------------------------------------------------------------------------------------------------------------
def test_bag_drops_two_percent_dates(world):
    pr, X, y, lnf = world
    m0 = FT.fit_step("F3", S.BASE, pr, X, y, COLS, 2018, 42, None, 0)
    m1 = FT.fit_step("F3", S.BASE, pr, X, y, COLS, 2018, 42, None, 1)
    assert m1["meta"]["n_use"] < m0["meta"]["n_use"] and not np.array_equal(m0["raw"], m1["raw"])
    assert abs(1 - m1["meta"]["n_use"] / m0["meta"]["n_use"] - 0.02) < 0.01


# ---- кэш (Д5) -------------------------------------------------------------------------------------------------------------------
def test_cache_key_changes_with_every_input():
    k = store.key_of("O", "F3", 2017, 42, 0, "d", "c", "o")
    assert k == store.key_of("O", "F3", 2017, 42, 0, "d", "c", "o")
    for alt in (store.key_of("O", "F3", 2017, 42, 0, "d", "c", "o2"), store.key_of("O", "F3", 2017, 42, 0, "d2", "c", "o"), store.key_of("O", "F3", 2017, 42, 0, "d", "c2", "o"),
                store.key_of("P", "F3", 2017, 42, 0, "d", "c", "o"), store.key_of("O", "MON", 2017, 42, 0, "d", "c", "o"), store.key_of("O", "F3", 2018, 42, 0, "d", "c", "o"),
                store.key_of("O", "F3", 2017, 43, 0, "d", "c", "o"), store.key_of("O", "F3", 2017, 42, 1, "d", "c", "o")):
        assert alt != k
    assert store.key_of("base", "F3", 2017, 42, 0, "d", "c", "o") == store.key_of("base", "F3", 2017, 42, 0, "d", "c", "other")  # без опоры файл опоры в ключ не входит


def test_store_roundtrip_and_no_overwrite(world, tmp_path):
    pr, X, y, lnf = world
    res = FT.fit_step("F3", S.BASE, pr, X, y, COLS, 2017, 42)
    key = store.key_of(S.BASE, "F3", 2017, 42, 0, "d", "c", "o")
    store.save(res, key, "d", "c", tmp_path)
    assert store.have(S.BASE, "F3", 2017, 42, 0, key, tmp_path)
    assert np.array_equal(store.load_raw(S.BASE, "F3", 2017, 42, 0, "d", "c", "o", tmp_path), res["raw"])
    with pytest.raises(FileExistsError):
        store.save(res, key, "d", "c", tmp_path)


def test_store_run_resumes_and_splits_workers(world, tmp_path):
    pr, X, y, lnf = world
    mat = (pr, X, y, COLS)
    a = store.run(None, (S.BASE,), (0,), 0, 3, matrix=mat, out=tmp_path)
    b = store.run(None, (S.BASE,), (0,), 1, 3, matrix=mat, out=tmp_path)
    c = store.run(None, (S.BASE,), (0,), 2, 3, matrix=mat, out=tmp_path)
    assert a[1] + b[1] + c[1] == len(store.jobs([S.BASE], (0,))) == 30 and a[0] == a[1]
    n = len(list(tmp_path.glob("*.npy")))
    store.run(None, (S.BASE,), (0,), 0, 3, matrix=mat, out=tmp_path)  # повтор: ничего не обучается заново
    assert len(list(tmp_path.glob("*.npy"))) == n == 30


# ---- команды ворот -------------------------------------------------------------------------------------------------------------
def paths_of(tmp_path):
    return V.Paths(vorota_csv=tmp_path / "VOROTA.csv", data_dir=tmp_path / "data", doc_dir=tmp_path / "doc")


def allow(tmp_path, cid, sha):
    p = tmp_path / "VOROTA.csv"
    new = not p.exists()
    with open(p, "a", encoding="utf-8") as fh:
        if new:
            fh.write("candidate,status,code_sha256,date,note\n")
        fh.write(f"{cid},разрешено,{sha},2026-12-08,тест\n")


FAKE = lambda vid, root: {"series": pd.DataFrame({"date": [pd.Timestamp("2020-01-01")], "ticker": ["AAA"], "rv": [1.0], "f": [1.0]}), "rows": [{"what": "x", "m17": 0.5, "goal": 0.85}]}  # noqa: E731


@pytest.mark.parametrize("mode,kind", [("--full", "full"), ("--t19", "t19")])
def test_gate_refuses_without_permission_and_reads_nothing(tmp_path, mode, kind):
    called = []
    rc = V.main(mode, "O", tmp_path, paths_of(tmp_path), runner=lambda *a: called.append(1), dev_ok=lambda v: True)
    assert rc == 3 and not called and not (tmp_path / "data").exists()


@pytest.mark.parametrize("mode,kind", [("--full", "full"), ("--t19", "t19")])
def test_gate_runs_once_with_permission(tmp_path, mode, kind):
    pa = paths_of(tmp_path)
    allow(tmp_path, V.cand_id("O", kind), V.closure_sha())
    assert V.main(mode, "O", tmp_path, pa, runner=FAKE, dev_ok=lambda v: True) == 0
    assert pa.lock(V.cand_id("O", kind)).exists() and pa.results(V.cand_id("O", kind))[0].exists()
    assert V.main(mode, "O", tmp_path, pa, runner=FAKE, dev_ok=lambda v: True) == 3  # повтор — отказ (замок и результат)


def test_gate_refusals(tmp_path):
    pa, cid = paths_of(tmp_path), V.cand_id("P", "full")
    ok = lambda v: True  # noqa: E731
    allow(tmp_path, cid, "0" * 64)  # чужой sha замыкания
    assert V.main("--full", "P", tmp_path, pa, runner=FAKE, dev_ok=ok) == 3
    (tmp_path / "VOROTA.csv").unlink()
    with open(tmp_path / "VOROTA.csv", "w", encoding="utf-8") as fh:
        fh.write(f"candidate,status,code_sha256,date,note\n{cid},отказано,{V.closure_sha()},2026-12-08,x\n")
    assert V.main("--full", "P", tmp_path, pa, runner=FAKE, dev_ok=ok) == 3  # статус не «разрешено»
    allow(tmp_path, cid, V.closure_sha())  # последняя строка побеждает
    assert V.main("--full", "P", tmp_path, pa, runner=FAKE, dev_ok=lambda v: False) == 3  # нет dev-рядов
    assert V.main("--full", "ZZ", tmp_path, pa, runner=FAKE, dev_ok=ok) == 2  # неизвестный вид
    assert V.main("--bogus", "P", tmp_path, pa, runner=FAKE, dev_ok=ok) == 2
    assert not pa.lock(cid).exists()


def test_gate_failure_after_lock_keeps_lock(tmp_path):
    pa, cid = paths_of(tmp_path), V.cand_id("PO", "t19")
    allow(tmp_path, cid, V.closure_sha())

    def boom(vid, root):
        raise RuntimeError("сбой")

    with pytest.raises(RuntimeError):
        V.main("--t19", "PO", tmp_path, pa, runner=boom, dev_ok=lambda v: True)
    assert pa.lock(cid).exists() and not pa.results(cid)[0].exists()
    assert V.main("--t19", "PO", tmp_path, pa, runner=FAKE, dev_ok=lambda v: True) == 3


def test_closure_sha_changes_with_code(monkeypatch):
    a = V.closure_sha()
    monkeypatch.setattr(store, "code_sha", lambda: "zzz")
    assert V.closure_sha() != a


def test_limit_dates_patches_and_restores():
    from models_v2.gl3v.lgbm_h22f import window as W22
    from models_v2.gl3v.lgbm_nh22 import runners as R
    old = W22.FORBIDDEN_FROM
    with R.limit_dates():
        assert W22.FORBIDDEN_FROM == pd.Timestamp("2026-02-04")
    assert W22.FORBIDDEN_FROM == old


def test_cli_refusals(capsys):
    assert CLI.main(["--bogus"]) == 2
    assert CLI.main(["--fit", "--workers", "4"]) == 2
    assert CLI.main(["--fit", "--vids", "zz"]) == 2
    assert CLI.main(["--full", "--vid", "O", "--data-root", "/nonexistent"]) == 3  # нет строки разрешения в VOROTA.csv: данные не читались


def test_order_check_runs(capsys):
    assert CLI.order() in (0, 1)


# ---- расчётные функции ворот на синтетике ----------------------------------------------------------------------------------------
def test_train_members_full_steps_without_dev_cut(world):
    """Расчёт ворот: шаги без предела dev; каждый член и зерно дают кадр строк теста шага; O без опоры на тесте — отказ."""
    from models_v2.gl3v.lgbm_nh22 import runners as R
    pr, X, y, lnf = world
    got = R.train_members("O", pr, X, y, COLS, sup_of(pr, lnf), (2019,), seeds=(42,))
    te = P.split(pr, 2019)[2]
    assert set(got) == {("F3", 42), ("MON", 42)} and all(len(f) == len(te) and (f["date"].dt.year == 2019).all() and (f["f"] > 0).all() for f in got.values())
    bad = sup_of(pr, lnf, no_support_before="2019-06-01")  # тест 2019 частично без опоры
    with pytest.raises(FT.GuardError):
        R.train_members("O", pr, X, y, COLS, bad, (2019,), seeds=(42,))


def test_add_mon_geometric_mean_and_key_mismatch():
    from models_v2.gl3v.lgbm_nh22 import runners as R
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-02"]), "ticker": ["AAA", "AAA"]})
    mon = {s: d.assign(rv=1.0, f=[float(s - 41), float(s - 40)]) for s in S.SEEDS}
    R.add_mon(d, mon)
    assert np.isclose(d["mon"].iloc[0], np.exp(np.mean(np.log([1.0, 2.0, 3.0]))))
    bad = {s: mon[s].iloc[:1] for s in S.SEEDS}
    with pytest.raises(SystemExit):
        R.add_mon(d.copy(), bad)


def test_rows_of_reports_both_readings_and_goal():
    from models_v2.gl3v.lgbm_nh22 import runners as R
    pr, X, y = make_pr(1, tickers=tuple(f"T{i:02d}" for i in range(17)), start="2017-01-02", end="2019-06-28")
    f = np.exp(y)
    rows = R.rows_of(pr.assign(rv=pr["y"]), f, f * 1.1, "H22-NH.O", "dev", 0.85)
    assert len(rows) == 4 and all(np.isfinite(r["m17"]) for r in rows)
    assert rows[0]["goal"] == 0.85 and rows[2]["goal"] is None  # цель — только у версии без сигнала
    assert rows[0]["m17"] < rows[2]["m17"]  # точный прогон лучше умноженного на 1,1


# ---- настоящие данные dev (только чтение, ≤ 31.12.2021) -----------------------------------------------------------------------
@pytest.mark.skipif(not (S.EXT / "moex_volatility/data/features/features_all.parquet").exists(), reason="нет входов")
def test_fullpanel_builder_equals_dev_builder_on_dev_limit():
    from models_v2.gl3v.lgbm_h22n import panel
    from models_v2.gl3v.lgbm_nh22 import fullpanel
    a, b = fullpanel.build_matrix(S.EXT, S.CUT_DEV), panel.build_matrix(S.EXT)
    assert a[0].equals(b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and a[3] == b[3]


@pytest.mark.skipif(not S.OPORA.exists(), reason="нет файла опоры")
def test_real_opora_aligns_with_dev_pairs_and_json_is_valid():
    from models_v2.gl3v.lgbm_h22n import panel
    pr = panel.build_matrix(S.EXT)[0]
    sp = SU.load(pr)
    assert 0.75 < sp.has.mean() < 0.9 and len(sp.has) == len(pr)  # без опоры — строки до 10.2015 (около 18 % пар dev)
    assert sp.has[(pr["date"] >= "2017-01-01").to_numpy()].all()
    assert json.loads(S.OPORA.with_suffix(".json").read_text())["h"] == 22
