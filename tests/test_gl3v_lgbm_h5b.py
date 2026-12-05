"""Лист В14-H5R5 (`models_v2/gl3v/lgbm_h5b`): синтетика + мутанты. Сети и реальных данных нет."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h5b import checks, judge, market, panel, spec, t19, train

DATES = pd.bdate_range("2017-01-02", periods=330)
TICK = ["MTLR"] + [f"T{i:02d}" for i in range(16)]


def synth_panel(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.5, len(DATES))
    rows = [(d, t, float(np.exp(-8 + f[k] + rng.normal(0, 0.4)))) for k, d in enumerate(DATES) for t in TICK]
    return pd.DataFrame(rows, columns=["date", "ticker", "rv_pit"])


def same(a: pd.DataFrame, b: pd.DataFrame, upto) -> bool:
    a, b = a[a["date"] <= upto].reset_index(drop=True), b[b["date"] <= upto].reset_index(drop=True)
    return a.equals(b)


def perturbed(P: pd.DataFrame, after) -> pd.DataFrame:
    return P.assign(rv_pit=np.where(P["date"] > after, P["rv_pit"] * 1000.0, P["rv_pit"]))


def test_pit_inputs_do_not_see_rv_after_x():
    """Порча RV после X ×1000 не меняет входы строк ≤ X (побитно) у всех конфигураций с рыночными входами."""
    P, X = synth_panel(), DATES[290]
    for cid in ("H5-19", "H5-19.S", "H5-18.C"):
        a, b = market.inputs(P, spec.CONFIGS[cid]), market.inputs(perturbed(P, X), spec.CONFIGS[cid])
        if cid != "H5-19.S":  # у «сдвига» цикл по датам: поздние значения попадают в начало ряда — контроль, не вход (обучающие строки 2014–2015)
            assert same(a, b, X)


def test_mutant_value_of_day_d_plus_1_is_caught(monkeypatch):
    """Мутант «вход рынка с датой d+1»: PIT-проверка обязана упасть (входы строк ≤ X меняются при порче RV после X)."""
    P, X = synth_panel(), DATES[290]
    monkeypatch.setattr(market, "_align", lambda s: s.shift(-1))
    a, b = market.inputs(P, spec.CONFIGS["H5-18"]), market.inputs(perturbed(P, X), spec.CONFIGS["H5-18"])
    assert not same(a, b, X)


def test_mutant_long_window_plus_1_is_caught(monkeypatch):
    """Мутант «окно mean252 до d+1»: SHARE строк ≤ X меняется при порче RV после X."""
    P, X = synth_panel(), DATES[290]
    monkeypatch.setattr(market, "_long_mean", lambda g: g["rv_pit"].transform(lambda s: s.rolling(spec.WIN_LONG, min_periods=spec.MIN_LONG).mean().shift(-1)))
    a, b = market.inputs(P, spec.CONFIGS["H5-19"]), market.inputs(perturbed(P, X), spec.CONFIGS["H5-19"])
    assert not same(a[["date", "ticker", "SHARE"]], b[["date", "ticker", "SHARE"]], X)


def test_shift_control_rolls_dates_and_recomputes_d():
    P = synth_panel()
    r, s = market.inputs(P, spec.CONFIGS["H5-18"]), market.inputs(P, spec.CONFIGS["H5-18.S"])
    m1 = r.groupby("date")["M1"].first().to_numpy()
    m1s = s.groupby("date")["M1"].first().to_numpy()
    assert np.array_equal(m1s[spec.SHIFT:], m1[:-spec.SHIFT]) and not np.array_equal(m1s, m1)
    L, _ = market.level_frame(P)
    d1 = s.merge(L, on=["date", "ticker"])
    assert np.allclose(d1["D1"], d1["l1"] - d1["M1"], equal_nan=True)


def test_constant_control_is_zero_and_nest_without_extra():
    P = synth_panel()
    c = market.inputs(P, spec.CONFIGS["H5-19.C"])
    assert (c[list(spec.CONFIGS["H5-19.C"].extra)] == 0.0).all().all()
    pr = P.assign(tp=P["date"])
    X15 = np.arange(len(pr) * 15, dtype=float).reshape(len(pr), 15)
    assert market.assemble(pr, X15, None, ()) is X15  # вложение: без добавленных столбцов матрица GF175 побитно
    X = market.assemble(pr, X15, market.inputs(P, spec.CONFIGS["H5-18"]), spec.CONFIGS["H5-18"].extra)
    assert X.shape == (len(pr), 21) and np.array_equal(X[:, :15], X15)


def test_market_needs_enough_tickers_and_positive_rv():
    P = synth_panel()
    few = P[P["ticker"].isin(TICK[:10])]
    assert market.inputs(few, spec.CONFIGS["H5-18"])["M1"].isna().all()  # < 12 бумаг — пусто, не подставляется
    with pytest.raises(ValueError):
        market.level_frame(P.assign(rv_pit=0.0))


def test_guard_refuses_t_plus_after_2021_and_filter_at_read(tmp_path):
    pr = pd.DataFrame({"date": [pd.Timestamp("2021-12-30")], "tp": [pd.Timestamp("2022-01-03")]})
    with pytest.raises(SystemExit):
        panel.guard(pr)
    p = tmp_path / "x.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2021-12-30", "2022-01-03"]), "ticker": ["A", "A"], "rv": [1.0, 2.0]}).to_parquet(p)
    d = panel.read_filtered(p, ["date", "ticker", "rv"], [])
    assert len(d) == 1 and d["date"].max() == pd.Timestamp("2021-12-30")


def test_cache_key_changes_with_every_input():
    c = spec.CONFIGS["H5-18"]
    k = train.key_of(c, 42, 2017, "d", "c")
    assert k != train.key_of(c, 43, 2017, "d", "c") and k != train.key_of(c, 42, 2019, "d", "c") and k != train.key_of(c, 42, 2017, "d2", "c") and k != train.key_of(c, 42, 2017, "d", "c2")
    assert k != train.key_of(spec.CONFIGS["H5-18.C"], 42, 2017, "d", "c") and k != train.key_of(spec.CONFIGS["H5-19"], 42, 2017, "d", "c")


def test_order_check_catches_edited_card_and_early_series(tmp_path):
    doc, out = tmp_path / "doc", tmp_path / "out"
    doc.mkdir(), out.mkdir()
    for fn in checks.REG_IDS.values():
        (doc / fn).write_text("текст " + fn)
    rows = "".join(f"| {cid} | `x` | {hashlib.sha256((doc / fn).read_bytes()).hexdigest()} | 2099-01-01 00:00:00 MSK |\n" for cid, fn in checks.REG_IDS.items())
    (doc / "REGISTR.md").write_text(rows)
    assert checks.order_problems(doc, out) == []
    (out / "X.h5.s42.a2017.abc.json").write_text("{}")  # файл обучения раньше регистрации (2099)
    assert any("раньше регистрации" in b for b in checks.order_problems(doc, out))
    (doc / "H5-18.md").write_text("правка после регистрации")
    assert any("H5-18.md" in b for b in checks.order_problems(doc, out))


def synth_frames(better: bool, seeds: int = 3) -> tuple:
    """Кадры 17 бумаг × 2017–2021, 5 последних дат 2019 года имеют t⁺ в 2020 (85 строк хвоста)."""
    dates = pd.bdate_range("2017-01-02", "2021-12-24")
    rng = np.random.default_rng(7)
    D = np.repeat(dates, 17)
    T = np.tile(TICK, len(dates))
    tp = pd.Series(D).groupby(T).shift(-5).fillna(pd.Timestamp("2021-12-30")).to_numpy()
    rv = np.exp(rng.normal(-8, 0.5, len(D)))
    base, cand = [], []
    for s in range(seeds):
        F = rv * np.exp(rng.normal(0, 0.8, len(D)))
        G = rv * np.exp(rng.normal(0, 0.2 if better else 0.8, len(D)))
        k = dict(date=D, ticker=T, rv=rv, tp=tp)
        base.append(pd.DataFrame({**k, "F": F, "G": F}))
        cand.append(pd.DataFrame({**k, "F": F, "G": G}))
    return base, cand


def test_judge_known_good_candidate_passes_and_sign_flip_fails(monkeypatch):
    base, cand = synth_frames(True)
    b, c = judge.seed_pairs(base, cand)
    m = judge.metrics(b, c)
    cond = judge.conditions(m, {"сдвиг": 0.0, "константа": 0.0})
    assert m["эффект dev, %"] > 0.5 and judge.verdict(cond) == "принята", cond
    assert not judge.conditions(m, {"сдвиг": m["эффект dev, %"], "константа": 0.0})["(vii)"]  # контроль не меньше половины эффекта
    b2, c2 = judge.seed_pairs(cand, base)  # перепутанный знак: кандидат хуже базы
    m2 = judge.metrics(b2, c2)
    assert m2["эффект dev, %"] < 0 and not judge.conditions(m2, {"сдвиг": 0.0, "константа": 0.0})["(i)"]


def test_judge_candidate_equal_to_base_is_rejected():
    base, _ = synth_frames(True)
    b, c = judge.seed_pairs(base, base)
    m = judge.metrics(b, c)
    assert m["эффект dev, %"] == 0.0 and judge.verdict(judge.conditions(m, {"сдвиг": 0.0, "константа": 0.0})).startswith("отказ")


def test_judge_tail_must_have_85_rows():
    base, cand = synth_frames(True)
    cut = lambda f: f[~((f["date"].dt.year == 2019) & (f["tp"] > pd.Timestamp("2019-12-31")))].reset_index(drop=True)  # noqa: E731
    b, c = judge.seed_pairs([cut(f) for f in base], [cut(f) for f in cand])
    with pytest.raises(ValueError):
        judge.metrics(b, c)


def test_t19_refused_for_not_accepted_stage():
    with pytest.raises(SystemExit):
        t19.run_stage("H5-18", False, [], None, None)
