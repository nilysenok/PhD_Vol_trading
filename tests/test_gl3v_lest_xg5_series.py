"""Ряды лестницы XG5: входы действительно подаются в модель (синтетика известного ответа), PIT («закрыто + 1» ловится), нет 2026, К0 без калибровки, регистрация до ряда, отказ перезаписи, воспроизведение K2 побитно."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.lest_xg5 import frames, series as SR, spec as S
from models_v2.gl3v.stat import series as sser
from models_v2.gl3v.t2 import steps as T2
from models_v2.gl3v.t2s5 import calc as xc
from models_v2.gl3v.upr8 import spec as U

END = lambda y: np.datetime64(f"{y}-12-31")  # noqa: E731


@pytest.fixture(scope="module")
def ctx():
    return xc.make_ctx(S.H)


def _rmse_on_known_target(ctx, step, monkeypatch, year=2019) -> float:
    """Цель = ln rv_w0 (известный ответ): ряд ступени с входом rv_w0 обязан её приближать."""
    w = ctx.X[:, 1].astype(float)
    t = np.log(np.clip(w, 1e-9, None))
    valid = np.isfinite(t)
    monkeypatch.setattr(ctx, "target", lambda kind: (t, valid), raising=False)
    monkeypatch.setattr(ctx, "back", lambda kind, yhat, idx: yhat, raising=False)
    df, _ = SR.series(ctx, step, 42, (year,))
    te = ctx.test(year, valid)
    return float(np.sqrt(np.mean((df["F"].to_numpy() - t[te]) ** 2)))


def test_inputs_are_fed_known_answer_and_wrong_column_caught(ctx, monkeypatch):
    honest = _rmse_on_known_target(ctx, S.STEPS["XL1"], monkeypatch)
    assert honest < 0.25
    monkeypatch.setattr(SR, "idx_of", lambda c, names: [2])  # мутант: вместо rv_w0 подан rv_m0
    wrong = _rmse_on_known_target(ctx, S.STEPS["XL1"], monkeypatch)
    assert wrong > 0.4 and wrong > 2 * honest


def test_input_counts_equal_card(ctx):
    got = {k: len(SR.idx_of(ctx, st.cols)) for k, st in S.STEPS.items() if not st.existing}
    assert got == {"XL1": 1, "XL2": 3, "XL3": 4, "XL4": 4, "XL5": 4, "XL6": 4}
    assert [ctx.cols[i] for i in SR.idx_of(ctx, S.STEPS["XL3"].cols)] == ["rv_d0", "rv_w0", "rv_m0", "jump"]
    with pytest.raises(AssertionError):
        SR.idx_of(ctx, ("rv_w0", "нет_такого_входа"))


def test_single_input_model_uses_that_input_despite_colsample(ctx):
    """colsample_bytree 0,6 при одном входе: дерево строится на единственном столбце (поведение библиотеки зафиксировано)."""
    st = S.STEPS["XL1"]
    X, (t, valid) = ctx.X[:, SR.idx_of(ctx, st.cols)], ctx.target("abs")
    m, n, _ = xc.fit_anchor(ctx, X, t, valid, SR.cfg_of(st), 2019, 42)
    assert m.n_features_in_ == 1 and n >= 1
    tdf = m.get_booster().trees_to_dataframe()
    assert set(tdf["Feature"]) <= {"f0", "Leaf"} and (tdf["Feature"] == "f0").any()


def test_pit_probe_honest_zero(ctx):
    for k in ("XL3", "XL4"):
        assert SR.pit_probe(ctx, S.STEPS[k], 2019, 42) == 0.0


def test_pit_probe_sensitive_to_closed_plus_one(ctx):
    """Проба не слепа: обучение на парах с t⁺ ≤ 31.12.A («закрыто + 1») даёт ненулевое расхождение; на закрытых — ровно 0."""
    valid = ctx.target("abs")[1]
    closed = np.flatnonzero((ctx.tp <= END(2018)) & valid)
    leaky = np.flatnonzero((ctx.tp <= END(2019)) & valid)
    assert SR.pit_probe(ctx, S.STEPS["XL3"], 2019, 42, rows=closed) == 0.0
    assert SR.pit_probe(ctx, S.STEPS["XL3"], 2019, 42, rows=leaky) > 0.0


def test_mutation_closed_plus_one_caught_in_fit_path(ctx, monkeypatch):
    valid = ctx.target("abs")[1]
    monkeypatch.setattr(ctx, "full", lambda A, v: np.flatnonzero((ctx.tp <= END(A)) & valid), raising=False)
    with pytest.raises(AssertionError):
        SR.pit_probe(ctx, S.STEPS["XL3"], 2019, 42)
    monkeypatch.undo()
    monkeypatch.setattr(ctx, "block", lambda b, v: (np.flatnonzero((ctx.tp <= END(b)) & valid), np.flatnonzero((ctx.year == b) & (ctx.tp <= END(b)) & valid)), raising=False)
    with pytest.raises(AssertionError):
        SR.pit_probe(ctx, S.STEPS["XL4"], 2019, 42)


def test_no_2026_in_series(ctx):
    with pytest.raises(ValueError):
        SR.series(ctx, S.STEPS["XL3"], 42, (2025, 2026))
    df, _ = SR.series(ctx, S.STEPS["XL3"], 42, (2025,))
    assert pd.to_datetime(df["date"]).max() <= pd.Timestamp("2025-12-31") and df["step"].max() == 2025


def test_k2_reproduced_bitwise_by_our_series(ctx):
    k2 = S.Step("K2", tuple(xc.group_names("F7", S.H)), 200, None, (42,), 1)
    mine, _ = SR.series(ctx, k2, 42, S.DEV_YEARS)
    saved = pd.read_parquet(U.ROOT / "data/regen/gl3v/T2/T2S5.K2_h5_dev_s42.parquet")
    assert len(mine) == len(saved) and (mine["ticker"].to_numpy() == saved["ticker"].to_numpy()).all()
    assert np.max(np.abs(mine["F"].to_numpy() - saved["F"].to_numpy())) <= 1e-9


def test_control_record_reproduces_saved_series_and_metric():
    """Запись контроля воспроизведения (`--control`): М17 опор и I5·К1 = записанным до 1e-6; ряды K2 (наш код) и I4 (`gbm.xgb_series`) = сохранённым до 1e-9."""
    import json
    p = S.REZ / "CONTROL.json"
    if not p.exists():
        pytest.skip("контроль ещё не запускался")
    c = json.loads(p.read_text())
    assert c["ok"] is True
    for k in ("I5K1_dev", "I5K1_full", "K2_dev", "K2_full"):
        assert abs(c[k][0] - c[k][1]) <= 1e-6, k
    assert c["K2_series_maxdiff"] <= 1e-9 and c["I4_series_maxdiff"] <= 1e-9


def test_k0_is_raw_series_k1_is_calibrated():
    raw = sser.read_frame(U.series_path("XG5", "I5", "dev", 42))
    k0, k1 = frames.final("I5", "К0", "dev")[0], frames.final("I5", "К1", "dev")[0]
    key = ["date", "ticker"]
    m0 = raw.merge(k0, on=key, suffixes=("", "_k0"))
    assert len(m0) == len(raw) and np.array_equal(m0["f"].to_numpy(), m0["f_k0"].to_numpy())  # К0: ряд как есть
    m1 = raw.merge(k1, on=key, suffixes=("", "_k1"))
    assert np.max(np.abs(m1["f"].to_numpy() - m1["f_k1"].to_numpy())) > 1e-6  # К1: поправка КЛ1 применена


def test_mutation_k0_gets_calibration_caught(monkeypatch):
    """Мутант: К0 получает КЛ1 — тест К0 = ряд как есть падает."""
    monkeypatch.setattr(S, "KL_OF", {"К0": "KL1", "К1": "KL1"})
    raw = sser.read_frame(U.series_path("XG5", "I5", "dev", 42))
    k0 = frames.final("I5", "К0", "dev")[0]
    m0 = raw.merge(k0, on=["date", "ticker"], suffixes=("", "_k0"))
    assert not np.array_equal(m0["f"].to_numpy(), m0["f_k0"].to_numpy())


def test_jump_presence():
    assert frames.jump_everywhere("I4") and frames.jump_everywhere("I5") and frames.jump_everywhere("XL3")  # семейство jump*
    assert not frames.jump_everywhere("I4", strict=True)  # точный вход `jump` есть не на каждом якоре зёрен 43, 44 (там jump_lag1, jump_lag22)
    assert frames.jump_everywhere("XL3", strict=True) and not frames.jump_everywhere("XL1") and not frames.jump_everywhere("XL2")
    assert [frames.present_everywhere("I4", (c,)) for c in ("rv_d0", "rv_w0", "rv_m0")] == [True] * 3


def test_compute_requires_registration_refuses_overwrite_and_checks_determinism(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    reg = tmp_path / "REESTR.csv"
    with pytest.raises(SystemExit):
        SR.compute("XL3", "dev", ctx, reg)  # нет регистрации — нет ряда (№ 164, № 174)
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").glob("*.parquet"))
    reestr.register(S.rid("XL3", "К0"), "LAD", "LAD.XG5", "dev", "изменённый-код", "p" * 8, f"карточка {S.card_sha()[:16]}", reg, h=S.H)
    reestr.register(S.rid("XL3", "К1"), "LAD", "LAD.XG5", "dev", S.code_sha(), "p" * 8, f"карточка {S.card_sha()[:16]}", reg, h=S.H)
    with pytest.raises(SystemExit):
        SR.compute("XL3", "dev", ctx, reg)  # sha кода в регистрации ≠ текущему: код менялся после регистрации
    reg2 = tmp_path / "REESTR2.csv"
    for v in S.VARIANTS:
        reestr.register(S.rid("XL3", v), "LAD", "LAD.XG5", "dev", S.code_sha(), "p" * 8, f"карточка {S.card_sha()[:16]}", reg2, h=S.H)
    reg = reg2
    [p] = SR.compute("XL3", "dev", ctx, reg)
    assert p.exists() and p.with_suffix(".json").exists()
    with pytest.raises(SystemExit):
        SR.compute("XL3", "dev", ctx, reg)  # перезапись запрещена (№ 214)
    df = pd.read_parquet(p)
    assert df["step"].min() == 2017 and df["step"].max() == 2021
    [q] = SR.compute("XL3", "add", ctx, reg)
    add = pd.read_parquet(q)
    assert add["step"].min() == 2022 and add["step"].max() == 2025 and pd.to_datetime(add["date"]).max() <= pd.Timestamp("2025-12-31")
    q.unlink()
    q.with_suffix(".json").unlink()
    dev = pd.read_parquet(p)
    dev.loc[dev["step"] == 2021, "F"] *= 1.0000001  # мутант: ряд dev подменён — пересчёт 2021 расходится
    dev.to_parquet(p)
    with pytest.raises(AssertionError):
        SR.compute("XL3", "add", ctx, reg)
