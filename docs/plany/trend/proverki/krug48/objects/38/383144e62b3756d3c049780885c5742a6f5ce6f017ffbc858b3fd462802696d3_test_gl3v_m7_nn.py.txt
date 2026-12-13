"""M7-R, LSTM/GRU: очистка по t⁺, PIT признаков, одинаковость кэша dev/full, зёрна, охрана регистрации, дыра в прогнозе."""
import models_v2.s14  # noqa: F401  № 152: torch на 1 поток до любых вычислений torch (lightgbm/xgboost в том же процессе)
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data as D
from models_v2.gl3v.m7 import nn, run, spec


@pytest.fixture(autouse=True)
def tiny(monkeypatch):
    monkeypatch.setattr(spec, "EPOCHS", 2)
    monkeypatch.setattr(spec, "SEEDS", (1, 2))


def panel(n_years_end="2019-06-28", seed=0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2014-06-02", n_years_end)
    g = pd.DataFrame(rng.standard_normal((len(d), len(spec.FC))), columns=spec.FC)
    g["rv"] = np.exp(rng.standard_normal(len(d)) * 0.3) * 1e-4
    g["date"], g["ticker"] = d, "X"
    return D._add_targets(g)


def test_split_purges_by_t_plus():
    g = panel()
    for h in (1, 5, 22):
        tr, va, te = nn.split(g, h, 2018)
        tp = pd.to_datetime(g[f"tp{h}"])
        assert tp.iloc[tr].max() <= pd.Timestamp(2016, 12, 31)
        assert (g["date"].iloc[va].dt.year == 2017).all() and tp.iloc[va].max() <= pd.Timestamp(2017, 12, 31)
        assert (g["date"].iloc[te].dt.year == 2018).all() and not set(tr) & set(te)


def test_future_features_do_not_change_past_predictions_and_shift_mutation_is_caught():
    g = panel()
    a = nn.run_step(g, 1, 2018, "gru")
    cut = a["date"].iloc[100]
    g2 = g.copy()
    m = g2["date"] > cut
    g2.loc[m, spec.FC] = g2.loc[m, spec.FC].values * 3.0
    g2.loc[m, "rv"] = g2.loc[m, "rv"] * 5          # меняются и будущие факты (цели не в обучении шага Y)
    g2 = D._add_targets(g2.drop(columns=[c for c in g2.columns if c.startswith(("y", "tp"))]))
    b = nn.run_step(g2, 1, 2018, "gru")
    k = a["date"] <= cut
    np.testing.assert_array_equal(a.loc[k, "yh1"].values, b.loc[b["date"] <= cut, "yh1"].values)
    # мутация: признаки сдвинуты на +1 день (в строку t попадают значения дня t+1) — прошлое начинает зависеть от будущего
    mut = g.copy()
    mut[spec.FC] = mut[spec.FC].shift(-1).ffill().values
    mut2 = g2.copy()
    mut2[spec.FC] = mut2[spec.FC].shift(-1).ffill().values
    ma, mb = nn.run_step(mut, 1, 2018, "gru"), nn.run_step(mut2, 1, 2018, "gru")
    assert not np.array_equal(ma.loc[ma["date"] <= cut, "yh1"].values, mb.loc[mb["date"] <= cut, "yh1"].values)


def test_dev_panel_equals_full_panel_predictions():
    full = panel("2019-06-28")
    dev = full[full["date"] <= "2018-12-31"].drop(columns=[c for c in full.columns if c.startswith(("y", "tp"))])
    dev = D._add_targets(dev.reset_index(drop=True))
    a, b = nn.run_step(dev, 5, 2018, "lstm"), nn.run_step(full, 5, 2018, "lstm")
    pd.testing.assert_frame_equal(a.drop(columns="sec"), b.drop(columns="sec"))


def test_seeds_differ_and_average_is_geometric():
    r = nn.run_step(panel(), 1, 2018, "lstm")
    assert not np.allclose(r["yh1"], r["yh2"])
    c = pd.DataFrame({"yh1": [0.0], "yh2": [np.log(4.0)]})
    assert run.seed_mean(c).iloc[0] == pytest.approx(2.0)     # геометрическое; среднее в уровне дало бы 2,5


def test_guard_refuses_without_registration(monkeypatch):
    monkeypatch.setattr(run.reestr, "read", lambda *a, **k: [])
    with pytest.raises(SystemExit):
        run.guard("LSTM", "dev")
    rows = [{"kind": "reg", "id": "M7.LSTM.dev", "h": str(h), "code_sha": "old"} for h in spec.HORIZONS]
    monkeypatch.setattr(run.reestr, "read", lambda *a, **k: rows)
    with pytest.raises(SystemExit):
        run.guard("LSTM", "dev")


def test_finish_refuses_hole_in_forecast(monkeypatch, tmp_path):
    monkeypatch.setattr(spec, "OUT", tmp_path)
    p = panel("2019-06-28")
    pr = D.pairs(p, 1)
    pr = pr[pr["date"].dt.year.isin(spec.STEPS["dev"])]
    fr = pr[["date", "ticker"]].assign(f=1e-4, step=0).iloc[:-3]
    with pytest.raises(SystemExit):
        run.finish("LSTM", "dev", 1, fr, p)
