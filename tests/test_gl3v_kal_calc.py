"""Калибровка уровня: применение (`kal/calc.py`), правило выбора (`kal/evalu.py`), состав регистрации (`kal/spec.py`). Мутанты — копии модулей в `scratchpad/gl3v/R3KAL/`."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import m17
from models_v2.gl3v.kal import calc, evalu, spec

MUT = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3KAL")


def _mutant(mod, name: str, old: str, new: str):
    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert src.count(old) == 1, f"якорь {name!r}: {src.count(old)} вхождений"
    MUT.mkdir(parents=True, exist_ok=True)
    p = MUT / f"{mod.__name__.rsplit('.', 1)[-1]}_{name}.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    sp = importlib.util.spec_from_file_location(f"{mod.__package__}.{p.stem}", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _df(n=100):
    d = pd.date_range("2017-01-02", periods=n, freq="D")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"date": d, "ticker": "A", "rv": np.exp(rng.normal(0, .4, n)), "f": np.exp(rng.normal(0, .2, n)), "tp": d + pd.Timedelta(days=2)})


def test_registration_size_and_ids():
    pairs = spec.reg_pairs()
    assert len(pairs) == 149 and len(set(pairs)) == 149 and len(spec.reg_pairs_v1()) == 120 and len(spec.reg_pairs_v2()) == 29
    assert not [p for p in pairs if p[0].endswith("KL0")]
    assert all((c.model, c.h) not in {("LGB", 1), ("HYB", 1), ("HYB", 5)} or not c.variants for c in spec.CELLS)
    assert not [p for p in spec.reg_pairs_v1() if p[0].endswith("KL6b") or ".HYB." in p[0]]  # прежние 120 — без КЛ6b и гибрида


def test_included_cells_have_no_variants_and_ln_only_variants_respected():
    assert spec.cell("LGB", 1).included and spec.cell("LGB", 1).variants == ()
    assert spec.cell("GJR", 5).variants == ("KL3", "KL4", "KL5", "KL6", "KL6b")
    assert not set(spec.LN_ONLY) & set(spec.cell("LGB", 22).variants)
    assert "KL5" not in spec.cell("HARC", 5).variants


def test_calibrate_refuses_included_cell_and_second_application():
    c = spec.cell("HARJ", 5)
    out = calc.calibrate(_df(), "KL3", c)
    assert out["f"].ne(_df()["f"]).any() and out.attrs["kal"] == "KL3"
    with pytest.raises(spec.AlreadyCalibrated):
        calc.calibrate(out, "KL3", c)
    with pytest.raises(spec.AlreadyCalibrated):
        calc.calibrate(_df(), "KL3", spec.cell("LGB", 1))
    with pytest.raises(ValueError):
        calc.calibrate(_df(), "KL1", spec.cell("GJR", 5))


def test_mutant_double_application_caught():
    m = _mutant(calc, "bez_zashchity", 'if c.included or df.attrs.get("kal"):', "if False:")
    out = m.calibrate(_df(), "KL3", spec.cell("HARJ", 5))
    again = m.calibrate(out, "KL3", spec.cell("HARJ", 5))  # мутант молча калибрует повторно
    with pytest.raises(spec.AlreadyCalibrated):
        calc.calibrate(out, "KL3", spec.cell("HARJ", 5))
    assert again["f"].ne(out["f"]).any()  # мутант отличим: повторное применение меняет ряд


def _fake_series(drop_ticker: bool):
    P = calc._tp_table()
    d = P[["date", "ticker", "y1"]].dropna().rename(columns={"y1": "rv"})
    d = d[d["date"].dt.year >= 2017]
    d = d[d["ticker"] != "AFLT"] if drop_ticker else d
    d = d.assign(f=d["rv"] * 1.1)[["date", "ticker", "rv", "f"]]

    class S:
        key = "fake"

        @staticmethod
        def load(h):
            return [d], []
    return lambda: [S]


def test_sixteen_tickers_refused(monkeypatch):
    monkeypatch.setattr(calc, "series", _fake_series(True))
    with pytest.raises(calc.TickerRefusal):
        calc.load_frames("fake", 1)
    monkeypatch.setattr(calc, "series", _fake_series(False))
    assert calc.load_frames("fake", 1)[0]["ticker"].nunique() == 17


def test_mutant_no_ticker_check_caught(monkeypatch):
    m = _mutant(calc, "bez_17", 'if m["ticker"].nunique() != N_TICKERS:', "if False:")
    monkeypatch.setattr(m, "series", _fake_series(True))
    assert m.load_frames("fake", 1)[0]["ticker"].nunique() == 16  # мутант пропускает 16 бумаг
    monkeypatch.setattr(calc, "series", _fake_series(True))
    with pytest.raises(calc.TickerRefusal):
        calc.load_frames("fake", 1)


def test_m17_refuses_sixteen_tickers_in_check():
    rng = np.random.default_rng(1)
    d = pd.date_range("2017-01-02", periods=30, freq="D")
    fr = [pd.DataFrame({"date": d, "ticker": f"T{i}", "rv": np.exp(rng.normal(0, .3, 30)), "f": 1.0}) for i in range(16)]
    L = evalu.pair_L([pd.concat(fr)], [pd.concat(fr).assign(f=1.1)])
    with pytest.raises(m17.M17Refusal):
        evalu.check(L.assign(year=2019), 1, "full")


def _L(better: bool, n=300):
    rng = np.random.default_rng(2)
    d = pd.date_range("2017-01-02", periods=n, freq="B")
    rows = []
    for i in range(17):
        a = rng.normal(0, 1, n) * 0.1 + (0.2 if better else -0.2)
        rows.append(pd.DataFrame({"date": d, "ticker": f"T{i}", "rv": 1.0, "year": d.year, "a": 1.0 - a * 0 + 0.0, "b": 1.0 + a}))
    return pd.concat(rows, ignore_index=True)


def test_contrast_sign_and_zero():
    good = evalu.contrast_p(_L(True), 1, [2017, 2018])
    bad = evalu.contrast_p(_L(False), 1, [2017, 2018])
    same = evalu.contrast_p(_L(True).assign(b=lambda x: x["a"]), 1, [2017, 2018])
    assert good["p1"] < 1e-6 and bad["p1"] > 0.999 and same["p1"] == 1.0


def _d(rel, yb, p, m):
    return {"rel_pct": rel, "years_better": yb, "dm_p1": p, "M17": m}


def test_choose_rule_known_answers():
    ok = _d(1.0, 4, 0.05, 1.000)
    assert evalu.choose({"KL3": ok}) == "KL3"
    assert evalu.choose({"KL3": _d(0.4, 4, .05, 1)}) == "KL0"  # снижение < 0,5 %
    assert evalu.choose({"KL3": _d(1.0, 2, .05, 1)}) == "KL0"  # лет < 3
    assert evalu.choose({"KL3": _d(1.0, 4, .10, 1)}) == "KL0"  # p не < 0,10
    # простая принимается, если не хуже лучшей более чем на 0,5 %; иначе берётся лучшая из принятых по правилу порядка
    assert evalu.choose({"KL1": _d(1.0, 4, .05, 1.004), "KL6": _d(1.5, 5, .01, 1.000)}) == "KL1"
    assert evalu.choose({"KL1": _d(1.0, 4, .05, 1.006), "KL6": _d(1.5, 5, .01, 1.000)}) == "KL6"


def test_mutant_rule_thresholds_caught():
    m = _mutant(evalu, "p_nestrogo", "d[\"dm_p1\"] < P_MAX", "d[\"dm_p1\"] <= P_MAX")
    assert m.choose({"KL3": _d(1.0, 4, 0.10, 1)}) == "KL3" and evalu.choose({"KL3": _d(1.0, 4, 0.10, 1)}) == "KL0"
    m2 = _mutant(evalu, "bez_lety", "d[\"years_better\"] >= YEARS_MIN and ", "")
    assert m2.choose({"KL3": _d(1.0, 0, .05, 1)}) == "KL3" and evalu.choose({"KL3": _d(1.0, 0, .05, 1)}) == "KL0"


def test_pipeline_known_answer_biased_forecast_is_fixed_and_sign_not_swapped():
    rng = np.random.default_rng(3)
    d = pd.date_range("2017-01-02", periods=400, freq="B")
    fr = pd.concat([pd.DataFrame({"date": d, "ticker": f"T{i}", "rv": np.exp(rng.normal(0, 0.3, 400) - 0.045), "f": 0.5, "tp": d + pd.Timedelta(days=1)})
                    for i in range(17)], ignore_index=True)
    c = spec.cell("HARJ", 1)
    cal = calc.calibrate(fr, "KL3", c)
    r = evalu.check(evalu.pair_L([fr], [cal]), 1, "full")
    assert r["rel_pct"] > 30 and r["n_impr"] == 17 and r["dm_p1"] < 1e-6 and r["M17"] < r["M17_KL0"]
    back = evalu.check(evalu.pair_L([cal], [fr]), 1, "full")
    assert back["rel_pct"] < -30 and back["dm_p1"] > 0.999  # перепутанный знак: калиброванный ряд как база


def test_real_series_loads_with_tplus_and_17_tickers():
    fr = calc.load_frames("t1_final", 5)
    assert len(fr) == 1 and fr[0]["ticker"].nunique() == 17 and (fr[0]["tp"] > fr[0]["date"]).all()
