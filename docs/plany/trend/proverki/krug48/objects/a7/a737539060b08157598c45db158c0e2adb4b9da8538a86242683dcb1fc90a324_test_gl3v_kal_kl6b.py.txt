"""КЛ6b (толкование (31)) и гибрид h22 (`VERIFY_KAL.md`, п. 3): известный ответ — EWMA отношения y/F; мутант — EWMA логарифма; формулировки ячеек; сверка `KAL_OSN`.

Мутанты — копии `pit.py` в `scratchpad/gl3v/R3KAL2/`. Тест в сеть не ходит.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import calc, evalu, pit, report, spec

SRC = Path(pit.__file__)
MUT = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3KAL2")
OSN = spec.KAL_DOC / "KAL_OSN.csv"


def _frame(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.date_range("2017-01-02", periods=n, freq="D")
    return pd.DataFrame({"date": d, "ticker": "A", "rv": np.exp(rng.normal(0, 0.8, n)), "f": np.exp(rng.normal(0, 0.3, n)), "tp": d + pd.Timedelta(days=3)})


def _manual(df: pd.DataFrame, half: int, minp: int, ratio: bool) -> np.ndarray:
    """Независимый счёт по строкам: взвешенное среднее отношения (или логарифма) по закрытым парам."""
    d, tp = df["date"].to_numpy(), df["tp"].to_numpy()
    grid = np.unique(np.concatenate([d, tp]))
    r = (df["rv"] / df["f"]).to_numpy()
    out = np.ones(len(df))
    for i in range(len(df)):
        m = tp <= d[i]
        if m.sum() < minp:
            continue
        w = 0.5 ** ((np.searchsorted(grid, d[i]) - np.searchsorted(grid, tp[m])) / half)
        out[i] = (w * r[m]).sum() / w.sum() if ratio else np.exp((w * np.log(r[m])).sum() / w.sum())
    return out


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(pit, "HALF_LIFE", 5)
    monkeypatch.setattr(pit, "MIN_PAIRS", 4)


def test_kl6b_known_answer_ewma_of_ratio(small):
    df = _frame()
    exp = _manual(df, 5, 4, ratio=True)
    got = pit.factor(df, "KL6b")
    assert np.allclose(got, exp, rtol=1e-12, atol=0) and (exp != 1).any()
    assert not np.allclose(got, pit.factor(df, "KL6"))  # КЛ6 ≠ КЛ6b (Йенсен)
    assert (got >= pit.factor(df, "KL6") - 1e-15).all()  # среднее отношения не ниже exp(среднее логарифма)


def test_kl6b_constant_ratio_gives_that_ratio(small):
    df = _frame().assign(f=lambda x: x["rv"] / 2.5)
    c = pit.factor(df, "KL6b")
    assert np.allclose(c[c != 1.0], 2.5) and (c != 1.0).any()


def _mutant(name: str, old: str, new: str):
    src = SRC.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"якорь мутанта {name!r}: {src.count(old)} вхождений"
    MUT.mkdir(parents=True, exist_ok=True)
    p = MUT / f"pit_{name}.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    sp = importlib.util.spec_from_file_location(f"pit_{name}", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _caught(m) -> bool:
    m.HALF_LIFE, m.MIN_PAIRS = 5, 4
    df = _frame()
    return not np.allclose(m.factor(df, "KL6b"), _manual(df, 5, 4, ratio=True), rtol=1e-12, atol=0)


def test_honest_kl6b_not_caught(small):
    assert not _caught(_mutant("chestnyj", "kt = np.searchsorted(grid, tp[g])", "kt = np.searchsorted(grid, tp[g])"))


def test_mutant_kl6b_is_ewma_of_log_caught(small):
    """КЛ6b как exp(EWMA ln r) — то есть КЛ6 под именем КЛ6b."""
    assert _caught(_mutant("kl6b_log", 'return _ewma(df, ratio=variant == "KL6b")', "return _ewma(df, ratio=False)"))


def test_mutant_kl6b_ratio_but_exp_caught(small):
    assert _caught(_mutant("kl6b_exp", "(s / w if ratio else np.exp(s / w))", "np.exp(s / w)"))


def test_mutant_kl6b_future_pair_caught(small):
    m = _mutant("kl6b_plus_one", "kt = np.searchsorted(grid, tp[g])", "kt = np.maximum(np.searchsorted(grid, tp[g]) - 1, 0)")
    m.HALF_LIFE, m.MIN_PAIRS = 5, 4
    df = _frame(n=120)
    cut = pd.Timestamp("2017-03-20")
    df2 = df.copy()
    df2.loc[df2["tp"] > cut, "rv"] *= 7.0
    past = (df["date"] <= cut).to_numpy()
    assert not np.array_equal(m.factor(df, "KL6b")[past], m.factor(df2, "KL6b")[past])
    assert np.array_equal(pit.factor(df, "KL6b")[past], pit.factor(df2, "KL6b")[past])  # честный путь — PIT


def test_kl6b_registered_where_kl6_is_and_order_after_kl6():
    for c in spec.CELLS:
        assert ("KL6b" in c.variants) == ("KL6" in c.variants)
    assert spec.ORDER.index("KL6b") == spec.ORDER.index("KL6") + 1


def test_hybrid_h22_gets_variants_hybrid_h1_h5_stay_included():
    assert spec.cell("HYB", 1).included and spec.cell("HYB", 5).included
    c = spec.cell("HYB", 22)
    assert not c.included and c.variants == spec.NO5 and "KL5" not in c.variants
    out = calc.calibrate(_frame().assign(rv=lambda x: x["rv"]), "KL3", c)
    assert out.attrs["kal"] == "KL3"
    with pytest.raises(spec.AlreadyCalibrated):
        calc.calibrate(_frame(), "KL3", spec.cell("HYB", 5))


def test_selection_recompute_with_and_without_kl6b_known_case():
    def d(rel, yrs=4, p=0.01, m17=0.3):
        return {"rel_pct": rel, "years_better": yrs, "dm_p1": p, "M17": m17}
    only_old = {"KL3": d(5.0, m17=0.30), "KL6": d(1.0, m17=0.32)}
    assert evalu.choose(only_old) == "KL3"
    with_b = {**only_old, "KL6b": d(9.0, m17=0.28)}  # КЛ6b лучше простейшей более чем на 0,5 % → выбор меняется
    assert evalu.choose(with_b) == "KL6b"
    assert evalu.choose({**only_old, "KL6b": d(5.2, m17=0.2995)}) == "KL3"  # в пределах допуска — простейшая


def test_pairs_v2_registration_sha_binds_core_code():
    assert spec.files_sha(report.CORE) != spec.files_sha(("pit.py",))
    assert len(spec.reg_pairs_v2()) == 29 and all(p[0].endswith("KL6b") or ".HYB." in p[0] for p in spec.reg_pairs_v2())


@pytest.mark.skipif(not OSN.exists(), reason="KAL_OSN.csv не собран")
def test_osn_consistent_with_dev_and_full_tables():
    osn = pd.read_csv(OSN)
    dev = pd.read_csv(spec.KAL_DOC / "KAL_DEV.csv")
    full = pd.read_csv(spec.KAL_DOC / "KAL_FULL.csv")
    sel = pd.read_csv(spec.KAL_DOC / "KAL_SEL.csv")
    assert len(osn) == len(sel) == len(spec.CELLS)
    for _, o in osn.iterrows():
        if o["selected"] == "KL0":
            assert o["M17_dev"] == o["M17_dev_KL0"] and (np.isnan(o["M17_full"]) or o["M17_full"] == o["M17_full_KL0"])
            continue
        k = (dev["model"] == o["model"]) & (dev["h"] == o["h"]) & (dev["variant"] == o["selected"])
        assert np.isclose(dev[k]["M17"].iloc[0], o["M17_dev"], rtol=1e-12)
        if o["model"] not in spec.DEV_ONLY:
            kf = (full["model"] == o["model"]) & (full["h"] == o["h"]) & (full["variant"] == o["selected"])
            assert np.isclose(full[kf]["M17"].iloc[0], o["M17_full"], rtol=1e-12)
        assert o["M17_dev"] < o["M17_dev_KL0"]
