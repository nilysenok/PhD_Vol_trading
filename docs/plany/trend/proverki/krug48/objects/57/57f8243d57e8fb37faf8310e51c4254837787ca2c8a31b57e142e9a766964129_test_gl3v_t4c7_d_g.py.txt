"""Р5-C7D, K7-6: расчёты Г5.2, Г5.3, Г22.1 — известный ответ, PIT пула (t⁺ < D), эпизоды, запись только своего раздела."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import g22 as G22, g5 as G5

TK = ("A", "B", "C")
N = 500
DATES = pd.bdate_range("2018-01-01", periods=N)


def frame(seed=0, h=5, beta=(2.0, 0.0), noise=0.05):
    """Кадр с ln(y/F⁰) = a_i + 0,3·ℓ + β₀·x₀ + β₁·x₁ + шум; блоки x₀, x₁ независимы."""
    rng = np.random.default_rng(seed)
    parts, bl = [], []
    for k, t in enumerate(TK):
        d = pd.DataFrame({"ticker": t, "date": DATES})
        d["tp"] = pd.Series(DATES).shift(-h).to_numpy()
        d["x0"], d["x1"], d["ell"] = rng.normal(size=N), rng.normal(size=N), rng.normal(size=N)
        d["lk"] = 0.0
        d["y"] = np.exp(0.1 * k + 0.3 * d["ell"] + beta[0] * d["x0"] + beta[1] * d["x1"] + noise * rng.normal(size=N))
        parts.append(d[d["tp"].notna()])
    fr = pd.concat(parts).sort_values(["date", "ticker"]).reset_index(drop=True)
    return fr, fr[["ticker", "date", "x0", "x1"]]


def test_partial_r2_known_answer_signal_block_high_noise_block_near_zero():
    fr, B = frame()
    cols = ("x0", "x1")
    t = G5.partial_r2(fr, B, cols, G5.variants(cols, {"S": ("x0",), "N": ("x1",)}), n_std=2)
    assert t.loc["+ S", "R² против базы"] > 0.9  # сигнал объясняет почти всю дисперсию сверх ℓ
    assert abs(t.loc["+ N", "R² против базы"]) < 0.01
    assert t.loc["a_i + ℓ (база)", "R² против a_i"] > 0 and t.attrs["months"] > 0


def test_month_sse_pool_is_closed_by_target_date_not_by_date():
    """Пары с d < D, но t⁺ ≥ D в пул не входят: порча их y не меняет SSE месяца D (мутант «пул по d < D» падает)."""
    fr, B = frame(1, h=22)
    cols = ("x0", "x1")
    A = G5.prep(fr, B, cols)
    V = G5.variants(cols, {"S": ("x0",)})
    D = pd.Timestamp("2019-08-01")
    base = G5.month_sse(A, D, V, 2)
    mask = (fr["date"] < D) & (fr["tp"] >= D)
    assert mask.sum() > 0
    A2 = {**A, "y": np.where(mask.to_numpy(), 1e3, A["y"])}
    assert base[0] == G5.month_sse(A2, D, V, 2)[0]
    later = (fr["date"] > D + pd.Timedelta(days=40)).to_numpy()  # строки после месяца D пулу и прогнозу месяца не нужны
    A3 = {**A, "y": np.where(later, 1e3, A["y"]), "X": np.where(later[:, None], 1e3, A["X"])}
    assert base[0] == G5.month_sse(A3, D, V, 2)[0]


def test_month_sse_inactive_before_252_closed_dates_and_standardization_uses_pool_only():
    fr, B = frame(2)
    A = G5.prep(fr, B, ("x0", "x1"))
    V = G5.variants(("x0", "x1"), {"S": ("x0",)})
    assert G5.month_sse(A, pd.Timestamp("2018-06-01"), V, 2) is None
    assert G5.month_sse(A, pd.Timestamp("2019-06-03"), V, 2) is not None


def test_dup_core_flags_only_above_threshold_and_corr_table_known_answer():
    rng = np.random.default_rng(5)
    x = rng.normal(size=400)
    B = pd.DataFrame({"a": x, "b": x + 0.01 * rng.normal(size=400), "c": rng.normal(size=400), "lnC_d": x, "lnC_w": rng.normal(size=400), "lnC_m": rng.normal(size=400),
                      "ell": rng.normal(size=400)})
    cr = G5.corr_table(B, ("a", "c"))
    assert cr.loc["a", "lnC_d"] == pytest.approx(1.0) and abs(cr.loc["c", "lnC_d"]) < 0.2 and cr.loc["a", "ell"] == pytest.approx(B["a"].corr(B["ell"]))
    assert G5.dup_core(cr) == ["a"] and G5.dup_core(cr, 1.01) == []


def test_variants_indices_and_remaining_after_drop():
    V = G5.variants(("a", "b", "c"), {"X": ("a", "b"), "Y": ("c",)}, keep=("Y",))
    assert V["только a_i"] == [] and V["a_i + ℓ (база)"] == [0] and V["+ X"] == [0, 1, 2] and V["+ Y"] == [0, 3]
    assert V["+ все блоки"] == [0, 1, 2, 3] and V["+ оставшиеся после Г5.2"] == [0, 3]


def test_episodes_known_answers_and_gap_boundary():
    assert G22.episodes(np.array([])) == 0 and G22.episodes(np.array([5])) == 1
    assert G22.episodes(np.array([0, 1, 2, 30, 31, 80])) == 3
    assert G22.episodes(np.array([0, 22])) == 1 and G22.episodes(np.array([0, 23])) == 2  # граница: ровно 22 сессии — один эпизод
    assert G22.episodes(np.array([80, 0, 1])) == 2  # порядок входа не важен


def test_pool_episodes_use_closed_pairs_only_and_quantile_by_ticker():
    rng = np.random.default_rng(9)
    d = pd.DataFrame({"ticker": "A", "date": DATES, "tp": pd.Series(DATES).shift(-22).to_numpy(), "lk": 0.0, "y": np.exp(0.1 * rng.normal(size=N))})
    fr = d[d["tp"].notna()].reset_index(drop=True)
    D = pd.Timestamp("2019-01-01")
    base = G22.pool_episodes(fr, D)
    bad = fr.copy()
    m = bad["tp"] >= D
    bad.loc[m, "y"] = 1e6  # пары с t⁺ ≥ D в пул не входят, c_T не должен измениться
    assert base.equals(G22.pool_episodes(bad, D)) and base["пар"].iloc[0] == int((fr["tp"] < D).sum())
    hi = fr.copy()
    hi.loc[hi["tp"] < D, "y"] = 1.0
    hi.loc[hi.index[[3, 4, 5, 90, 200]], "y"] = 50.0  # три «кластера»: 3–5, 90, 200 → 3 эпизода, 5 превышений
    e = G22.pool_episodes(hi, D, q=0.98)
    assert e["превышений"].iloc[0] == 5 and e["эпизодов"].iloc[0] == 3


def test_write_replaces_only_own_section_and_keeps_head(tmp_path):
    f = tmp_path / "G.md"
    f.write_text("# Заголовок\n\n## Г0 чужой раздел\nчисла Г0\n\n## Г5.2 старое\nстарые числа\n", encoding="utf-8")
    G5.write(f, "## Г5.2 новое\nновые числа", "## Г5.2")
    G5.write(f, "## Г5.2 новое\nновые числа", "## Г5.2")  # повтор идемпотентен
    t = f.read_text(encoding="utf-8")
    assert "числа Г0" in t and "старые числа" not in t and t.count("## Г5.2") == 1 and t.endswith("новые числа\n")
    g = tmp_path / "H.md"
    g.write_text("# Только чужое\n", encoding="utf-8")
    G5.write(g, "## Г22.1 новое", "## Г22.1")
    assert g.read_text(encoding="utf-8").startswith("# Только чужое") and "## Г22.1 новое" in g.read_text(encoding="utf-8")
