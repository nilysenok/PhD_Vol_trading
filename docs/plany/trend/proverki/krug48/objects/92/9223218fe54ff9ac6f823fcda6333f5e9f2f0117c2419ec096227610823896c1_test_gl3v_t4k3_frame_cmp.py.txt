"""K3-0, мутанты M4 (контроль уровня), M5 (HS22′), M6 (окна), M7 (Холм N), известные ответы таблицы. Синтетика, сеть и боевые ряды не читаются."""
from __future__ import annotations

import ast
import inspect
import numpy as np
import pandas as pd

from models_v2.gl3v.common import stats
from models_v2.gl3v.t4k3 import cmp as C, frame as F, reg as R
from tests.gl3v_t4k3_helpers import make_key, make_mon


def _build(**k):
    key = make_key(**k)
    return key, F.build(key, make_mon(key))


# ---- M4: контроль уровня m̄ — только прошлые строки бумаги, без np.roll

def _ref_mbar(v: np.ndarray) -> np.ndarray:
    out = np.zeros(len(v))
    for i in range(1, len(v)):
        out[i] = v[max(0, i - 252):i].mean()
    return out


def test_mbar_known_answer_past_rows_only_first_row_zero():
    rng = np.random.default_rng(1)
    n = 300
    d = pd.DataFrame({"date": np.tile(pd.bdate_range("2019-01-01", periods=n), 2), "ticker": np.repeat(["A", "B"], n), "dmon": rng.normal(size=2 * n)})
    got = F.mbar(d)
    for t in ("A", "B"):
        m = (d["ticker"] == t).to_numpy()
        assert np.allclose(got[m], _ref_mbar(d.loc[m, "dmon"].to_numpy()), atol=1e-12)
        assert got[m][0] == 0.0, "первая строка бумаги — 0 (без переноса np.roll с конца ряда)"


def test_mbar_ignores_row_d_and_future_rows_mutation_caught():
    rng = np.random.default_rng(2)
    n = 400
    d = pd.DataFrame({"date": pd.bdate_range("2019-01-01", periods=n), "ticker": "A", "dmon": rng.normal(size=n)})
    base = F.mbar(d)
    for cut in (1, 50, 300):
        d2 = d.copy()
        d2.loc[cut:, "dmon"] += 100.0                 # порча строк ≥ d не меняет m̄ в строках ≤ d (строки d включительно)
        assert np.array_equal(F.mbar(d2)[:cut + 1], base[:cut + 1])
    # мутант: окно с текущей строкой (rolling без shift) — порча строки d меняет m̄_d
    mut = d["dmon"].rolling(252, min_periods=1).mean().to_numpy()
    d3 = d.copy()
    d3.loc[50, "dmon"] += 100.0
    assert not np.array_equal(d3["dmon"].rolling(252, min_periods=1).mean().to_numpy()[:51], mut[:51])
    assert np.array_equal(F.mbar(d3)[:51], base[:51])
    # мутант np.roll: первая строка получила бы хвост ряда
    assert np.roll(d["dmon"].to_numpy(), 1)[0] == d["dmon"].to_numpy()[-1] != 0.0


def test_controls_only_dev_and_use_mbar_formulas():
    key, h = _build()
    assert h.loc[~h["dev"], ["F3L", "HS22L", "mbar"]].isna().all().all() and h.loc[h["dev"], ["F3L", "HS22L"]].notna().all().all()
    d = h[h["dev"]]
    assert np.allclose(d["F3L"], d["F3"] + d["mbar"]) and np.allclose(d["HS22L"], d["HS22"] + d["mbar"] / 3)


# ---- M5: HS22′ — канал MON вместо L, веса ⅔(½,½)+⅓

def test_hs22p_known_answer_weights_and_channel():
    lx, mon, p5 = np.array([-8.0]), np.array([-7.0]), np.array([-6.0])
    assert np.isclose(F.hs22p(lx, mon, p5)[0], 2 / 3 * (0.5 * -8.0 + 0.5 * -7.0) + 1 / 3 * -6.0)
    assert not np.isclose(F.hs22p(lx, mon, p5)[0], 0.5 * -7.0 + 0.5 * -6.0), "мутант: веса ½/½"
    assert not np.isclose(F.hs22p(lx, np.array([-5.0]), p5)[0], F.hs22p(lx, mon, p5)[0]), "канал MON действует"


def test_hs22p_equals_hs22_when_mon_is_f3_bitwise_to_1e12():
    key, _ = _build()
    assert np.max(np.abs(F.hs22p(key["lx"], key["F3"], key["P5"]) - key["HS22"])) < 1e-12
    _, h = _build()
    assert np.max(np.abs(h["HS22p"] - h["HS22"])) > 1e-3, "мутант: канал L вместо MON дал бы ноль разницы"


def test_weights_are_card_literals():
    assert (F.W_OUTER, F.W_P5, F.W_X, F.W_L, F.WIN) == (2 / 3, 1 / 3, 0.5, 0.5, 252)
    consts = {n.value for n in ast.walk(ast.parse(inspect.getsource(F.hs22p))) if isinstance(n, ast.Constant)}
    assert all(not isinstance(c, float) for c in consts), "веса — именованные константы модуля, в теле hs22p нет числовых литералов"


# ---- M6: окна — dev и 2022–2025 по t⁺, не по d

def test_windows_by_tp_not_d_row_counts_known_answer():
    key, h = _build()
    w = C.windows(h)
    tp = h["tp"]
    assert int(w["dev (t⁺ ≤ 2021)"].sum()) == int((tp <= "2021-12-31").sum()) and int(w[C.W2022].sum()) == int((tp >= "2022-01-01").sum())
    assert int(w["dev (t⁺ ≤ 2021)"].sum()) + int(w[C.W2022].sum()) == len(h)
    by_d = int((h["date"] <= "2021-12-31").sum())
    assert by_d != int(w["dev (t⁺ ≤ 2021)"].sum()), "мутант: dev по d дал бы другое число строк"
    assert not (w["dev (t⁺ ≤ 2021)"] & w[C.W2022]).any()


def test_real_key_row_counts_if_present():
    import pytest
    if not (R.T4 / "T4C9H22.F.full_h22.parquet").exists():
        pytest.skip("нет ключа C9")
    key = F.load_key()
    h = key.assign(MON=0.0)
    w = C.windows(h)
    assert (len(key), int(w["dev (t⁺ ≤ 2021)"].sum()), int(w[C.W2022].sum())) == (R.N_ROWS["full"], R.N_ROWS["dev"], R.N_ROWS["w2022"]) == (39488, 21097, 18391)


# ---- таблица: известный ответ, знак, Холм N (M7)

def test_pair_sign_and_known_answer_alt_better():
    key, h = _build()
    r = C.pair(h, "F3", "MON")
    assert r["adv_pct"] > 0 and r["m17_alt"] < r["m17_base"] and r["tickers"] == 17
    r2 = C.pair(h, "MON", "F3")
    assert r2["adv_pct"] < 0 and abs(r["m17_alt"] - r2["m17_base"]) < 1e-15


def test_pair_none_when_series_missing_in_window():
    _, h = _build()
    assert C.pair(h[~h["dev"]].reset_index(drop=True), "F3", "F3L") is None


def test_table_hypothesis_rows_holm_uses_n_from_argument_not_row_count():
    _, h = _build()
    t = C.build_table(h, 1234)
    hy = t[t["hyp"] != ""].sort_values("hyp")
    assert list(hy["hyp"]) == ["H-K3.1", "H-K3.2"] and (hy["window"] == C.W2022).all() and (hy["status"] == "ok").all()
    p = hy["p_dm"].to_numpy(float)
    rel = dict(atol=0.0, rtol=1e-9)
    assert np.allclose(hy["p_holm_m2"].to_numpy(float), stats.holm(p, 2), **rel) and np.allclose(hy["p_holm_N"].to_numpy(float), stats.holm(p, 1234), **rel)
    assert not np.allclose(hy["p_holm_N"].to_numpy(float), stats.holm(p, len(t)), **rel)   # мутант: N = число строк таблицы
    assert hy["years_tp"].str.contains("2022").all() and hy["boot_lo90"].notna().all()


def test_table_dm_not_defined_for_few_dates_and_verdict_rule():
    _, h = _build()
    t = C.build_table(h, 100)
    ep = t[t["window"].str.startswith("эпизод 2018-04")]
    assert (ep["status"] == "нет ряда в окне").all() and len(ep) == len(C.PAIRS)   # в синтетике нет дат 2018-04
    few = h[h["date"].isin(sorted(h["date"].unique())[:10])].reset_index(drop=True)
    r = C.pair(few, "F3", "MON")
    assert r["T"] == 10 and np.isnan(r["p_dm"]) and np.isnan(r["mde_pct"]), "DM при T < 2h не печатается"
    assert C.verdict(5.0, 0.04) == "подтверждена" and C.verdict(-5.0, 0.04) == "не подтверждена" and C.verdict(5.0, 0.12) == "не подтверждена"


def test_stress_windows_labelled_as_studied_period():
    _, h = _build(start="2019-06-03", n=800)
    names = list(C.windows(h))
    assert all("изученный период" in n for n in names if n.startswith("стресс"))
    assert not any(w in n.lower() for n in names for w in ("отложен", "независим"))
