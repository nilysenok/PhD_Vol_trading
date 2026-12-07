"""В33-SRAV: DM на синтетике с известным ответом, исключение 2022 года, мутант «несовпадающие строки», числа = воротам, предел дат, подхват ряда h1."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from models_v2.gl3v.common import evalq
from models_v2.gl3v.lgbm_nhsr import calc, render, run, series, spec
from models_v2.gl3v.lgbm_nhsr.spec import SravError

TICKERS = [f"T{i:02d}" for i in range(17)]


def panel(per_year=24, years=spec.YEARS, seed=1, shift_tp=False):
    """17 бумаг × даты (по per_year в году); rv случайный; f = rv·exp(шум); tp = дата + 1 день."""
    rng = np.random.default_rng(seed)
    rows = [(pd.Timestamp(y, 1, 1) + pd.Timedelta(days=15 * k), t, float(np.exp(rng.normal(-8, 0.4))), float(np.exp(rng.normal(0, 0.3))))
            for y in years for k in range(per_year) for t in TICKERS]
    d = pd.DataFrame(rows, columns=["date", "ticker", "rv", "e"])
    d["f"] = d["rv"] * d["e"]
    d["tp"] = d["date"] + pd.Timedelta(days=1)
    return d[["date", "ticker", "rv", "f", "tp"]]


def keys_of(*frames):
    return calc.common_keys([[d] for d in frames])


def pairL(a, b):
    return calc.pair_L([a], [b], keys_of(a, b), a)  # дата цели — из кадра a (в реальном расчёте — ряд HAR-J)


def naive_dm(L, h):
    """Независимый расчёт (циклы): D_t, лаг h−1+⌈4(T/100)^(2/9)⌉, Бартлетт, HLN, t Стьюдента T−1, p двустороннее."""
    n = L.groupby("ticker").size()
    z = (L["b"] - L["a"]) / (17 * L["ticker"].map(n))
    D = z.groupby(L["date"]).sum().sort_index().to_numpy()
    T = len(D)
    lag = h - 1 + math.ceil(4 * (T / 100) ** (2 / 9))
    xc = D - D.mean()
    v = sum(x * x for x in xc) / T
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * sum(xc[i] * xc[i - k] for i in range(k, T)) / T
    dm = D.mean() / math.sqrt(v / T) * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return dm, float(2 * sps.t.sf(abs(dm), T - 1))


def test_equal_series_statistic_zero_and_no_difference():
    a = panel()
    r = calc.rows(pairL(a, a.copy()), 5, {"full": spec.YEARS}, ("A",))[0]
    assert r["diff_pct"] == 0.0 and r["m17_a"] == r["m17_b"]
    assert r["dm"] == 0.0 or np.isnan(r["dm"])  # D_t ≡ 0: дисперсия нулевая, статистика не определена (не > 0)
    assert r["p2"] == 1.0


def test_known_shift_alternating_ratio_gives_exact_mean_and_sign():
    """a точен (f = rv, потеря 0); у b отношение rv/f чередуется 2 и 0,5 по датам: потери 0,5·ln... = 0,306853 и 0,193147, среднее 0,25 точно."""
    a = panel()
    b = a.copy()
    ratio = np.where((b["date"].dt.dayofyear // 15) % 2 == 0, 2.0, 0.5)
    b["f"] = b["rv"] / ratio
    a["f"] = a["rv"] * 1.01  # почти точный: потеря постоянна и ≈ 4,9e-5 (нулевой знаменатель Δ% — отказ stat.core, не наш случай)
    r = calc.rows(pairL(a, b), 1, {"full": spec.YEARS}, ("A",))[0]
    exp_b = float(np.mean([evalq.qlike(1.0, 1 / 2.0), evalq.qlike(1.0, 1 / 0.5)]))
    assert r["m17_a"] == pytest.approx(evalq.qlike(1.0, 1.01), rel=1e-9) and r["m17_b"] == pytest.approx(exp_b, rel=2e-2)
    assert r["diff_pct"] == pytest.approx(100.0, abs=0.1) and r["dm"] > 0 and r["p2"] < 1e-6 and r["tickers_better"] == 17
    sw = calc.rows(pairL(b, a), 1, {"full": spec.YEARS}, ("A",))[0]  # перепутанный знак: роли обменяны
    assert sw["diff_pct"] < 0 and sw["dm"] < 0


@pytest.mark.parametrize("h", [1, 5, 22])
def test_dm_matches_independent_calc(h):
    a, b = panel(seed=1), panel(seed=1)
    b["f"] = b["rv"] * np.exp(np.random.default_rng(3).normal(0.05, 0.3, len(b)))
    L = pairL(a, b)
    r = calc.rows(L, h, {"full": spec.YEARS}, ("A",))[0]
    dm, p2 = naive_dm(L.drop(columns="tp"), h)
    assert r["dm"] == pytest.approx(dm, rel=1e-9) and r["p2"] == pytest.approx(p2, rel=1e-9)


def test_exclusion_of_2022_removes_only_forecast_date_2022_rows():
    a, b = panel(seed=1), panel(seed=2)
    b["rv"] = a["rv"]
    a.loc[a["date"] == pd.Timestamp(2021, 1, 1) + pd.Timedelta(days=15 * 23), "tp"] = pd.Timestamp(2022, 1, 10)  # дата 2021, цель в 2022 — остаётся
    L = pairL(a, b)
    full = calc.rows(L, 5, spec.WINDOWS, ("A",))
    n22 = int((L["year"] == 2022).sum())
    assert n22 > 0 and full[0]["n_rows"] == len(L) and full[1]["n_rows"] == len(L) - n22
    kept = L[(L["year"] == 2021) & (L["tp"].dt.year == 2022)]
    assert len(kept) == 17 and set(L[L["year"] != 2022]["year"]) == set(spec.WINDOWS["без 2022"])
    L2 = L.copy()
    L2.loc[L2["year"] == 2022, "a"] += 5.0  # порча только 2022 года: «без 2022» не меняется, full меняется
    r2 = calc.rows(L2, 5, spec.WINDOWS, ("A",))
    assert r2[1]["m17_a"] == full[1]["m17_a"] and r2[0]["m17_a"] != full[0]["m17_a"]
    assert calc.rows(L, 5, {"без 2022": spec.WINDOWS["без 2022"]}, ("A",))[0]["T"] == full[1]["T"]


def test_reading_b_drops_only_targets_after_2025():
    a, b = panel(seed=1), panel(seed=2)
    b["rv"] = a["rv"]
    L = pairL(a, b)
    L.loc[(L["date"] == L["date"].max()), "tp"] = pd.Timestamp(2026, 1, 12)
    A, B = calc.rows(L, 1, {"full": spec.YEARS})
    assert B["n_rows"] == A["n_rows"] - 17 and A["reading"] == "A" and B["reading"] == "B"


def test_intersection_and_mutant_unequal_rows_caught():
    a, b = panel(seed=1), panel(seed=2)
    b["rv"] = a["rv"]
    b = b.drop(b.index[:40])  # у b нет первых 40 строк: общие ключи — меньше
    keys = keys_of(a, b)
    assert len(keys) == len(a) - 40
    L = calc.pair_L([a], [b], keys, a)
    assert len(L) == len(keys)
    union = pd.MultiIndex.from_frame(a[["date", "ticker"]])
    with pytest.raises(evalq.KeyMismatch):  # мутант: сравнение на несовпадающих строках (ключи a вместо пересечения)
        calc.pair_L([a], [b], union, a)
    own_a = calc.own_m17([a])
    assert abs(own_a - float(L["a"].groupby(L["ticker"]).mean().mean())) > 0  # на своих строках числа другие, чем на общих


def test_fact_mismatch_between_series_is_refused():
    a, b = panel(seed=1), panel(seed=2)  # у b свой факт rv: не те же строки по смыслу
    with pytest.raises(evalq.KeyMismatch):
        calc.pair_L([a], [b], keys_of(a, b), a)


def test_date_limit_predicate_and_guard(tmp_path, monkeypatch):
    d = pd.DataFrame({"date": pd.to_datetime(["2026-02-03", "2026-02-04", "2026-03-02", "2025-12-30"]), "ticker": "A", "rv": 1.0, "f": 1.0})
    p = tmp_path / "x.parquet"
    d.to_parquet(p)
    got, _ = series.read(p, ["date", "ticker", "rv", "f"])
    assert got["date"].max() == pd.Timestamp("2026-02-03") and len(got) == 2  # 04.02 и 02.03 при чтении отброшены предикатом
    monkeypatch.setattr(series, "BOUND", pd.Timestamp("2026-03-03"))  # предикат расширен: вторая страховка обязана отказать
    with pytest.raises(SravError):
        series.read(p, ["date", "ticker", "rv", "f"])
    with pytest.raises(SravError):
        series.read(p, ["date", "ticker", "rv", "f"], sha="0" * 64)  # sha — до чтения


def test_h1_t19_pickup(tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "RYADY", tmp_path / "net")
    assert series.h1_t19() == {}  # каталога нет → «нет ряда»
    monkeypatch.setattr(spec, "RYADY", tmp_path)
    assert series.h1_t19() == {}
    rows = [(pd.Timestamp(y, 3, 1), "A", 1.0, 1.1, v) for y in (2018, 2019) for v in ("PO", "P")]
    pd.DataFrame(rows, columns=["date", "ticker", "rv", "f", "versiya"]).to_parquet(tmp_path / "LGBM_T2019_h1.parquet")
    pd.DataFrame(rows, columns=["date", "ticker", "rv", "f", "versiya"]).to_parquet(tmp_path / "LGBM_POTERI_T2019_h1.parquet")  # файл потерь не ряд
    got = series.h1_t19()
    assert set(got) == {"h1PO", "h1P"} and all(set(x["frames"][0]["date"].dt.year) == {2019} for x in got.values())


def test_h1_t19_pickup_real_versiya_names(tmp_path, monkeypatch):
    """Причина «нет ряда»: в реальных файлах versiya = `H1-N.OBA.PO.T19` / `H1-N.OBA.P.T19` (не `PO`/`P`), есть столбцы tp, step, rol."""
    monkeypatch.setattr(spec, "RYADY", tmp_path)
    for name, v in (("LGBM_NH_T2019_h1", "H1-N.OBA.PO.T19"), ("LGBM_NH_T2019_h1P", "H1-N.OBA.P.T19")):
        rows = [(pd.Timestamp(y, 3, 1), pd.Timestamp(y, 3, 2), "A", 1.0, 1.1, y, v, r) for y, r in ((2018, "val2018"), (2019, "test2019"))]
        pd.DataFrame(rows, columns=["date", "tp", "ticker", "rv", "f", "step", "versiya", "rol"]).to_parquet(tmp_path / f"{name}.parquet")
    got = series.h1_t19()
    assert set(got) == {"h1PO", "h1P"}
    assert all(set(x["frames"][0]["date"].dt.year) == {2019} for x in got.values())
    with pytest.raises(SravError):  # неизвестная метка — не молчаливый пропуск
        pd.DataFrame([(pd.Timestamp(2019, 3, 1), "A", 1.0, 1.1, "XYZ")], columns=["date", "ticker", "rv", "f", "versiya"]).to_parquet(tmp_path / "LGBM_NH_T2019_h1Q.parquet")
        series.h1_t19()


@pytest.fixture(scope="module")
def res():
    if not (spec.NH / "sloj/H5-NHS.DS.full.series.parquet").exists():
        pytest.skip("нет рядов ворот")
    return run.build()


def test_gates_m17_of_every_series_equals_recorded_six_digits(res):
    assert len(res["sverka"]) >= 16 and all(abs(s["m17_own"] - s["m17_known"]) <= spec.TOL_KNOWN for s in res["sverka"])
    assert all(s["outside"] == 0 and s["max_rel_drv"] <= 1e-9 for s in res["sverka"])
    run.refuse_if_bad(res)


def test_gates_table_numbers_equal_recorded(res):
    def row(pair, v, win="full"):
        return next(r for r in res["rows"] if r["pair"] == pair and r["variant"] == v and r["window"] == win and r["reading"] == "A")
    for v in ("h1", "h5", "h22", "h22k"):
        assert row("NH", v)["m17_a"] == pytest.approx(spec.KNOWN_NEW[v], abs=spec.TOL_KNOWN)
        assert row("OH", v)["m17_a"] == pytest.approx(spec.KNOWN_OLD[v], abs=spec.TOL_KNOWN)
        assert row("NO", v)["m17_b"] == pytest.approx(spec.KNOWN_OLD[v], abs=spec.TOL_KNOWN)
    for v, h in (("h1", 1), ("h5", 5), ("h22", 22)):
        assert row("NH", v)["m17_b"] == pytest.approx(spec.KNOWN_HARJ[h], abs=spec.TOL_KNOWN)
    for v in ("h5", "h22", "h22k"):
        assert row("T19", v, "2019")["m17_a"] == pytest.approx(spec.KNOWN_T19[v], abs=spec.TOL_KNOWN)


def test_t2019_rows_and_render_width(res):
    assert {r["variant"] for r in res["rows"] if r["pair"] == "T19"} >= {"h5", "h22", "h22k"} and all(r["n_rows"] == 4284 for r in res["rows"] if r["pair"] == "T19")
    text = render.md(res)
    assert render.width_ok(text) <= render.WIDTH
    miss = dict(res) | {"t19_missing": ["h1PO", "h1P"]}
    assert "нет ряда" in render.md(miss)
    assert text.count("## По годам") == 3


def test_t2019_h1_present_is_compared_when_file_exists(res):
    """Если ряд h1 теста 2019 уже лежит в `nh/ryady/`, в таблице он есть и равен записанному (0,267570 / 0,266391); иначе — «нет ряда»."""
    have = {r["variant"] for r in res["rows"] if r["pair"] == "T19"} & {"h1PO", "h1P"}
    assert have | set(res["t19_missing"]) == {"h1PO", "h1P"}
    for r in res["rows"]:
        if r["pair"] == "T19" and r["variant"] in have:
            assert r["m17_a"] == pytest.approx(spec.KNOWN_T19[r["variant"]], abs=spec.TOL_KNOWN)
