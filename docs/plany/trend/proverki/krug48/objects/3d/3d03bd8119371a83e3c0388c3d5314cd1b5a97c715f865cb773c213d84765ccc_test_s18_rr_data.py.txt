"""RR-DATA-T, тестировщик: склад цели `models_v2/s18/rr_data.py` (S_RR_SPEC разд. 2, 8, 9; GATES_RR DT.G1).
Известный ответ — на синтетических барах; ожидания выписаны здесь независимо от кода автора (циклы по дням, формулы разд. 2).
Модуль под тестом — боевой, а при заданной `RR_MUT_DIR` — файл `rr_data.py` из этого каталога (так мутанты роняют тесты, `test_s18_rr_data_mut.py`).
Ничего не пишет вне tmp_path; реальные данные не читаются (класс № 145)."""
import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2 import daily as D

ROOT = Path(__file__).resolve().parents[1]
W = 250


def _module():
    d = os.environ.get("RR_MUT_DIR")
    if not d:
        from models_v2.s18 import rr_data
        return rr_data
    spec = importlib.util.spec_from_file_location("rr_data_under_test", Path(d) / "rr_data.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RD = _module()


def synth_bars(n_days: int, seed: int = 7, start: str = "2016-01-04") -> pd.DataFrame:
    """30 баров 10:00…14:50 в день; open ≠ прошлый close (межбарные приращения ненулевые), разные масштабы дней (ĉ ≠ 1)."""
    rng = np.random.default_rng(seed)
    rows, c_prev = [], 100.0
    for day in pd.bdate_range(start, periods=n_days):
        sc = 0.001 * (1.0 + 2.0 * rng.random())
        for k in range(30):
            o = c_prev * math.exp(rng.normal(0, 0.7 * sc)) if k else c_prev * math.exp(rng.normal(0, 3 * sc))
            c = o * math.exp(rng.normal(0, sc))
            h = max(o, c) * math.exp(abs(rng.normal(0, 0.8 * sc)))
            l = min(o, c) * math.exp(-abs(rng.normal(0, 0.8 * sc)))
            rows.append((day + pd.Timedelta(hours=10, minutes=10 * k), o, h, l, c))
            c_prev = c
    return pd.DataFrame(rows, columns=["begin", "open", "high", "low", "close"])


def oracle_pg(bars: pd.DataFrame):
    """RR по формуле разд. 2 — циклами: P = Σ (ln H/L)²/(4 ln 2), G = Σ_{k≥2} (ln O_k/C_{k−1})² (внутри дня), ×1e4."""
    out = {}
    for day, g in bars.groupby(bars["begin"].dt.normalize()):
        g = g.sort_values("begin")
        o, h, l, c = (g[k].tolist() for k in ("open", "high", "low", "close"))
        p = sum(math.log(h[i] / l[i]) ** 2 / (4 * math.log(2)) for i in range(len(o)))
        gg = sum(math.log(o[i] / c[i - 1]) ** 2 for i in range(1, len(o)))
        out[day] = (1e4 * p, 1e4 * gg)
    return out


@pytest.fixture(scope="module")
def bars():
    return synth_bars(700)


@pytest.fixture(scope="module")
def days(bars):
    return RD.from_bars(bars, None)


def test_known_answer_three_bars():
    o, h, l, c = [100.0, 100.8, 100.5], [101.5, 102.0, 101.0], [99.5, 100.2, 99.8], [101.0, 100.6, 100.9]
    dd = pd.DataFrame(index=pd.DatetimeIndex(["2016-01-04"]))
    day = np.full(3, np.datetime64("2016-01-04"))
    P, G, zs = RD._day_sums(day, *(np.array(a) for a in (o, h, l, c)), dd)
    p = sum(math.log(h[i] / l[i]) ** 2 for i in range(3)) / (4 * math.log(2))
    g = math.log(100.8 / 101.0) ** 2 + math.log(100.5 / 100.6) ** 2
    assert g > 0
    assert abs((P[0] + G[0]) - 1e4 * (p + g)) <= 4e-15 * 1e4 * (p + g)
    assert abs(P[0] - 1e4 * p) <= 4e-15 * 1e4 * p and abs(G[0] - 1e4 * g) <= 4e-15 * 1e4 * g
    assert zs[0] == 0.0


def test_known_answer_overnight_gap_not_in_g():
    """Ночной гэп (open первого бара дня к close прошлого дня) в G не входит (разд. 2: k ≥ 2 внутри сессии)."""
    o, h, l, c = [100.0, 100.0, 150.0, 150.0], [101.0] * 2 + [151.0] * 2, [99.0] * 2 + [149.0] * 2, [100.0, 100.0, 150.0, 150.0]
    dd = pd.DataFrame(index=pd.DatetimeIndex(["2016-01-04", "2016-01-05"]))
    day = np.array(["2016-01-04"] * 2 + ["2016-01-05"] * 2, dtype="datetime64[ns]")
    _, G, _ = RD._day_sums(day, *(np.array(a) for a in (o, h, l, c)), dd)
    assert G[0] == 0.0 and G[1] == 0.0


def test_from_bars_equals_independent_oracle(bars, days):
    ref = oracle_pg(bars)
    assert len(days) == len(ref) == 700
    for dt, P, G, rr in zip(days["date"], days["P"], days["G"], days["rr"]):
        p, g = ref[dt]
        assert g > 0
        assert abs(P - p) <= 1e-12 * p and abs(G - g) <= 1e-12 * g and abs(rr - (p + g)) <= 1e-12 * (p + g)


def test_rv_equals_build_daily_bitwise(bars, days):
    dd, _ = D.build_daily(bars, None)
    assert np.array_equal(days["rv"].to_numpy(), dd["rv"].to_numpy())
    assert np.array_equal(days["n_bars"].to_numpy(), dd["n_bars"].to_numpy())
    assert list(days.columns) == RD.COLS and (days["rr"] > 0).all() and (days["zero_share"] == 0).all()


def test_chat_definition_window_strictly_before():
    rng = np.random.default_rng(3)
    rv, rr = rng.random(400) + 0.5, rng.random(400) + 0.5
    ch = RD.chat_of(rv, rr)
    assert np.isnan(ch[:W]).all() and np.isfinite(ch[W:]).all()
    for i in (W, W + 1, 321, 399):
        assert abs(ch[i] - sum(rv[i - W:i]) / sum(rr[i - W:i])) <= 1e-13


def test_slow_mean_window_strictly_before():
    lr = np.random.default_rng(4).normal(size=400)
    sm = RD.slow_mean(lr)
    assert np.isnan(sm[:W]).all()
    for i in (W, 300, 399):
        assert abs(sm[i] - lr[i - W:i].mean()) <= 1e-14


def test_chat_ignores_current_day_in_frame(days):
    """Одно возмущение rr дня i не меняет ĉ_i и s_i (окно строго раньше)."""
    rv, rr = days["rv"].to_numpy(), days["rr"].to_numpy().copy()
    rr2 = rr.copy()
    rr2[400] *= 5.0
    assert RD.chat_of(rv, rr)[400] == RD.chat_of(rv, rr2)[400]
    lr = np.log(rr / rv)
    lr2 = np.log(rr2 / rv)
    assert RD.slow_mean(lr)[400] == RD.slow_mean(lr2)[400] and RD.slow_mean(lr)[401] != RD.slow_mean(lr2)[401]


def test_frame_chat_and_s_slow_follow_definition(days):
    rv, rr = days["rv"].to_numpy(), days["rr"].to_numpy()
    assert np.isnan(days["c_hat"].to_numpy()[:W]).all() and np.isnan(days["s_slow"].to_numpy()[:W]).all()
    for i in (W, 333, 699):
        ch = sum(rv[i - W:i]) / sum(rr[i - W:i])
        sm = np.mean(np.log(rr[i - W:i] / rv[i - W:i]))
        assert abs(days["c_hat"][i] - ch) <= 1e-13 * ch
        assert abs(days["s_slow"][i] - (math.log(ch) + sm)) <= 1e-13
        assert abs(days["e_daily"][i] - (math.log(rr[i] / rv[i]) - sm)) <= 1e-13
    assert abs(days["c_hat"].dropna() - 1).max() > 0.05, "синтетика должна отличать ĉ от 1 (сила теста)"


def test_rv_star_is_chat_times_rr_bitwise(days):
    ok = np.isfinite(days["c_hat"].to_numpy())
    assert ok.sum() == 700 - W
    assert np.array_equal(days["rv_star"][ok].to_numpy(), (days["c_hat"] * days["rr"])[ok].to_numpy())
    assert np.abs(days["rv_star"][ok] / days["rr"][ok] - 1).max() > 0.05, "ĉ не применён (М4) не отличим от применённого"


@pytest.mark.parametrize("s_idx", [260, 480])
def test_pit_corruption_from_session_s(bars, days, s_idx):
    """Порча баров сессий ≥ s (каждый второй бар ×7) не меняет ĉ, s сессий ≤ s и rv_star сессий < s (разд. 8 М1/М11)."""
    s = days["date"][s_idx]
    b = bars.copy()
    idx = np.flatnonzero((b["begin"].dt.normalize() >= s).to_numpy())[::2]
    cols = ["open", "high", "low", "close"]
    v = b[cols].to_numpy(float)
    v[idx] *= 7.0
    b[cols] = v
    cor = RD.from_bars(b, None)
    assert cor["rr"][s_idx] != days["rr"][s_idx], "порча не подействовала"
    up = slice(0, s_idx + 1)
    for k in ("c_hat", "s_slow"):
        assert np.array_equal(days[k][up].to_numpy(), cor[k][up].to_numpy(), equal_nan=True), k
    assert np.array_equal(days["rv_star"][:s_idx].to_numpy(), cor["rv_star"][:s_idx].to_numpy(), equal_nan=True)


def test_non_main_session_bars_do_not_enter(bars, days):
    extra = bars[bars["begin"].dt.hour == 10].head(5).copy()
    extra["begin"] = extra["begin"].dt.normalize() + pd.Timedelta(hours=19, minutes=5)
    extra[["open", "high", "low", "close"]] *= 3.0
    pd.testing.assert_frame_equal(RD.from_bars(pd.concat([bars, extra]), None), days, check_exact=True)


def test_ohlc_violation_refuses_with_date():
    b = synth_bars(40, seed=2)
    b.loc[35, "high"] = b.loc[35, ["open", "close"]].max() * 0.99
    with pytest.raises(SystemExit, match=str(b.loc[35, "begin"])[:10]):
        RD.from_bars(b, None)
    b = synth_bars(40, seed=2)
    b.loc[36, "low"] = b.loc[36, ["open", "close"]].max() * 1.01
    with pytest.raises(SystemExit, match="OHLC"):
        RD.from_bars(b, None)


def test_targets_known_answer_and_refusals(days):
    t = days.iloc[300:310]
    x = pd.DataFrame({"t_plus": t["date"].to_numpy(), "rv": t["rv"].to_numpy()})
    y = RD.targets(x, days)
    assert np.array_equal(y["rv"], t["rv"].to_numpy())
    assert np.array_equal(y["rv_star"], t["rv_star"].to_numpy())
    assert np.array_equal(y["rv_star"], (t["c_hat"] * t["rr"]).to_numpy())   # ĉ применён (М4)
    assert np.array_equal(y["rv_l"], t["rv"].to_numpy() * np.exp(t["s_slow"].to_numpy()))
    assert np.allclose(y["delta"], np.log(t["rv_star"].to_numpy() / t["rv"].to_numpy()), rtol=0, atol=1e-15)
    with pytest.raises(SystemExit, match="rv"):
        RD.targets(x.assign(rv=x["rv"] * (1 + 1e-12)), days)
    e = days.iloc[10:12]
    with pytest.raises(SystemExit, match="ĉ"):
        RD.targets(pd.DataFrame({"t_plus": e["date"].to_numpy(), "rv": e["rv"].to_numpy()}), days)


def test_store_roundtrip_version_and_overwrite_refusal(days, tmp_path, monkeypatch):
    p = tmp_path / "RR" / "rr_days.parquet"
    assert RD.write(p, built=(days, "sha-a")) is True
    assert RD.write(p, built=(days, "sha-a")) is False
    pd.testing.assert_frame_equal(RD.load(p), days, check_exact=True)
    m = RD.read_meta(p)
    assert m["v"] == "rr-1" and m["rule_sha256"] == RD.RULE_SHA and m["bars_sha256"] == "sha-a" and len(m["code_sha256"]) == 64
    other = days.copy()
    other.loc[500, "rr"] *= 1.0000001
    with pytest.raises(SystemExit, match="перезапись"):
        RD.write(p, built=(other, "sha-a"))
    with pytest.raises(SystemExit, match="перезапись"):
        RD.write(p, built=(days, "sha-b"))
    pd.testing.assert_frame_equal(RD.load(p), days, check_exact=True)
    monkeypatch.setattr(RD, "VERSION", "rr-0")
    q = tmp_path / "old.parquet"
    RD.write(q, built=(days, "sha-a"))
    monkeypatch.setattr(RD, "VERSION", "rr-1")
    with pytest.raises(SystemExit, match="версия"):
        RD.load(q)


# ---- perm_target (S-RRKp): контракт функции на рукотворном складе -------------------------------------------------

def _hand_days():
    dates = pd.bdate_range("2017-01-02", periods=500)
    rng = np.random.default_rng(11)
    rv = np.exp(rng.normal(0, 0.3, 500))
    return pd.DataFrame({"date": dates, "rv": rv, "rv_star": rv * np.exp(rng.normal(0, 0.3, 500))})


def _pairs(days):
    t = days.iloc[0:480]   # пары покрывают все сессии 2017 и 2018 до индекса 480
    return pd.DataFrame({"t_plus": t["date"].to_numpy(), "rv": t["rv"].to_numpy()})


def _oracle_perm(x, days, Dd):
    d = days.set_index("date")
    delta = np.log(d["rv_star"] / d["rv"])
    tp = pd.DatetimeIndex(x["t_plus"])
    want = x["rv"].to_numpy(float).copy()
    for y in sorted(set(tp.year)):
        k = [i for i in d.index if i.year == y and i <= Dd]
        if not k:
            continue
        perm = np.random.default_rng([y, int(Dd.strftime("%Y%m%d"))]).permutation(len(k))
        for j in np.flatnonzero((tp.year == y) & (tp <= Dd)):
            want[j] *= math.exp(delta[k[perm[k.index(tp[j])]]])
    return want


DD = pd.Timestamp("2018-06-15")


def test_perm_matches_independent_oracle():
    days = _hand_days()
    x = _pairs(days)
    assert np.allclose(RD.perm_target(x, days, DD), _oracle_perm(x, days, DD), rtol=1e-14, atol=0)


def test_perm_closed_pairs_get_only_closed_deltas_of_own_year():
    days = _hand_days()
    x = _pairs(days)
    out, tp = RD.perm_target(x, days, DD), pd.DatetimeIndex(x["t_plus"])
    d = days.set_index("date")
    delta = np.log(d["rv_star"] / d["rv"])
    for y in (2017, 2018):
        cl = (tp.year == y) & (tp <= DD)
        used = np.sort(np.log(out[cl] / x["rv"].to_numpy()[cl]))
        have = np.sort(delta[(d.index.year == y) & (d.index <= DD)].to_numpy())
        assert cl.sum() > 100 and np.allclose(used, have, rtol=0, atol=1e-12), y


def test_perm_unclosed_pairs_keep_real_rv_contract():
    """Отступление автора: пары с t⁺ > D возвращают реальную RV (не NaN); цель обучения на D их не использует — здесь только контракт функции."""
    days = _hand_days()
    x = _pairs(days)
    out, tp = RD.perm_target(x, days, DD), pd.DatetimeIndex(x["t_plus"])
    assert (tp > DD).sum() > 50 and not np.isnan(out).any()
    assert np.array_equal(out[tp > DD], x["rv"].to_numpy()[tp > DD])
    far = RD.perm_target(x, days, pd.Timestamp("2016-12-30"))
    assert np.array_equal(far, x["rv"].to_numpy())


def test_perm_not_influenced_by_future_or_other_year():
    days = _hand_days()
    x = _pairs(days)
    out, tp = RD.perm_target(x, days, DD), pd.DatetimeIndex(x["t_plus"])
    fut = days.copy()
    fut.loc[fut["date"] > DD, "rv_star"] *= 3.0
    oth = days.copy()
    oth.loc[oth["date"].dt.year == 2017, "rv_star"] *= 3.0
    c18 = (tp <= DD) & (tp.year == 2018)
    assert np.array_equal(RD.perm_target(x, fut, DD)[tp <= DD], out[tp <= DD])
    assert np.array_equal(RD.perm_target(x, oth, DD)[c18], out[c18])
    assert not np.array_equal(RD.perm_target(x, oth, DD)[(tp.year == 2017)], out[tp.year == 2017])


def test_perm_is_random_permutation_not_cyclic_shift_and_depends_on_seed():
    days = _hand_days()
    x = _pairs(days)
    out, tp = RD.perm_target(x, days, DD), pd.DatetimeIndex(x["t_plus"])
    d = days.set_index("date")
    delta = np.log(d["rv_star"] / d["rv"])
    cl = (tp.year == 2017)
    k = d.index[d.index.year == 2017]
    got = np.log(out[cl] / x["rv"].to_numpy()[cl])
    own = delta.reindex(tp[cl]).to_numpy()
    assert not np.allclose(got, own), "перестановка не сдвинула δ"
    assert not np.allclose(got, delta.reindex(k).to_numpy()[np.roll(np.arange(len(k)), 1)][k.get_indexer(tp[cl])])
    assert np.array_equal(out, RD.perm_target(x, days, DD))
    assert not np.array_equal(out, RD.perm_target(x, days, DD + pd.Timedelta(days=1)))
