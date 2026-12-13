"""П3-K1U: тесты счёта устойчивости K1s на синтетике (известные ответы) и мутанты карточки `K1S_UST_CARD.md`, разд. 4:
«плацебо со сдвигом 0 равно факту», «перестановка выходит за пределы бумага × год», «топ-5 пересчитан после счёта». Реестр и данные проекта не читаются и не пишутся."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import m17 as M17
from models_v2.gl3v.t4k1u import calc as C, reg, spec as S

TICK = [f"T{i:02d}" for i in range(17)]


def _key(n_days=60, start="2019-01-01"):
    """Синтетический ключ: 17 бумаг × n_days сессий, tp = следующая сессия; год меняется в середине ряда."""
    days = pd.bdate_range(start, periods=n_days + 1)
    rows = [(days[i], t, days[i + 1]) for t in TICK for i in range(n_days)]
    return pd.DataFrame(rows, columns=["date", "ticker", "tp"])


def _cal(key):
    return {t: np.sort(np.unique(np.concatenate([g["date"].to_numpy("datetime64[ns]"), g["tp"].to_numpy("datetime64[ns]")]))) for t, g in key.groupby("ticker")}


def _L(seed=0, n_days=120, start="2019-01-01"):
    rng = np.random.default_rng(seed)
    key = _key(n_days, start)
    b = rng.uniform(0.2, 0.4, len(key))
    a = b - rng.normal(0.02, 0.03, len(key))
    return C.table(key, a, b), key


# ---------- известные ответы ----------

def test_fast_delta_equals_m17_delta():
    L, key = _L()
    code = pd.factorize(L["ticker"])[0]
    got = C.fast_delta(L["a"].to_numpy(), L["b"].to_numpy(), code, L["year"].to_numpy(), C.years_of(L), 17)
    assert got == pytest.approx(C.stats(L, 1)["delta"], rel=1e-12)


def test_v3_known_answer_and_loto():
    L, _ = _L()
    L.loc[L["ticker"] == "T00", "a"] = L.loc[L["ticker"] == "T00", "b"] * 1.5            # у T00 слой вредит: Δ < 0
    r = C.v3(L)
    assert r["per"]["T00"] < 0 and r["n"] == 17
    assert r["n_ge0"] == sum(v >= 0 for v in r["per"].values()) <= 16
    ys = C.years_of(L)
    T = M17.per_ticker(L, ["a", "b"], ys)
    want = 100.0 * (1 - T["a"].drop("T00").mean() / T["b"].drop("T00").mean())
    assert r["loto"]["T00"] == pytest.approx(want, rel=1e-12)
    assert r["loto_max"] >= max(r["loto"].values()) - 1e-15


def test_v4_known_answer_by_year_and_loyo():
    L, _ = _L(n_days=300, start="2018-06-01")
    r = C.v4(L)
    ys = C.years_of(L)
    assert set(r["per"]) == set(ys) and r["n"] == len(ys)
    by = M17.m17_by_year(L, ["a", "b"], ys)[0]
    y0 = ys[0]
    assert r["per"][y0] == pytest.approx(100 * (1 - by.loc[y0, "a"] / by.loc[y0, "b"]), rel=1e-12)
    rest = M17.m17(M17.per_ticker(L, ["a", "b"], ys[1:]))
    assert r["loyo"][y0] == pytest.approx(100 * (1 - rest["a"] / rest["b"]), rel=1e-12)


def test_p_perm_known():
    assert C.p_perm([1.0, 2.0, 3.0, 5.0], 3.0) == pytest.approx((1 + 2) / 5)
    assert C.p_perm([0.0] * 199, 1.0) == pytest.approx(1 / 200)


def test_decide_truth_table():
    assert C.decide(True, True, True, True) == "устойчив"
    for off in range(4):
        f = [True] * 4
        f[off] = False
        assert C.decide(*f) == "частично"
    assert C.decide(True, True, False, False) == "не устойчив"
    assert C.decide(False, False, False, False) == "не устойчив"


def test_rule_a_needs_delta_and_p():
    assert C.rule_a([dict(delta=1.0, p=0.05), dict(delta=2.0, p=0.01)])
    assert not C.rule_a([dict(delta=1.0, p=0.05), dict(delta=2.0, p=0.10)])        # p < 0,10 строго
    assert not C.rule_a([dict(delta=-0.1, p=0.01)])
    assert not C.rule_a([])


# ---------- сдвиг: известный ответ ----------

def _layer(key, ticker, tp, v=0.04):
    g2 = np.zeros(len(key))
    i = key.index[(key["ticker"] == ticker) & (key["tp"] == pd.Timestamp(tp))][0]
    g2[i] = v
    return g2, i


def test_place_shift_known_answer_two_sides_own_ticker():
    key = _key(60)
    ix, cal = C.Index(key), _cal(key)
    tp = key["tp"].iloc[30]
    g2, i = _layer(key, "T03", tp)
    for k in S.SHIFTS:
        out, lost = C.place_shift(g2, ix, cal, k)
        j = int(np.flatnonzero(out))
        assert out[j] == 0.04 and key["ticker"].iloc[j] == "T03" and lost == 0
        c = cal["T03"]
        assert c[np.searchsorted(c, np.datetime64(tp)) + k] == np.datetime64(key["tp"].iloc[j])


def test_place_shift_edge_is_dropped_not_wrapped():
    key = _key(60)
    ix, cal = C.Index(key), _cal(key)
    g2, _ = _layer(key, "T03", key["tp"].iloc[3])
    out, lost = C.place_shift(g2, ix, cal, -20)                 # за левым краем календаря: событие потеряно, а не перенесено на хвост
    assert lost == 1 and out.sum() == 0


@pytest.mark.parametrize("k", [0, 1, -1, 4, -4, 21])
def test_place_shift_refuses_forbidden_k(k):
    key = _key(40)
    g2, _ = _layer(key, "T03", key["tp"].iloc[20])
    with pytest.raises(ValueError):
        C.place_shift(g2, C.Index(key), _cal(key), k)


# ---------- мутант 1: плацебо со сдвигом 0 равно факту ----------

def test_spec_shifts_exclude_zero_and_near_shifts():
    assert 0 not in S.SHIFTS and all(abs(k) >= 5 for k in S.SHIFTS) and len(S.SHIFTS) == 6


def test_mutant_shift_zero_equals_fact_is_caught():
    key = _key(60)
    ix, cal = C.Index(key), _cal(key)
    g2, _ = _layer(key, "T03", key["tp"].iloc[30])
    mut, _ = C.place_shift(g2, ix, cal, 0, allowed=(0,))        # мутант: k = 0 разрешён
    assert np.array_equal(mut, g2)                                # он действительно равен факту
    honest, _ = C.place_shift(g2, ix, cal, 5)
    assert not np.array_equal(honest, g2)                         # честное плацебо — не факт
    d_fact = 1.0
    ok = C.placebo_summary({0: d_fact, 5: 0.1}, [0.0] * 199, d_fact)
    assert not ok["shift_ok"] and not ok["ok"]                    # правило (д) мутанта с k = 0 краснеет: Δ плацебо = факт > половины
    assert C.placebo_summary({5: 0.1, -5: 0.4}, [0.0] * 199, d_fact)["shift_ok"]


def test_placebo_summary_half_boundary_and_p():
    d = C.placebo_summary({5: 0.5, 10: -1.0}, [2.0] + [0.0] * 199, 1.0)
    assert d["shift_ok"] and d["perm_ok"] and d["p_perm"] == pytest.approx(2 / 201)
    assert not C.placebo_summary({5: 0.5}, [2.0] * 10 + [0.0] * 190, 1.0)["perm_ok"]
    assert C.placebo_summary({5: 0.5000001}, [0.0] * 199, 1.0)["shift_ok"] is False
    assert C.placebo_summary({5: 0.1}, [0.0] * 199, 1.0)["ok"]


# ---------- мутант 2: перестановка выходит за пределы бумага × год ----------

def _within(out, g2, ix):
    """Свойство: на каждое событие — ровно одна строка той же бумаги и того же года t⁺."""
    src = np.flatnonzero(g2 > 0)
    dst = np.flatnonzero(out > 0)
    if len(dst) > len(src):
        return False
    return all((ix.tick[j], int(ix.year[j])) in {(ix.tick[i], int(ix.year[i])) for i in src} for j in dst)


def test_perm_stays_within_ticker_year():
    key = _key(300, "2018-10-01")                                 # ряд пересекает границу года
    ix = C.Index(key)
    g2 = np.zeros(len(key))
    rows = [int(np.flatnonzero((key["ticker"] == t).to_numpy())[k]) for t, k in (("T01", 20), ("T01", 200), ("T05", 40), ("T09", 250))]
    g2[rows] = [0.01, 0.02, 0.03, 0.04]
    for s in range(60):
        out = C.place_perm(g2, ix, np.random.default_rng(s))
        assert _within(out, g2, ix) and (out > 0).sum() >= 1
        assert set(out[out > 0]) <= set(g2[g2 > 0])                # g исходных событий не пересчитывается


def test_mutant_perm_outside_ticker_year_is_caught():
    key = _key(300, "2018-10-01")
    ix = C.Index(key)
    g2 = np.zeros(len(key))
    g2[int(np.flatnonzero((key["ticker"] == "T01").to_numpy())[20])] = 0.02

    def mutant(g, ix, rng):                                       # кандидаты — вся таблица ключа
        out = np.zeros(len(g))
        for i in np.flatnonzero(g > 0):
            out[int(rng.integers(len(g)))] = g[i]
        return out
    bad = sum(not _within(mutant(g2, ix, np.random.default_rng(s)), g2, ix) for s in range(60))
    assert bad > 50                                               # мутант нарушает свойство почти всегда
    assert all(_within(C.place_perm(g2, ix, np.random.default_rng(s)), g2, ix) for s in range(60))


def test_perm_same_seed_same_draw():
    key = _key(100)
    ix = C.Index(key)
    g2, _ = _layer(key, "T03", key["tp"].iloc[30])
    a = C.place_perm(g2, ix, np.random.default_rng(S.SEED))
    b = C.place_perm(g2, ix, np.random.default_rng(S.SEED))
    assert np.array_equal(a, b)


# ---------- мутант 3: топ-5 пересчитан после счёта ----------

def test_top5_constant_equals_verify_record():
    assert reg.top5_recorded() == S.TOP5 and len(set(S.TOP5)) == 5
    assert all(d.year in (2020, 2022) for d in S.TOP5)


def _top5_by_contribution(L):
    D = (L["b"] - L["a"]).groupby(L["date"]).sum().sort_values(ascending=False)
    return tuple(pd.Timestamp(x) for x in D.index[:5])


def test_v1_drops_recorded_dates_not_recomputed():
    L, _ = _L(n_days=120)
    rec = _top5_by_contribution(L)
    fixed = tuple(pd.Timestamp(x) for x in sorted(set(L["date"]) - set(rec))[:5])      # записанный до счёта список, не совпадающий с пересчётом
    assert set(rec) != set(fixed)
    r = C.v1(L, 1, top5=fixed)
    assert r["n_dropped"] == 17 * 5
    kept = C.drop_dates(L, fixed)
    assert not set(fixed) & set(kept["date"]) and set(rec) <= set(kept["date"])        # честный вариант оставляет «пересчитанные» даты

    def mutant(L, h):                                                                  # мутант: список пересчитывается по текущим вкладам
        return C.stats(C.drop_dates(L, _top5_by_contribution(L)), h)
    assert mutant(L, 1)["delta"] != pytest.approx(r["delta"], rel=1e-9)               # результат различим: мутант пойман


def test_v1_default_uses_spec_constant(monkeypatch):
    L, _ = _L(n_days=120)
    fixed = tuple(pd.Timestamp(x) for x in sorted(set(L["date"]))[:5])
    monkeypatch.setattr(S, "TOP5", fixed)
    assert C.v1(L, 1)["n_dropped"] == 17 * 5
    assert C.v1(L, 1)["delta"] == pytest.approx(C.v1(L, 1, top5=fixed)["delta"], rel=1e-15)


def test_v2_absent_date_equals_base_on_dev_window():
    L, _ = _L(n_days=120, start="2019-01-01")
    r = C.v2(L, 1)
    assert not r["in_window"] and r["delta"] == pytest.approx(C.stats(L, 1)["delta"], rel=1e-15)
    L2, _ = _L(n_days=40, start="2022-01-10")
    assert C.v2(L2, 1)["in_window"] and C.v2(L2, 1)["n_rows"] == len(L2) - 17


# ---------- регистрация: счёт пар ----------

def test_pairs_count_is_36_and_prefixed():
    pr = S.all_registered()
    assert len(pr) == len(set(pr)) == 36 == S.n_pairs()
    assert {h for _, h in pr} == {1, 5} and all(i.startswith("T4K1U") for i, _ in pr)
    assert sum(1 for i, h in pr if h == 1 and ".A." in i) == 6 and sum(1 for i, h in pr if h == 1 and ".B." in i) == 12
