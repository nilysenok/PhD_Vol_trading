"""T4-T: склад M10 цикла 1 — D1 (DRe): E_перест[D], PIT x_d / e_d (бар t⁺ = бары дня d+1), seed, ворота П-1, рабочие субботы.
Бары — синтетика во временном parquet (реальные бары не читаются)."""
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4_helpers import caught, mutant, real

M, RUN = real("c1_m10"), real("c1_run")


# ---------- E_перест[D] (MT4-13) ----------
def _bars(K, seed):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.004, K)
    u, l = np.abs(rng.normal(0.002, 0.001, K)) + 0.0005, -np.abs(rng.normal(0.002, 0.001, K)) - 0.0005
    return r, np.maximum(u, r), np.minimum(l, r)


def _d_of(r, u, l, order):
    """Независимый расчёт D: бар 1 первым, затем бары в порядке order; размах от открытия, 1e4·размах²."""
    seq = [0] + list(order)
    c, hi, lo = 0.0, -np.inf, np.inf
    for k in seq:
        hi, lo = max(hi, c + u[k]), min(lo, c + l[k])
        c += r[k]
    return 1e4 * (hi - lo) ** 2


def _perm_known(M, n_perm=200_000):
    old = M.N_PERM
    M.N_PERM = n_perm
    try:
        r, u, l = _bars(5, 1)
        dobs, dexp = M._perm_range(r, u, l, np.random.default_rng(0))
        assert abs(dobs - _d_of(r, u, l, range(1, 5))) < 1e-9 * max(1.0, dobs), "наблюдаемый D ≠ независимому расчёту"
        brute = np.mean([_d_of(r, u, l, p) for p in permutations(range(1, 5))])
        assert abs(dexp / brute - 1) < 0.02, f"E[D] {dexp} ≠ точному по 24 перестановкам {brute}"
        assert abs(dexp / dobs - 1) > 1e-3, "перестановка не меняет D (мутант «без перестановки»)"
        rc = np.full(8, 0.001)   # константные доходности и одинаковые размахи: E[D] = D точно
        du = np.full(8, 0.002)
        o2, e2 = M._perm_range(rc, du, -du, np.random.default_rng(1))
        assert abs(o2 / e2 - 1) < 1e-12
    finally:
        M.N_PERM = old


def test_perm_range_known_answers():
    _perm_known(M)


@pytest.mark.parametrize("tag,repl", [
    ("no_permutation", ("idx = rng.permuted(np.tile(ident, (N_PERM, 1)), axis=1)", "idx = np.tile(ident, (N_PERM, 1))")),
    ("bar1_in_permutation", ("ident = np.arange(1, K)", "ident = np.arange(0, K)")),
    ("levels_not_permuted", ("(prev + u[idx]).max(-1)", "(prev + u[:, None][:0].sum() + u[ident]).max(-1)")),
])
def test_perm_range_mutants_caught(tag, repl):
    assert caught(_perm_known, mutant("c1_m10", repl, tag="perm_" + tag)), tag


# ---------- синтетический склад ----------
def _write_bars(path, days, seed=0, saturday=None, tail_seed=None, tail_from=None, copy_day=None):
    """days — рабочие даты; 53 бара 10:00…18:40 в день. tail_*: бары дней ≥ tail_from — из другого генератора. copy_day=(i, j): день j = копия цен дня i."""
    def one(day, rng, p0, sig=0.002):
        beg = pd.Timestamp(day) + pd.to_timedelta(600 + 10 * np.arange(53), unit="m")
        rets = rng.normal(0, sig, 53)
        cl = p0 * np.exp(np.cumsum(rets))
        op = np.r_[p0 * 1.003, cl[:-1]]   # ночной гэп 0,3 %: первый бар открывается не с прошлого close
        hi, lo = np.maximum(op, cl) * (1 + np.abs(rng.normal(0, 0.0008, 53))), np.minimum(op, cl) * (1 - np.abs(rng.normal(0, 0.0008, 53)))
        return pd.DataFrame({"begin": beg, "open": op, "high": hi, "low": lo, "close": cl}), cl[-1]
    rng, rng2, p, out, cache = np.random.default_rng(seed), np.random.default_rng(tail_seed or 0), 100.0, [], {}
    allday = sorted(list(days) + ([pd.Timestamp(saturday)] if saturday else []))
    for i, d in enumerate(allday):
        if copy_day and i == copy_day[1]:
            df = cache[copy_day[0]].copy()
            df["begin"] = pd.Timestamp(d) + pd.to_timedelta(600 + 10 * np.arange(53), unit="m")
            p = float(df["close"].iloc[-1])
        else:
            use2 = tail_from is not None and pd.Timestamp(d) >= pd.Timestamp(tail_from)
            df, p = one(d, rng2 if use2 else rng, p, 0.02 if use2 else 0.002)   # будущее втрое-вдесятеро волатильнее
        cache[i] = df
        out.append(df)
    pd.concat(out, ignore_index=True).to_parquet(path, index=False)
    return allday


DAYS = list(pd.bdate_range("2018-03-01", "2018-06-15"))


@pytest.fixture
def bars_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "BARS", tmp_path)
    return tmp_path


def _table(t, k=0):
    return M.day_table(t, k)[0].reset_index(drop=True)


def test_day_table_pit_future_bars_do_not_change_past_days(bars_dir):
    d0 = DAYS[60]
    _write_bars(bars_dir / "AAA.parquet", DAYS, seed=1)
    _write_bars(bars_dir / "BBB.parquet", DAYS, seed=1, tail_seed=99, tail_from=DAYS[61])
    a, b = _table("AAA"), _table("BBB")
    ok = (a["date"] <= d0).to_numpy()
    assert ok.sum() == 61
    pd.testing.assert_frame_equal(a[ok].drop(columns="ticker"), b[ok].drop(columns="ticker"), check_exact=True)
    assert not a[~ok].drop(columns="ticker").equals(b[~ok].drop(columns="ticker"))   # будущие дни действительно изменены


def _pit_ok(M_):
    d0 = DAYS[60]
    a, b = M_.day_table("AAA", 0)[0], M_.day_table("BBB", 0)[0]
    ok = (a["date"] <= d0).to_numpy()
    for c in ("e", "xD", "xDr", "z2", "z3", "rvc"):
        assert np.array_equal(a[c].to_numpy()[ok], b[c].to_numpy()[ok], equal_nan=True), f"{c}: будущие бары меняют день ≤ d0"


@pytest.mark.parametrize("tag,repl", [
    ("e_threshold_all_bars", ("past = ab[:bs[s]]", "past = ab")),
    ("x_with_rv_of_next_day", ("xd[s], xdr[s] = dexp / rvs[s], dobs / rvs[s]", "xd[s], xdr[s] = dexp / rvs[min(s + 1, S - 1)], dobs / rvs[s]")),
])
def test_day_table_pit_mutants_caught(bars_dir, tag, repl):
    _write_bars(bars_dir / "AAA.parquet", DAYS, seed=1)
    _write_bars(bars_dir / "BBB.parquet", DAYS, seed=1, tail_seed=99, tail_from=DAYS[61])
    _pit_ok(M)
    assert caught(_pit_ok, mutant("c1_m10", repl, tag="tab_" + tag, bind={"BARS": bars_dir})), tag


def test_day_table_seed_depends_on_day_and_ticker_number(bars_dir):
    # день 41 — точная копия дня 40: при seed от даты E[D] различается (шум перестановок), при seed без даты — совпадает
    _write_bars(bars_dir / "AAA.parquet", DAYS, seed=2, copy_day=(40, 41))

    def chk(M_):
        t = M_.day_table("AAA", 0)[0]
        a, b = t.iloc[40], t.iloc[41]
        assert a["xD"] != b["xD"], "seed не зависит от даты"
        t1 = M_.day_table("AAA", 1)[0]
        assert t["xD"].iloc[40] != t1["xD"].iloc[40], "seed не зависит от номера бумаги"
        t0 = M_.day_table("AAA", 0)[0]
        assert np.array_equal(t["xD"].to_numpy(), t0["xD"].to_numpy()), "результат не детерминирован"
    chk(M)
    seed = "np.random.default_rng([k, pd.Timestamp(d0).toordinal()])"
    assert caught(chk, mutant("c1_m10", (seed, "np.random.default_rng([k, 0])"), tag="seed_no_date", bind={"BARS": bars_dir}))
    assert caught(chk, mutant("c1_m10", (seed, "np.random.default_rng([0, pd.Timestamp(d0).toordinal()])"), tag="seed_no_ticker", bind={"BARS": bars_dir}))


# ---------- рабочие субботы (VERIFY З3) ----------
SAT = pd.Timestamp("2018-04-28")   # суббота, рабочая в 2018


SUN = pd.Timestamp("2018-04-29")   # воскресенье
WEEKEND_OLD = "(K >= MIN_BARS) & (pd.DatetimeIndex(ud).dayofweek < 5)"


def _weekend_asserts(M_, bars_dir, wk):
    """Шкала С (протокол разд. 2, толкование 17): сессия выходного дня выбрасывается; остальные дни не меняются побитно (таблица равна
    таблице файла без баров этого дня), набор дат — ровно рабочие дни пн–пт."""
    full, clean = bars_dir / "AAA.parquet", bars_dir / "BBB.parquet"
    pd.read_parquet(full).pipe(lambda b: b[b["begin"].dt.normalize() != wk]).to_parquet(clean, index=False)
    a, b = M_.day_table("AAA", 0)[0], M_.day_table("BBB", 0)[0]
    assert wk not in set(a["date"]), f"сессия выходного дня {wk.date()} осталась на шкале С"
    assert set(a["date"]) == set(DAYS), "набор дат шкалы С ≠ рабочие дни пн–пт (потерян или добавлен день)"
    pd.testing.assert_frame_equal(a.drop(columns="ticker"), b.drop(columns="ticker"), check_exact=True)


@pytest.mark.parametrize("wk", [SAT, SUN], ids=["saturday_working", "sunday"])
def test_weekend_session_is_dropped_per_interpretation_17(bars_dir, wk):
    """Толкование (17): шкала С — без сессий выходного дня, в том числе рабочих суббот (28.04.2018, 20.02.2021). Раньше тест закреплял
    обратное (поведение кода до Р2-T4F2); перевёрнут Р2-TST2."""
    assert wk.dayofweek >= 5
    _write_bars(bars_dir / "AAA.parquet", DAYS, seed=3, saturday=wk)
    _weekend_asserts(M, bars_dir, wk)


@pytest.mark.parametrize("tag,new", [
    ("saturday_kept", "(K >= MIN_BARS) & (pd.DatetimeIndex(ud).dayofweek < 6)"),   # суббота остаётся
    ("weekend_kept", "(K >= MIN_BARS)"),                                          # фильтра нет
    ("friday_dropped", "(K >= MIN_BARS) & (pd.DatetimeIndex(ud).dayofweek < 4)"),  # лишний день выброшен
])
def test_weekend_mutants_caught(bars_dir, tag, new):
    _write_bars(bars_dir / "AAA.parquet", DAYS, seed=3, saturday=SAT)
    _weekend_asserts(M, bars_dir, SAT)
    mut = mutant("c1_m10", (WEEKEND_OLD, new), tag="wk_" + tag, bind={"BARS": bars_dir})
    assert caught(_weekend_asserts, mut, bars_dir, SAT), tag


def test_card_no_weekend_sessions(bars_dir):
    """Карточка (разд. 2.1/13): «без сессий выходного дня»; VERIFY_C1 З3 закрыт Р2-T4F2 (код фильтрует dayofweek < 5), метка xfail снята."""
    _write_bars(bars_dir / "AAA.parquet", DAYS, seed=3, saturday=SAT)
    assert SAT not in set(_table("AAA")["date"])


# ---------- ворота П-1 и ветка ----------
def test_gate_rows_tolerance_and_known_share(bars_dir):
    _write_bars(bars_dir / "AAA.parquet", DAYS, seed=4)
    _, allb = M.load_main("AAA")
    rv = M.rv_diss(allb)

    def chk(M_, scale, expect):
        rows = M_.gate_rows("AAA", rv * scale)
        assert [r["share_bad_all"] for r in rows] == [expect], (scale, rows)
    chk(M, 1.0, 0.0)
    chk(M, 1.0 + 0.5e-9, 0.0)        # внутри допуска 1e-9
    chk(M, 1.0 + 3e-9, 1.0)          # вне допуска — все даты
    bind = {"BARS": bars_dir}
    assert caught(chk, mutant("c1_m10", ("tol: float = 1e-9", "tol: float = 1e-6"), tag="tol_1e6", bind=bind), 1.0 + 3e-9, 1.0)
    no_gap = ('r = np.log(allb["close"]).diff()',
              'r = np.log(allb["close"]).diff().where(allb["begin"].dt.normalize().eq(allb["begin"].dt.normalize().shift()), np.log(allb["close"] / allb["open"]))')
    assert caught(chk, mutant("c1_m10", no_gap, tag="rv_diss_no_overnight", bind=bind), 1.0, 0.0)   # ночной разрыв входит в RV диссертации


@pytest.mark.parametrize("shares,expect", [([0.0, 0.01], "pass"), ([0.0, 0.0101], "fail"), ([0.5], "fail")])
def test_branch_threshold_one_percent_all_rows(tmp_path, monkeypatch, shares, expect):
    pd.DataFrame({"share_bad_all": shares}).to_csv(tmp_path / "C1_GATE_P1.csv", index=False)
    monkeypatch.setattr(RUN.O, "DOC", tmp_path)
    assert RUN.branch() == expect


def test_branch_mutants_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(RUN.O, "DOC", tmp_path)
    lt = mutant("c1_run", ("<= 0.01).all()", "< 0.01).all()"), tag="branch_lt")
    anyf = mutant("c1_run", ("<= 0.01).all()", "<= 0.01).any()"), tag="branch_any")
    pd.DataFrame({"share_bad_all": [0.0, 0.01]}).to_csv(tmp_path / "C1_GATE_P1.csv", index=False)
    assert RUN.branch() == "pass" and lt.branch() == "fail"      # граница 1 % включена
    pd.DataFrame({"share_bad_all": [0.0, 0.0101]}).to_csv(tmp_path / "C1_GATE_P1.csv", index=False)
    assert RUN.branch() == "fail" and anyf.branch() == "pass"    # одна плохая бумага-год решает
