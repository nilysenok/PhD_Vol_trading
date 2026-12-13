"""Р4-H1: аудит и склад M10 full — путь чтения отказывает на барах 2026, PIT-проверка аудита ловит утечку, склад full не содержит дат > 2025-12-31.

Бары — синтетика во временном parquet; реальные бары читаются только проверкой склада (готовый parquet склада, не бары). Мутанты — копии `c1_m10` в scratchpad.
"""
import numpy as np
import pandas as pd
import pytest

from gl3v_t4c2_helpers import real
from tests.gl3v_t4_helpers import caught, mutant, real as real4

M, B, FULL = real4("c1_m10"), real("m10aud_b"), real("m10full")
DAYS = list(pd.bdate_range("2025-12-26", "2026-01-13"))


def _bars(days, seed=0):
    rng, p, out = np.random.default_rng(seed), 100.0, []
    for d in days:
        beg = pd.Timestamp(d) + pd.to_timedelta(600 + 10 * np.arange(53), unit="m")
        cl = p * np.exp(np.cumsum(rng.normal(0, 0.002, 53)))
        op = np.r_[p * 1.001, cl[:-1]]
        out.append(pd.DataFrame({"begin": beg, "open": op, "high": np.maximum(op, cl) * 1.0005, "low": np.minimum(op, cl) * 0.9995, "close": cl}))
        p = float(cl[-1])
    return pd.concat(out, ignore_index=True)


@pytest.fixture
def bars_dir(tmp_path, monkeypatch):
    _bars(DAYS).to_parquet(tmp_path / "AAA.parquet", index=False)
    monkeypatch.setattr(M, "BARS", tmp_path)
    return tmp_path


def _refuses_2026(M_):
    _, a = M_.load_main("AAA")
    assert a["begin"].max() < pd.Timestamp("2026-01-01"), "бар 2026 прошёл"


def test_load_main_never_returns_2026_bar(bars_dir):
    _refuses_2026(M)
    assert (M.pd.read_parquet(bars_dir / "AAA.parquet")["begin"] >= "2026-01-01").any()   # в файле 2026 есть


@pytest.mark.parametrize("tag,repl", [
    ("no_filter_and_no_guard", [("filters=[(\"begin\", \"<\", CUT)], ", ""), ("if b[\"begin\"].max() >= CUT:", "if False:")]),
    ("filter_by_2027", [("CUT = END + pd.Timedelta(days=1)", "CUT = pd.Timestamp('2027-01-01')")]),
])
def test_2026_mutants_caught(bars_dir, tag, repl):
    assert caught(_refuses_2026, mutant("c1_m10", *repl, tag="m10_" + tag, bind={"BARS": bars_dir})), tag


def test_no_filter_but_guard_raises_scope_error(bars_dir):
    m = mutant("c1_m10", ("filters=[(\"begin\", \"<\", CUT)], ", ""), tag="m10_no_filter", bind={"BARS": bars_dir})
    with pytest.raises(m.data.ScopeError):
        m.load_main("AAA")


def test_audit_selftest_2026():
    r = B.selftest_2026()
    assert r["bars_2026_in_file"] > 0 and r["bars_2026_returned"] == 0 and r["scope_error_without_filter"] is True


# ---------- PIT-проверка аудита на синтетике ----------
def _pit(M_):
    allb = _bars(list(pd.bdate_range("2023-03-01", "2023-10-31")), seed=3)
    old = B.M
    B.M = M_
    try:
        r = B.pit_real({"SBER": (None, allb)})
    finally:
        B.M = old
    assert all(r["same_past"].values()) and r["future_changed"], r


def test_pit_check_honest_passes():
    _pit(M)


def test_pit_check_catches_threshold_with_future_bars():
    m = mutant("c1_m10", ("past = ab[:bs[s]]", "past = ab"), tag="pit_thr_all")
    assert caught(_pit, m)


def test_pit_check_catches_x_with_next_day_rv():
    m = mutant("c1_m10", ("xd[s], xdr[s] = dexp / rvs[s], dobs / rvs[s]", "xd[s], xdr[s] = dexp / rvs[min(s + 1, S - 1)], dobs / rvs[s]"), tag="pit_x_next")
    assert caught(_pit, m)


# ---------- склад full ----------
def test_store_full_has_no_date_after_2025_and_equals_r2_on_overlap():
    assert FULL.check() == []
    df = FULL.load()
    assert df["date"].max() <= pd.Timestamp("2025-12-31") and df["date"].min() < pd.Timestamp("2018-01-01")
    assert ((df["date"] >= "2022-01-01") & (df["date"] <= "2025-12-31")).sum() > 17 * 900   # ≈ 988 сессий 2022–2025 у каждой бумаги


def test_store_full_refuses_2026_date(tmp_path, monkeypatch):
    df = FULL.load().copy()
    df.loc[df.index[0], "date"] = pd.Timestamp("2026-01-12")
    p = tmp_path / "t.parquet"
    df.to_parquet(p, index=False)
    monkeypatch.setattr(FULL, "OUT", p)
    with pytest.raises(FULL.data.ScopeError):
        FULL.load()
