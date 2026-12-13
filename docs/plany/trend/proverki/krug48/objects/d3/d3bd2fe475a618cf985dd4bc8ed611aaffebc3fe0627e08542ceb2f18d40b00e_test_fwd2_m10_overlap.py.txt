"""E1T, G5–G6: сверка перекрытия 03…10.11 с data/fwd/* (синтетика и реальный replay data/fwd как «ответ сети»). Сеть подменена, запись — в tmp, data/fwd только читается."""
import datetime as dt

import pandas as pd
import pytest

import fwd2_helpers as H
from fwd2_helpers import C, HM, L, X, net_guard  # noqa: F401

DAYS = [dt.date(2026, 11, d) for d in (3, 5, 6, 9, 10)]
NOW = HM(dt.date(2026, 11, 11), "00:30")


def served(ref, **kw):
    return {s: df.copy() for s, df in ref.items()}


def run(tmp, ref, srv, **kw):
    return H.go(tmp, srv, DAYS[0], DAYS[-1], NOW, fwd=H.fwd_files(tmp, ref), **kw)


def ts(day, hm):
    return pd.Timestamp("%s %s" % (day, hm))


def m_shift(w):
    w["AFLT"].loc[w["AFLT"]["begin"] == ts(DAYS[1], "12:00"), "begin"] = ts(DAYS[1], "12:01")


def m_close(w):
    w["SBER"].loc[w["SBER"]["begin"] == ts(DAYS[2], "11:00"), "close"] += 0.01


def m_volume(w):
    w["IMOEX"].loc[w["IMOEX"]["begin"] == ts(DAYS[3], "15:00"), "volume"] += 1


def m_value(w):
    w["AFLT"].loc[w["AFLT"]["begin"] == ts(DAYS[0], "10:00"), "value"] *= 1.0000001


def m_last_main(w):                                              # бар 18:50 — граница main
    w["SBER"].loc[w["SBER"]["begin"] == ts(DAYS[4], "18:50"), "high"] += 0.5


def m_extra(w):
    e = w["SBER"].iloc[[0]].copy()
    e["begin"] = ts(DAYS[4], "23:55")
    w["SBER"] = pd.concat([w["SBER"], e], ignore_index=True).astype({"begin": "datetime64[ms]"})


def m_missing_bar(w):
    w["IMOEX"] = w["IMOEX"][w["IMOEX"]["begin"] != ts(DAYS[1], "12:00")].reset_index(drop=True)


def m_missing_day(w):
    w["AFLT"] = w["AFLT"][w["AFLT"]["begin"].dt.date != DAYS[2]].reset_index(drop=True)


def m_last_day_close(w):                                         # граница периода: 10.11 ещё сверяется
    w["AFLT"].loc[w["AFLT"]["begin"] == ts(DAYS[4], "10:10"), "close"] -= 0.02


MUTANTS = [m_shift, m_close, m_volume, m_value, m_last_main, m_extra, m_missing_bar, m_missing_day, m_last_day_close]


@pytest.fixture
def ref():
    return H.world(DAYS)


def test_honest_overlap_writes_all_and_check_ok(tmp_path, ref):
    r = run(tmp_path, ref, served(ref))
    assert len(r["written"]) == 3 * len(DAYS) * 2 and not r["skipped"] and not r["failed"]
    assert H.fails(tmp_path / "fwd2", H.fwd_files(tmp_path, ref)) == []


@pytest.mark.parametrize("mut", MUTANTS, ids=lambda f: f.__name__)
def test_overlap_mismatch_refused_before_any_write(tmp_path, ref, mut):
    srv = served(ref)
    mut(srv)
    with pytest.raises(X.Refusal, match="перекрытие"):
        run(tmp_path, ref, srv)
    assert H.parquets(tmp_path / "fwd2") == [] and not (tmp_path / "fwd2" / "manifest.jsonl").exists()


@pytest.mark.parametrize("mut", [m_shift, m_close, m_volume, m_missing_bar], ids=lambda f: f.__name__)
def test_check_catches_overlap_mismatch_in_written_data(tmp_path, ref, mut):
    run(tmp_path, ref, served(ref))
    bad = served(ref)
    mut(bad)
    (tmp_path / "x").mkdir()
    f = H.fails(tmp_path / "fwd2", H.fwd_files(tmp_path / "x", bad))      # «data/fwd» после записи стал иным — check обязан увидеть
    assert any("перекрытие" in x[1] for x in f)


def test_days_after_overlap_are_not_compared_with_fwd(tmp_path, ref):
    d = dt.date(2026, 11, 11)
    ref2 = dict(ref)
    srv = {s: pd.concat([df, H.day_bars(d, s)], ignore_index=True) for s, df in ref.items()}
    ref2 = {s: pd.concat([df, H.day_bars(d, s).assign(close=1.0)], ignore_index=True) for s, df in ref.items()}   # в data/fwd для 11.11 иное — не сверяется
    r = H.go(tmp_path, srv, DAYS[0], d, HM(dt.date(2026, 11, 12), "00:30"), fwd=H.fwd_files(tmp_path, ref2))
    assert len(r["written"]) == 3 * (len(DAYS) + 1) * 2


def test_real_fwd_replay_all_18_instruments_overlap_ok_and_data_fwd_untouched(tmp_path):
    before = H.snap(H.ROOT / "data/fwd")
    secids = X.INSTRUMENTS
    assert len(secids) == 18
    srv = {}
    for s in secids:
        df = pd.read_parquet(X.fwd_path(s))
        srv[s] = df[df["begin"] >= pd.Timestamp("2026-11-03")].reset_index(drop=True)
    days = sorted({t.date() for t in srv["SBER"]["begin"]})
    assert days[0] == dt.date(2026, 11, 3) and days[-1] == dt.date(2026, 11, 10)
    r = L.run(dt.date(2026, 11, 3), dt.date(2026, 11, 10), now=NOW, get=H.fake_get(srv), out=tmp_path / "fwd2")
    assert not r["failed"] and not r["skipped"], (r["failed"], r["skipped"][:3])
    assert len(r["written"]) == len(secids) * len(days) * 2
    fl = H.fails(tmp_path / "fwd2", X.fwd_path)
    assert fl == []
    assert H.snap(H.ROOT / "data/fwd") == before


def test_real_fwd_replay_mutated_close_refused(tmp_path):
    srv = {}
    for s in ("SBER", "MOEX"):
        df = pd.read_parquet(X.fwd_path(s))
        srv[s] = df[df["begin"] >= pd.Timestamp("2026-11-03")].reset_index(drop=True)
    i = len(srv["MOEX"]) // 2
    srv["MOEX"].loc[i, "close"] += 0.01
    with pytest.raises(X.Refusal, match="перекрытие"):
        L.run(dt.date(2026, 11, 3), dt.date(2026, 11, 10), now=NOW, get=H.fake_get(srv), out=tmp_path / "fwd2", secids=("SBER", "MOEX"))
    assert H.parquets(tmp_path / "fwd2") == []
