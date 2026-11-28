"""Р5-C7A, K7-1: кадры C7 — известный ответ, PIT (закрытые пары t⁺ < D), границы окна, sha, блок скачков ядра. Тесты автора; мутанты карточек пишет тестировщик."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import inputs as I


def write_kal(root, rel, rows, seeds=("f_s0",), c=1.0):
    p = root / I.R / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows, columns=["date", "ticker", "rv", "tp", *seeds]).assign(c_s0=c)
    d.to_parquet(p, index=False)
    return d


def ser_kal(rel="KAL/x.parquet", **kw):
    return I.Ser("sx", "kal", "HAR-J", "KL1", {"dev": [[rel]], "full": [[rel]]}, **kw)


def test_kal_channel_is_geometric_mean_of_seeds_and_core_level(monkeypatch, tmp_path):
    monkeypatch.setattr(I, "ROOT", tmp_path)
    rows = [(pd.Timestamp("2018-01-03"), "A", 1.0, pd.Timestamp("2018-01-04"), 1.0, 4.0, 16.0)]
    write_kal(tmp_path, "KAL/x.parquet", rows, ("f_s0", "f_s1", "f_s2"), c=np.e)
    d = I.read_series(ser_kal(), 1, "dev", None)
    assert d["lf"].iloc[0] == pytest.approx(np.log(4.0))  # среднее ln, не первое зерно (0) и не среднее f (7)
    assert d["lc"].iloc[0] == pytest.approx(1.0) and d.attrs["n_seeds"] == 3


def test_dev_window_drops_rows_after_dev_end(monkeypatch, tmp_path):
    monkeypatch.setattr(I, "ROOT", tmp_path)
    ts = pd.Timestamp
    rows = [(ts("2021-12-29"), "A", 1.0, ts("2021-12-30"), 1.0), (ts("2021-12-30"), "A", 1.0, ts("2022-01-04"), 1.0), (ts("2022-01-04"), "A", 1.0, ts("2022-01-05"), 1.0)]
    write_kal(tmp_path, "KAL/x.parquet", rows)
    d = I.read_series(ser_kal(), 1, "dev", None)
    assert list(d["date"]) == [ts("2021-12-29")] and d["tp"].max() <= I.DEV_END


def test_raw_seeds_get_tp_from_panel_and_fact_must_match(monkeypatch, tmp_path):
    monkeypatch.setattr(I, "ROOT", tmp_path)
    ts = pd.Timestamp
    K = pd.DataFrame({"date": [ts("2018-01-03"), ts("2018-01-04")], "ticker": "A", "y1": [2.0, 3.0], "tp1": [ts("2018-01-04"), ts("2018-01-05")]})
    for s, f in ((42, 1.0), (43, 9.0)):
        p = tmp_path / I.R / f"T3/s{s}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"date": K["date"], "ticker": "A", "rv": [2.0, 3.0], "f": [f, f]}).to_parquet(p, index=False)
    s = I.Ser("sr", "raw", "LightGBM", "KL0", {"dev": [["T3/s42.parquet"], ["T3/s43.parquet"]], "full": []})
    d = I.read_series(s, 1, "dev", K)
    assert d["lf"].iloc[0] == pytest.approx(np.log(3.0)) and list(d["tp"]) == list(K["tp1"]) and (d["lc"] == 0).all()
    bad = K.assign(y1=[2.0, 99.0])
    with pytest.raises(I.SpecMismatch):
        I.read_series(s, 1, "dev", bad)


def test_closed_pairs_strict_tplus_less_than_D():
    ts = pd.Timestamp
    fr = pd.DataFrame({"date": [ts("2018-01-30"), ts("2018-01-31")], "ticker": "A", "tp": [ts("2018-01-31"), ts("2018-02-01")]})
    D = ts("2018-02-01")
    assert list(I.closed(fr, D)["date"]) == [ts("2018-01-30")]  # пара с t⁺ = D не закрыта («закрыто + 1» запрещено)


def test_month_starts_and_pool_table_known_answer():
    days = pd.bdate_range("2018-01-01", periods=70)
    fr = pd.DataFrame({"date": days[:-1], "ticker": "A", "tp": days[1:]})
    ms = I.month_starts(fr["date"])
    assert ms[0] == pd.Timestamp("2018-01-01") and ms[1] == pd.Timestamp("2018-02-01") and ms[2] == pd.Timestamp("2018-03-01")
    pt = I.pool_table(fr, min_pool=22)
    jan = (fr["date"] < pd.Timestamp("2018-02-01")).sum()
    assert pt["n_dates"].iloc[0] == 0 and pt["n_dates"].iloc[1] == jan - 1  # последняя январская пара закрывается ровно в D
    assert pt["n_pairs"].iloc[1] == pt["n_dates"].iloc[1]
    assert list(pt["active"][:3]) == [False, jan - 1 >= 22, True]


def test_pool_activation_threshold_is_inclusive():
    days = pd.bdate_range("2018-01-01", periods=70)
    fr = pd.DataFrame({"date": days[:-1], "ticker": "A", "tp": days[1:]})
    n = int(I.pool_table(fr, 10 ** 9)["n_dates"].iloc[2])
    assert I.pool_table(fr, n)["active"].iloc[2] and not I.pool_table(fr, n + 1)["active"].iloc[2]


def test_check_core_refuses_har_rv_and_unknown_and_jumpless(monkeypatch):
    for sid in I.HAR_RV:
        with pytest.raises(I.NoJumpBlock):
            I.check_core(I.Ser(sid, "kal", "HAR-J", "KL1", {}))
    with pytest.raises(I.NoJumpBlock):
        I.check_core(I.Ser("NEW", "kal", "HAR-J", "KL1", {}))
    I.check_core(I.CORE[1])
    monkeypatch.setitem(I.REGS, "T1-FULL-FINAL", ("d", "w", "m"))
    with pytest.raises(I.NoJumpBlock):
        I.check_core(I.CORE[1])


def test_check_core_live_fix_n_inputs_mismatch_refused():
    live = [{"series_id": "T1-FULL-FINAL", "kl": "KL1", "n_inputs": 4.0, "series": {}}]
    with pytest.raises(I.NoJumpBlock):
        I.check_core(I.CORE[1], live)
    I.check_core(I.CORE[1], [{**live[0], "n_inputs": 25.0}])


def test_verify_real_files_ok_and_wrong_pin_or_live_sha_refused(monkeypatch):
    s = I.CORE[1]
    I.verify(s)
    p = "KAL/KAL.HARJ.KL1.dev.h1.parquet"
    live = [{"series_id": s.sid, "kl": s.kl, "series": {I.R + p: "0" * 64}}]
    with pytest.raises(I.NotFrozen):
        I.verify(s, live)
    monkeypatch.setitem(I.PIN, p, "0" * 64)
    with pytest.raises(I.NotFrozen):
        I.verify(s)


def test_every_series_file_is_pinned():
    for h in (1, 5, 22):
        for s in (I.CORE[h], I.CHAN[h]["X"], I.CHAN[h]["L"]):
            assert all(p in I.PIN for p in I._files(s)), s.sid


KNOWN = {1: (0.2836, 0.2821, 0.2781), 5: (0.3708, 0.3797, 0.3678), 22: (0.5308, 0.5358, 0.5265)}  # М17 dev ядра, X, L (FIX fix-h-1, ARH7 разд. 2; h5 X, L — зёрна усреднены в ln)


def q(fr, lf):
    r = fr["y"].to_numpy() / np.exp(lf)
    return fr.assign(q=r - np.log(r) - 1.0).groupby("ticker")["q"].mean().mean()


@pytest.mark.parametrize("h", [1, 5, 22])
def test_real_frame_dev_bounds_ell_and_published_qlike(h):
    fr = I.frame(h, "dev")
    assert fr["tp"].max() <= I.DEV_END and fr["date"].max() <= I.DEV_END and fr["date"].min() == pd.Timestamp("2017-01-03")
    assert (fr["y"] > 0).all() and not fr.duplicated(["date", "ticker"]).any() and fr["ticker"].nunique() == 17
    assert (fr["tp"] > fr["date"]).all()
    assert np.allclose(fr["ell"], 0.5 * (fr["lx"] + fr["ll"]) - fr["lk"], rtol=0, atol=1e-14)
    for lf, want in zip((fr["lk"], fr["lx"], fr["ll"]), KNOWN[h]):
        assert q(fr, lf) == pytest.approx(want, abs=5e-4)


def test_real_h1_channel_x_is_geometric_over_three_seeds_independent():
    fr = I.frame(1, "dev")
    d = pd.read_parquet(I.ROOT / I.R / "KAL/KAL.XGB.KL2.dev.h1.parquet").sort_values(["date", "ticker"])
    want = np.log(d[["f_s0", "f_s1", "f_s2"]].to_numpy()).mean(axis=1)
    assert np.allclose(fr["lx"].to_numpy(), want, rtol=0, atol=1e-13) and fr.attrs["n_seeds"]["X"] == 3
    assert not np.allclose(fr["lx"].to_numpy(), np.log(d["f_s0"].to_numpy()))
    k = pd.read_parquet(I.ROOT / I.R / "KAL/KAL.HARJ.KL1.dev.h1.parquet").sort_values(["date", "ticker"])
    assert np.allclose(fr["lk"].to_numpy(), np.log(k["f_s0"].to_numpy())) and np.allclose(fr["lc"].to_numpy(), np.log(k["c_s0"].to_numpy()))
