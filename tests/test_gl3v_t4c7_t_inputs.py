"""Тестировщик C7, лист T: кадры (`inputs`) — сборка ℓ, ядро с КЛ, геометрический ансамбль зёрен, КЛ каналов, блок скачков ядра. Мутанты карточек: h1 № 9, 17, 18, 20; h5 № 12, 18, 19, 21; h22 № 8, 14, 15.
Файлы рядов — синтетика во временном каталоге; живой FIX и сеть не читаются."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

import test_gl3v_t4c7_t_mut as MU
from models_v2.gl3v.t4c7 import inputs as I

ts = pd.Timestamp
N = 6
DATES = pd.bdate_range("2018-01-02", periods=N)


def series(lf, lc=0.0):
    return pd.DataFrame({"date": DATES, "ticker": "A", "rv": np.exp(np.arange(N) * 0.2), "tp": DATES + pd.offsets.BDay(1), "lf": lf, "lc": lc})


def fake_read(s, h, scope, K):
    lf = {I.CORE[1].sid: np.arange(N) * 0.1 - 9.0, I.CHAN[1]["X"].sid: np.arange(N) * 0.3 - 8.0, I.CHAN[1]["L"].sid: np.arange(N) ** 2 * 0.05 - 8.5}[s.sid]
    out = series(lf, 0.25 if s.sid == I.CORE[1].sid else 0.0)
    out.attrs["n_seeds"] = 1
    return out


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(I, "keys", lambda end, hs=(1,): None)
    monkeypatch.setattr(I, "live_versions", lambda h: [])
    monkeypatch.setattr(I, "verify", lambda s, live=None: None)
    monkeypatch.setattr(I, "read_series", fake_read)
    return monkeypatch


def frame_check():
    fr = I.frame(1, "dev")
    c, x, l = (fake_read(s, 1, "dev", None) for s in (I.CORE[1], I.CHAN[1]["X"], I.CHAN[1]["L"]))
    assert np.array_equal(fr["lk"], c["lf"]) and np.array_equal(fr["lc"], c["lc"])        # ln F⁰ = ряд с КЛ как есть (КЛ один раз), ln c_K — отдельно
    assert np.allclose(fr["ell"], 0.5 * (x["lf"] + l["lf"]) - c["lf"], rtol=0, atol=1e-12)  # ℓ = ln√(X·L) − ln F⁰ на ОДНОЙ строке (d)
    assert np.allclose(fr["lk"] - fr["lc"], c["lf"] - c["lc"])                            # F_K = F⁰ / c_K — П4: ячейки 2×2 делятся точно


def test_t23_ell_is_built_row_by_row_and_core_calibration_once_h1_n9_n20_h5_n12_n21(env):
    """Мутанты: X (или L) из строки d + 1 / t⁺ + 1; КЛ ядра применена дважды (lk = lf + ln c_K). Код кадра h-независим (h1, h5, h22)."""
    MU.caught(frame_check, (I, "frame", ('lx=rd["X"]["lf"].to_numpy(float)', 'lx=rd["X"]["lf"].shift(-1).ffill().to_numpy(float)')))
    MU.caught(frame_check, (I, "frame", ('ll=rd["L"]["lf"].to_numpy(float)', 'll=rd["L"]["lf"].shift(-1).ffill().to_numpy(float)')))
    MU.caught(frame_check, (I, "frame", ('lk=b["lf"].to_numpy(float)', 'lk=(b["lf"] + b["lc"]).to_numpy(float)')))


def test_t24_frame_refuses_core_without_jump_block_before_reading_h1_n18(env):
    """Мутант: `check_core` не вызван в кадре — HAR-RV под видом ядра проходит (толкование (101), № 227)."""
    def check():
        har_rv = dataclasses.replace(I.CORE[1], sid="T1S.S1")
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(I.CORE, 1, har_rv)
            MU.must_raise(I.NoJumpBlock, lambda: I.frame(1, "dev"))
    MU.caught(check, (I, "frame", ("check_core(core, live_versions(h))", "pass")))


def core_check():
    for h in (1, 5, 22):
        I.check_core(I.CORE[h])                                                           # честные ядра проходят
    for sid in I.HAR_RV:
        MU.must_raise(I.NoJumpBlock, lambda: I.check_core(dataclasses.replace(I.CORE[1], sid=sid)))
    MU.must_raise(I.NoJumpBlock, lambda: I.check_core(dataclasses.replace(I.CORE[1], sid="неизвестный")))
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(I.REGS, "T1-FULL-FINAL", ("lnRV_d", "lnRV_w", "lnRV_m"))              # HAR-J без регрессоров скачков
        MU.must_raise(I.NoJumpBlock, lambda: I.check_core(I.CORE[1]))


def test_t25_core_must_have_jump_block_h1_n18():
    """Мутанты: проверка «HAR-J обязан иметь J-регрессоры» снята; отказ по HAR-RV / неизвестному id снят."""
    MU.caught(core_check, (I, "check_core", ('if s.model == "HAR-J" and not any(r.startswith("J") for r in regs):', "if False:")))
    MU.caught(core_check, (I, "check_core", ("if s.sid in HAR_RV or regs is None:", "if False:")))


def write_kal(root, rel, rows, seeds, c=1.0):
    p = root / I.R / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["date", "ticker", "rv", "tp", *seeds]).assign(c_s0=c).to_parquet(p, index=False)


def seeds_check(root):
    kal = I.Ser("sk", "kal", "XGBoost", "KL2", {"dev": [["KAL/x.parquet"]], "full": [["KAL/x.parquet"]]})
    d = I.read_series(kal, 1, "dev", None)
    assert d["lf"].iloc[0] == pytest.approx(np.log(4.0)) and d.attrs["n_seeds"] == 3     # среднее ln по зёрнам (1, 4, 16), не первое зерно (0)
    K = pd.DataFrame({"date": [ts("2018-01-03")], "ticker": "A", "y1": [2.0], "tp1": [ts("2018-01-04")]})
    raw = I.Ser("sr", "raw", "LightGBM", "KL0", {"dev": [[f"T3/s{s}.parquet"] for s in (42, 43, 44)], "full": []})
    r = I.read_series(raw, 1, "dev", K)
    assert r["lf"].iloc[0] == pytest.approx(np.log(4.0)) and (r["lc"] == 0).all()        # то же для исходных зёрен (канал L / ядро h22)


@pytest.fixture
def seed_files(tmp_path, monkeypatch):
    monkeypatch.setattr(I, "ROOT", tmp_path)
    write_kal(tmp_path, "KAL/x.parquet", [(ts("2018-01-03"), "A", 2.0, ts("2018-01-04"), 1.0, 4.0, 16.0)], ("f_s0", "f_s1", "f_s2"))
    for s, f in ((42, 1.0), (43, 4.0), (44, 16.0)):
        p = tmp_path / I.R / f"T3/s{s}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"date": [ts("2018-01-03")], "ticker": "A", "rv": [2.0], "f": [f]}).to_parquet(p, index=False)
    return tmp_path


def test_t26_channel_is_geometric_mean_of_all_seeds_h1_n17_h5_n18_h22_n14(seed_files):
    """Мутанты: канал X / L (и ядро h22) по первому зерну — в калиброванном файле и в исходных зёрнах."""
    ck = lambda: seeds_check(seed_files)  # noqa: E731
    MU.caught(ck, (I, "read_series", ("lf=np.log(d[sc].to_numpy(float)).mean(axis=1)", "lf=np.log(d[sc].to_numpy(float))[:, 0]")))
    MU.caught(ck, (I, "read_series", (".mean(axis=0)", "[0]")))


def calibration_check(root):
    """Спай на `kcalc.calibrate`: rawcal-ряд калибруется своим вариантом КЛ, raw-ряд — не калибруется вовсе."""
    K = pd.DataFrame({"date": [ts("2018-01-03")], "ticker": "A", "y5": [2.0], "tp5": [ts("2018-01-10")]})
    seen = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(I.kcalc, "calibrate", lambda d, kl, cell, pools=None: seen.append(kl) or d.assign(f=d["f"] * 2.0))
        for kind, kl in (("rawcal", "KL1"), ("raw", "KL0")):
            s = I.Ser("s", kind, "LightGBM", kl, {"dev": [[f"T3/s{x}.parquet"] for x in (42, 43, 44)], "full": []})
            I._seed_frames(s, 5, "dev", K)
    assert seen == ["KL1"] * 3, f"КЛ применена не так: {seen}"                           # 3 зерна rawcal, ни одного вызова для raw


def test_t27_channel_calibration_variant_is_kl1_for_h5_l_and_none_for_raw_h5_n19_h22_n15(seed_files, tmp_path):
    """Мутанты: канал L h5 калибруется КЛ0 вместо КЛ1; сырое ядро h22 (КЛ0) тоже калибруется (КЛ1 вместо выбранной КЛ0)."""
    for p in (tmp_path / I.R / f"T3/s{s}.parquet" for s in (42, 43, 44)):
        d = pd.read_parquet(p)
        d.assign(date=ts("2018-01-03")).to_parquet(p, index=False)
    ck = lambda: calibration_check(tmp_path)  # noqa: E731
    MU.caught(ck, (I, "_seed_frames", ("kcalc.calibrate(d, s.kl, cell)", 'kcalc.calibrate(d, "KL0", cell)')))
    MU.caught(ck, (I, "_seed_frames", ('if s.kind == "rawcal":', 'if s.kind in ("rawcal", "raw"):')))


def test_t28_card_table_of_series_and_calibrations_h1_n19_h5_n19_h22_n15():
    """Таблица карточек (разд. 1 по h): ядро и каналы — id, вид, КЛ. Мутанты: любая подмена КЛ или вида в `CORE` / `CHAN`."""
    def check():
        got = {(h, r): (s.sid, s.kind, s.kl) for h in (1, 5, 22) for r, s in (("core", I.CORE[h]), ("X", I.CHAN[h]["X"]), ("L", I.CHAN[h]["L"]))}
        assert got == {(1, "core"): ("T1-FULL-FINAL", "kal", "KL1"), (1, "X"): ("T2-FULL", "kal", "KL2"), (1, "L"): ("T3c5.F2f", "raw", "KL0"),
                       (5, "core"): ("T1-C3B-HARC-F", "kal", "KL1"), (5, "X"): ("T2U.Kv.r2", "kal", "KL1"), (5, "L"): ("T3S2.R2", "rawcal", "KL1"),
                       (22, "core"): ("T1c9.HARC22", "raw", "KL0"), (22, "X"): ("T2S2.K3", "raw", "KL0"), (22, "L"): ("T3c3.F3", "raw", "KL0")}
    swap = lambda h, r, kl: ("=", {**I.CHAN, h: {**I.CHAN[h], r: dataclasses.replace(I.CHAN[h][r], kl=kl)}})  # noqa: E731
    MU.caught(check, (I, "CHAN", swap(5, "L", "KL0")))
    MU.caught(check, (I, "CHAN", swap(1, "X", "KL1")))
    MU.caught(check, (I, "CORE", ("=", {**I.CORE, 22: dataclasses.replace(I.CORE[22], kl="KL1")})))
    MU.caught(check, (I, "CORE", ("=", {**I.CORE, 5: dataclasses.replace(I.CORE[5], kl="KL0")})))
