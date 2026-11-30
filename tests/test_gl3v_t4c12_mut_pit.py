"""Р7-C12, K12-2: мутанты карточки М1–М10 (PIT входа, определение ℓ5, PIN и запрет данных, 4 последние даты, контроли сдвига и «того же уровня», эмбарго, вложение 13 входов, знаки монотонности).
Мутант = подмена в памяти (monkeypatch, восстанавливается), проверка обязана упасть на мутанте и пройти на честном пути. Реальные входы читаются только до 2021-12-31 (по PIN); ничего не пишется."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c10 import feat10 as FE, form10 as F
from models_v2.gl3v.t4c12 import kadr12 as K, ser12 as SE, walk12 as WK
from models_v2.gl3v.t4c7 import walk as W
from models_v2.gl3v.t4c9 import kadr9 as K9, stupeni as ST
from tests.gl3v_t4c12_helpers import frame1


def bits(x):
    return np.ascontiguousarray(np.asarray(x, float)).view(np.int64)


@pytest.fixture(scope="module")
def real1():
    return K.frame(1, "dev")


# ---------- М1: ℓ5 со строки t⁺ ----------
def test_m1_l5_uses_release_date_d_not_tp(real1, monkeypatch):
    u = K9.unit(5)
    oracle = dict(zip(zip(u["key"]["date"], u["key"]["ticker"]), u["series"]["F"]))
    key = real1["key"]
    exp = np.array([oracle.get((d, t), np.nan) for d, t in zip(key["date"], key["ticker"])])
    ok = ~np.isnan(exp)
    assert ok.sum() > 20000 and np.array_equal(bits(real1["p5"][ok]), bits(exp[ok]))        # честный путь: P5½ той же даты d, побитно
    monkeypatch.setattr(K9, "join_key", lambda k, o, v, f, by="date": _join_tp(k, o, v, f))
    with pytest.raises(K.SpecMismatch):                                                          # мутант (ключ по t⁺ единицы): сверка с full-рядом по общим строкам отказывает
        K.p5_on(key)
    bad = _join_tp(key, K9.unit(5)["key"], K9.unit(5)["series"]["F"], np.nan)[0]
    assert np.nanmean(np.abs(bad - real1["p5"]) > 1e-9) > 0.5                                    # и значения сильно отличаются от честных


def _join_tp(key, other, v, fill):
    o = pd.DataFrame({"date": other["tp"].to_numpy(), "ticker": other["ticker"].to_numpy(), "v": np.asarray(v, float)})
    m = key[["date", "ticker"]].merge(o, on=["date", "ticker"], how="left")
    ok = ~m["v"].isna().to_numpy()
    return np.where(ok, m["v"].to_numpy(), fill), ok


# ---------- М2: определение ℓ5 ----------
def test_m2_l5_is_p5_minus_hh_not_hg_and_not_level(real1):
    assert np.array_equal(bits(real1["l5"]), bits(real1["p5"] - real1["b0"]))
    assert np.abs(real1["l5"] - (real1["p5"] - real1["hg"])).max() > 1e-3                      # «к ln HG» — другой ряд
    assert np.abs(real1["l5"] - real1["p5"]).min() > 0.0 and abs(float(np.mean(real1["l5"]))) < 1.0   # «уровень ln P5½» ≈ −8: мутант не проходит порог


# ---------- М3: PIN и запрет данных ----------
def test_m3_pin_refuses_substituted_file_and_clip(monkeypatch):
    K.pin_check()
    monkeypatch.setitem(K.PIN, "T4C10H1.unit_h1_O.pkl", "0" * 64)
    with pytest.raises(K.NotFrozen):
        K.pinned("T4C10H1.unit_h1_O.pkl")
    monkeypatch.undo()
    assert K.full5("dev")["date"].max() <= K.END["dev"] and K.full5("full")["date"].max() <= K.END["full"]
    assert K.END["full"] < pd.Timestamp("2026-03-02")


def test_m3_full5_reads_only_date_ticker_lnf(monkeypatch):
    K.full5.cache_clear()
    seen = []
    real = K.pq.read_table
    monkeypatch.setattr(K.pq, "read_table", lambda *a, **k: (seen.append(k.get("columns")), real(*a, **k))[1])
    K.full5("dev")
    K.full5.cache_clear()
    assert seen == [["date", "ticker", "lnf"]]                                                  # y и t⁺ полного ряда не читаются


# ---------- М4: 4 последние даты dev ----------
def test_m4_last_dates_filled_from_full_series_not_ffill_or_zero(real1):
    assert real1["n_fill"] == 68 and np.isfinite(real1["l5"]).all()
    last = real1["key"]["date"] > K9.unit(5)["key"]["date"].max()
    assert last.sum() == 68
    f = K.full5("dev").set_index(["date", "ticker"])["lnf"]
    exp = np.array([f[(d, t)] for d, t in zip(real1["key"]["date"][last], real1["key"]["ticker"][last])]) - real1["b0"][last.to_numpy()]
    assert np.array_equal(bits(real1["l5"][last.to_numpy()]), bits(exp))
    ff = pd.Series(np.where(last, np.nan, real1["l5"])).groupby(real1["tk"]).ffill().to_numpy()   # мутант ffill
    assert np.abs(ff[last.to_numpy()] - real1["l5"][last.to_numpy()]).max() > 1e-4 and np.abs(real1["l5"][last.to_numpy()]).max() > 1e-4   # и 0 — не то же


# ---------- М5: контроль сдвига ----------
def _shift_ok(fn, fr):
    s = fn(fr)
    for i in ST.order_of(fr["tk"], fr["d"]):
        if not (np.isnan(s[i[:252]]).all() and np.array_equal(s[i[252:]], fr["l5"][i[:-252]])):
            return False
    return True


def test_m5_shift_control_mutants_caught():
    fr = frame1(nt=3)
    assert _shift_ok(SE.shift_l5, fr)
    assert not _shift_ok(lambda f: np.roll(f["l5"], 252), fr)                                    # np.roll
    assert not _shift_ok(lambda f: ST.shifted(f["l5"], f["tk"], f["d"], 251, np.nan), fr)         # 251


def test_m5_hgtp_shifts_only_l5_column(monkeypatch):
    fr = frame1(nt=3)
    cap = []

    def spy(f, X, mono=None):
        cap.append(np.array(X))
        return f["b0"], []

    monkeypatch.setattr(SE, "walk", spy)
    SE.h1_series(fr, want=("HGTp",))
    X = cap[0]
    assert X.shape[1] == 14 and np.array_equal(X[:, :13], fr["x13"]) and np.array_equal(X[:, 13], SE.shift_l5(fr), equal_nan=True)


# ---------- М6: контроль «тот же уровень» ----------
def test_m6_past_mean_mutants_caught():
    fr = frame1(nt=2)
    x, i = fr["l5"], SE.ST.order_of(fr["tk"], fr["d"])[0]
    honest = SE.past_mean(x, fr["tk"], fr["d"])
    with_d = pd.Series(x[i]).rolling(252, min_periods=60).mean().to_numpy()                      # мутант: окно включает строку d
    whole = np.full(len(i), x[i].mean())                                                          # мутант: по всей выборке
    x2 = x.copy()
    x2[i[300]] += 5.0
    h2 = SE.past_mean(x2, fr["tk"], fr["d"])
    assert np.array_equal(bits(honest[i[:301]]), bits(h2[i[:301]]))                               # честный: значение дня d не входит
    assert not np.allclose(with_d[300], pd.Series(x2[i]).rolling(252, min_periods=60).mean().to_numpy()[300])
    assert np.abs(whole - honest[i])[300] > 1e-6 or np.isnan(honest[i[:60]]).all()


# ---------- М7: сетка и seed ----------
def test_m7_grid_and_seed_declared():
    assert F.TREES == (50, 100, 200, 400) and WK.TREES == F.TREES
    assert F.GBM_P["seed"] == 42 and WK.GBM_P is F.GBM_P


def test_m7_zero_trees_available_g_zero_bitwise_on_noise():
    fr = frame1(nt=4, sig=0.0, l5_sig=0.0, seed=11, start="2016-01-04", end="2019-12-31")
    eta, sn = SE.walk(fr, fr["x13"])
    off = [s["year"] for s in sn if s["active"] and s["point"] == 0.0]
    assert off, "на шуме хотя бы один год без точки (0 деревьев в сетке)"
    for y in off:
        k = (fr["d"] >= np.datetime64(f"{y}-01-01")) & (fr["d"] < np.datetime64(f"{y + 1}-01-01"))
        assert np.array_equal(bits(eta[k]), bits(fr["b0"][k]))


# ---------- М8: эмбарго ----------
def _no_overlap(spy, d, tp):
    return all(tp[T].max() < d[V].min() for T, V in spy)


def test_m8_embargo_equals_h_and_blocks_disjoint(monkeypatch):
    fr = frame1(nt=3, end="2018-12-31")
    h = 5
    y = fr["y"]
    spec, blocks = [], []
    real = W.blocks_of

    def spy(d, tp, P, s):
        spec.append(s.embargo)
        out = real(d, tp, P, s)
        blocks.extend(out)
        return out

    monkeypatch.setattr(W, "blocks_of", spy)
    tp5 = np.asarray(fr["d"])                                                                     # пары h = 5: t⁺ = d + 5 сессий
    cal = np.unique(fr["d"])
    tp5 = cal[np.minimum(np.searchsorted(cal, fr["d"]) + h, len(cal) - 1)]
    WK.walk_g(fr["d"], tp5, fr["tk"], y, fr["b0"], fr["x13"], h, range(2017, 2019))
    assert set(spec) == {h} and blocks and _no_overlap(blocks, fr["d"], tp5)
    mut = [real(fr["d"], tp5, W.closed(tp5, np.datetime64("2018-01-01")), W.RSpec(embargo=0))]   # мутант: эмбарго 0
    assert not _no_overlap(mut[0], fr["d"], tp5)


# ---------- М9: вложение 13 входов ----------
def test_m9_params_and_column_order_mutants_break_bitwise():
    fr = frame1(nt=3, end="2018-12-31")
    base = WK.walk_g(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["b0"], fr["x13"], 1, range(2017, 2019))[0]
    from models_v2.gl3v.t4c10 import walk10 as W10
    ref = W10.walk_g(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["b0"], fr["x13"], 1, "gbm", range(2017, 2019))[0]
    assert np.array_equal(bits(base), bits(ref))
    mut_p = WK.walk_g(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["b0"], fr["x13"], 1, range(2017, 2019), F.GBM_P | {"learning_rate": 0.031})[0]
    mut_c = WK.walk_g(fr["d"], fr["tp"], fr["tk"], fr["y"], fr["b0"], fr["x13"][:, ::-1], 1, range(2017, 2019))[0]
    assert not np.array_equal(bits(mut_p), bits(ref)) and not np.array_equal(bits(mut_c), bits(ref))


# ---------- М10: HGTMb ----------
def test_m10_mono_signs_columns_and_l5_unconstrained(monkeypatch):
    fr = frame1(nt=2)
    fr["x13"] = np.tile(np.arange(13, dtype=float), (len(fr["y"]), 1))                              # столбец j == j
    cap = []

    def spy(f, X, mono=None):
        cap.append((np.array(X[0]), None if mono is None else list(mono)))
        return f["b0"], []

    monkeypatch.setattr(SE, "walk", spy)
    SE.h1_series(fr, want=("HGTMb", "HGMb"))
    idx = [FE.HG_COLS.index(c) for c in ["rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh"]]
    (x_mb, m_mb), (x_g, m_g) = cap
    assert list(x_mb[:6]) == idx and m_mb == [-1, -1, -1, 1, 1, 1, 0] and len(x_mb) == 7           # ℓ5 — последний, знак 0
    assert list(x_g) == idx and m_g == [-1, -1, -1, 1, 1, 1]
