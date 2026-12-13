"""W15-BR, тестировщик: склад `wbr_data` на синтетическом рынке (FakeSrc, seed 85803/85804/85805/85806) против независимых оракулов на чистом Python и мутанты (копии в tmp_path).
Реальные бары не читаются (`Src` подменён `FakeSrc` с той же обрезкой begin ≤ cut 18:40); боевой склад не создаётся (`build_cut` подменён). Допуск 95800…95899 не вызывается."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import s18_wbr_helpers as H
from models_v2.s18 import wbr_data as WD

guard = H.guard
CAUGHT = H.CAUGHT
_C: dict = {}
CUT_FULL, CUT_MID = pd.Timestamp("2019-12-31"), pd.Timestamp("2018-09-14")


def eq(a, b, tol=1e-12):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=tol, equal_nan=True)


def market():
    """Рынок с дырами (в бумагах 0 и 3): окна концов закрыты частично и целиком."""
    if "m" not in _C:
        m = H.make_market()
        d = pd.bdate_range("2018-01-03", periods=330)
        for t in (H.pap()[0], H.pap()[3]):
            for di, sl in ((50, (15, 16, 17)), (60, (17,)), (70, (52,)), (80, (50, 51, 52)), (90, (0, 1)), (100, (0, 1, 2)), (110, (16, 17)), (120, (14, 15, 16, 17)), (130, (51, 52)), (140, (0, 1, 3))):
                m[t] = H.drop_slots(m[t], d[di], sl)
        _C["m"] = m
    return _C["m"]


def EL():
    if "e" not in _C:
        E, L, days = H.syn_EL()
        _C["e"] = (E, L, days, H.ora_features(E, L, days))
    return _C["e"]


# ---------------------------------------------------------------- честные проверки (аргумент — модуль)
def a_pap(W):
    assert tuple(W.PAP) == H.pap() and len(W.PAP) == 16, "состав 16 бумаг ≠ prov4.PAPERS"
    assert "SBER" not in W.PAP and "IMOEX" not in W.PAP, "SBER / IMOEX среди 16 бумаг (№ 181)"


def a_consts(W):
    assert (W.MIN_PAP, W.WIN, W.MIN_WIN, W.ACAP) == (8, 250, 120, 6.0), "константы склада"
    assert (W.START, W.EARLY, W.CLOSE) == ((0, 1, 2), (17, 16, 15), (52, 51, 50)), "окна концов"
    assert W.VERSION == "wbr-1" and W.TAG == 84899 and not (85800 <= W.TAG <= 85899 or 95800 <= W.TAG <= 95899), "TAG / VERSION"
    assert len(W.ARR) == 18 and W.ARR[0] == "dates" and {"xb", "xp", "xw", "dn"} <= set(W.ARR), "ARR"


def a_ends_known(W):
    LC, LO = np.full((4, 53), np.nan), np.full((4, 53), np.nan)
    LO[3, 2], LC[3, 17], LC[3, 50] = np.log(100.0), np.log(101.0), np.log(99.0)      # границы окон: O только слот 2, C^E только слот 17, C^D только слот 50
    LO[0, 1], LO[0, 2] = np.log(100.0), np.log(90.0)        # слот 0 нет: O — первый присутствующий (1), не последний
    LC[0, 15], LC[0, 16] = np.log(99.0), np.log(102.0)      # слот 17 нет: C^E — последний присутствующий (16), не 15
    LC[0, 50], LC[0, 51] = np.log(98.0), np.log(103.0)      # слот 52 нет: C^D — слот 51, не 50
    LO[1, 0], LC[1, 14], LC[1, 52] = np.log(100.0), np.log(105.0), np.log(101.0)      # слот 14 вне окна: C^E нет → NaN, заполнения нет (Д4)
    LO[2, 3], LC[2, 17], LC[2, 52] = np.log(100.0), np.log(101.0), np.log(102.0)      # слот 3 вне окна начала: O нет → NaN
    e, l = W.ends(LC, LO)
    assert abs(e[0] - (np.log(102.0) - np.log(100.0))) < 1e-15 and abs(l[0] - (np.log(103.0) - np.log(102.0))) < 1e-15, "известный ответ e, l сессии 0"
    assert np.isnan(e[1]) and np.isnan(l[1]), "нет бара в окне C^E — бумага отсутствует (NaN, без ffill/нулей)"
    assert np.isnan(e[2]) and abs(l[2] - (np.log(102.0) - np.log(101.0))) < 1e-15, "нет бара в окне начала — e NaN (l от O не зависит)"
    assert abs(e[3] - np.log(1.01)) < 1e-15 and abs(l[3] - (np.log(99.0) - np.log(101.0))) < 1e-15, "граничные слоты 2, 17, 50 окон"


def a_breadth_known(W):
    E = np.array([[1, 2, 3, 4, -1, -2, 0.5, 0.3, 0, 2.0],
                  [1, 2, 3, 4, -1, -2, 0.5, np.nan, np.nan, np.nan],
                  [0.0] * 10, [1, -1, 1, -1, 1, -1, 1, -1, 1, -1.0]])
    F = np.array([[1, -1, 2, 3, -1, 1, 0.2, -0.1, 5, 1.0],
                  [1, -1, 2, 3, -1, 1, 0.2, 5, 5, 5.0],
                  [0.0] * 10, [0.5] * 10])
    n, fE, fD, b, w = W.breadth(E, F)
    assert list(n) == [10, 7, 10, 10], "n присутствующих (e_i конечен и f_i конечен)"
    assert abs(fE[0] - 0.98) < 1e-12 and abs(fD[0] - 1.11) < 1e-12, "f_E, f_D"
    assert b[0] == 0.5, "b = (поддержали и удержали)/n = 5/10; e_i = 0 — не поддержка: %r" % b[0]
    assert w[0] == 0.7, "w = доля по знаку f_D = 7/10"
    assert np.isnan([fE[1], fD[1], b[1], w[1]]).all(), "n < 8 — всё NaN"
    assert np.isnan(b[2]) and np.isnan(w[2]), "знак 0: признак не определён (не 1,0 из «0 = 0»)"
    assert np.isnan(b[3]) and w[3] == 1.0, "f_E = 0 → b NaN, w определён по знаку f_D"


def a_amp_oracle(W):
    rng = np.random.default_rng(85806)
    f = rng.normal(0, 0.01, 330)
    f[rng.random(330) < 0.05] = np.nan
    f[300] = 1000 * float(np.nanmedian(np.abs(f[50:300])))
    a = W.amp(f)
    assert eq(a, H.ora_amp(f)), "amp ≠ оракулу (окно s − 250…s − 1, ≥ 120, обрезка 6)"
    assert np.isnan(a[:120]).all() and a[300] == 6.0, "первые 120 — NaN; выброс обрезан на 6"


def a_amp_pit(W):
    rng = np.random.default_rng(85806)
    f = rng.normal(0, 0.01, 330)
    a0 = W.amp(f)
    s0 = 200
    f2 = f.copy()
    f2[s0 + 1:] *= 7.0
    assert W.amp(f2)[: s0 + 1].tobytes() == a0[: s0 + 1].tobytes(), "будущее f меняет α_s ≤ s0"
    med = float(np.median(np.abs(f[s0 - 250 if s0 >= 250 else 0: s0])))
    assert abs(a0[s0] * med - abs(f[s0])) < 1e-12 or a0[s0] == 6.0, "медиана амплитуды содержит день s (нужны только прошлые)"


def a_ols_oracle(W):
    rng = np.random.default_rng(85806)
    X = np.column_stack([np.ones(330), rng.uniform(0, 3, 330), rng.uniform(0, 1, 330)])
    y = 0.3 + 0.5 * X[:, 1] + 0.2 * X[:, 2] + rng.normal(0, 0.05, 330)
    y[rng.random(330) < 0.05] = np.nan
    X[7, 1] = np.nan
    assert eq(W.ols_fit(y, X), H.ora_ols(y, X), 1e-9), "ols_fit ≠ оракулу"
    yy = X @ np.array([0.3, 0.5, 0.2])
    out = W.ols_fit(np.where(np.isfinite(X).all(1), yy, np.nan), X)
    ok = np.isfinite(out)
    assert not ok[:120].any() and ok[121:].all() and eq(out[ok], yy[ok], 1e-9), "безшумный известный ответ: ŷ = y со 120-й сессии, NaN раньше"
    assert np.isnan(out[7]), "X_s с NaN — прогноз NaN"


def a_ols_pit(W):
    """Порча b_s не меняет b̂_s (окно ожидания без дня s; RISKS разд. 1): собственная проверка склада к этому тавтологична."""
    rng = np.random.default_rng(85806)
    X = np.column_stack([np.ones(330), rng.uniform(0, 3, 330), rng.uniform(0, 1, 330)])
    y = 0.3 + 0.5 * X[:, 1] + rng.normal(0, 0.05, 330)
    base, s0 = W.ols_fit(y, X), 200
    for what, idx in (("день s", [s0]), ("будущее", list(range(s0, 330)))):
        y2 = y.copy()
        y2[idx] += 5.0
        assert W.ols_fit(y2, X)[: s0 + 1].tobytes() == base[: s0 + 1].tobytes(), "порча y (%s) меняет b̂_s0 или прошлое" % what
    y3 = y.copy()
    y3[s0 - 1] += 5.0
    assert W.ols_fit(y3, X)[s0] != base[s0], "тест слеп: порча s0 − 1 не меняет b̂_s0"


def a_donors(W):
    E, L, days, ora = EL()
    n, fE, fD, b, w = H.ora_breadth(E, E + L)
    aE = H.ora_amp(fE)
    dn = W.donors(fE, aE, days)
    assert np.array_equal(dn, H.ora_donors(fE, aE, days)), "доноры ≠ оракулу (окно, знак, терциль, rng([84899, ordinal]))"
    has, s = dn >= 0, np.arange(len(dn))
    assert has.sum() > 100 and (dn[has] < s[has]).all() and (dn[has] >= s[has] - 250).all(), "донор не из [s − 250, s − 1] (будущее, № 35, 181)"
    sg = np.sign(fE)
    assert (sg[dn[has]] == sg[has]).all() and (sg[has] != 0).all(), "знак f_E донора ≠ знаку дня (или знак 0)"
    assert dn[420] == -1 and dn[:120].max() == -1, "знак 0 / меньше 120 прошлых — донора нет (−1)"
    assert not np.array_equal(W.donors(fE, aE, days + pd.Timedelta(days=1)), dn), "выбор не зависит от порядкового номера даты (rng([TAG, ordinal]))"
    fE2 = np.abs(fE)
    fE2[450] = -abs(fE[450]) - 1e-3
    assert dn[450] >= 0 and W.donors(fE2, aE, days)[450] == -1, "нет кандидатов того же знака — донор −1"


def a_late_perm(W):
    rng = np.random.default_rng(85806)
    L = rng.normal(0, 1, (40, 16))
    dn = np.array([-1, 0, 0, 1, 2] + [3] * 35)
    Lp = W.late_perm(L, dn)
    assert np.isnan(Lp[0]).all(), "нет донора — NaN"
    assert all(Lp[s].tobytes() == L[dn[s]].tobytes() for s in range(1, 40)), "поздний вектор донора перенесён не целиком по 16 бумагам побитно"
    assert not np.array_equal(Lp[5], L[5]), "перестановка тождественна"


def a_features_oracle(W):
    E, L, days, ora = EL()
    st = W.features(dict(days=days, E=E, L=L))
    assert st["dates"].tobytes() == days.to_numpy("datetime64[ns]").tobytes(), "dates"
    assert set(st) == set(W.ARR), "ключи ≠ ARR"
    for k in ("n", "dn", "n_p"):
        assert np.array_equal(st[k], ora[k]), "%s ≠ оракулу" % k
    for k in ("fE", "fD", "b", "w", "aE", "aD", "bh", "wh", "xb", "xw", "bp", "wp", "bph", "xp"):
        assert eq(st[k], ora[k], 1e-9), "признак %s ≠ оракулу (макс. расхождение %.2e)" % (k, np.nanmax(np.abs(np.asarray(st[k], float) - ora[k])))
    assert np.isfinite(st["xb"]).sum() > 100 and np.isfinite(st["xp"]).sum() > 100, "стенд пуст"
    assert not eq(st["xb"], st["xp"], 1e-6) and not eq(st["xb"], st["xw"], 1e-6), "x_b ≈ x_p или x_w"


def a_features_late_own(W):
    """Поздний участок дня s не входит в x_p дня s (берётся поздний участок донора): порча L_s меняет b_s, не меняет b^π_s."""
    E, L, days, _ = EL()
    base, s0 = W.features(dict(days=days, E=E, L=L)), 450
    L2 = L.copy()
    L2[s0] += 0.05
    ch = W.features(dict(days=days, E=E, L=L2))
    assert base["b"][s0] != ch["b"][s0] or base["w"][s0] != ch["w"][s0], "стенд: порча L_s не меняет доли дня"
    assert ch["dn"][s0] == base["dn"][s0] and ch["bp"][s0] == base["bp"][s0] and ch["wp"][s0] == base["wp"][s0], "поздний участок дня s влияет на переставленный признак дня s"


def a_prepare_oracle(W):
    src, E_sh = H.FakeSrc(market()), None
    p = W.prepare(CUT_FULL, src)
    days = pd.DatetimeIndex(p["days"])
    assert len(days) == 330 and p["E"].shape == (330, 16) and p["L"].shape == (330, 16), "форма E, L (16 бумаг, сессии SBER)"
    for j, t in enumerate(H.pap()):
        E, L = H.ora_el(market()[t], days)
        assert eq(p["E"][:, j], E, 1e-15) and eq(p["L"][:, j], L, 1e-15), "E, L бумаги %s ≠ оракулу" % t
    assert np.isnan(p["E"][50, 0]) and np.isnan(p["L"][80, 0]) and np.isnan(p["E"][100, 0]) and np.isfinite(p["E"][60, 0]), "дыры: NaN без заполнения, последний / первый присутствующий"
    assert isinstance(p["bars_sha"], str) and len(p["bars_sha"]) == 64


def a_prepare_pit(W):
    m = market()
    full, part = W.prepare(CUT_FULL, H.FakeSrc(m)), W.prepare(CUT_MID, src := H.FakeSrc(m))
    k = len(part["days"])
    assert part["days"].max() <= CUT_MID and part["days"].equals(full["days"][:k]) and 100 < k < 330, "дни после cut (a) в календаре"
    assert part["E"].tobytes() == full["E"][:k].tobytes() and part["L"].tobytes() == full["L"][:k].tobytes(), "сборка по барам ≤ cut ≠ префиксу полной сборки"
    assert src.calls and all(c == CUT_MID for _, c in src.calls), "бары запрошены не по cut"
    d_ev = pd.bdate_range("2018-01-03", periods=330)[60]
    m3, m2 = {t: b.copy() for t, b in m.items()}, {t: b.copy() for t, b in m.items()}
    for t in H.pap() + ("SBER",):
        fut = m3[t]["begin"] > pd.Timestamp(CUT_MID) + pd.Timedelta(hours=18, minutes=40)      # порча всего, что после cut
        m3[t].loc[fut, ["open", "high", "low", "close"]] *= np.exp(np.random.default_rng(85807).normal(0, 1, (int(fut.sum()), 4)))
        for hh, mm, pr in ((18, 50, 1e4), (19, 0, 1e4), (23, 40, 1e-2), (9, 50, 1e4)):      # бары вне основной сессии (> 18:40, до 10:00) раньше cut
            m2[t] = H.add_bar(m2[t], d_ev, hh, mm, pr)
    ch = W.prepare(CUT_MID, H.FakeSrc(m3))
    assert ch["E"].tobytes() == part["E"].tobytes() and ch["L"].tobytes() == part["L"].tobytes(), "бары после cut меняют E, L"
    assert ch["bars_sha"] == part["bars_sha"], "бары после cut (18:40) попали в sha входов"
    ev = W.prepare(CUT_MID, H.FakeSrc(m2))
    assert ev["E"].tobytes() == part["E"].tobytes() and ev["L"].tobytes() == part["L"].tobytes(), "вечерние бары (> 18:40) или до 10:00 меняют E, L дня"


def a_prepare_sber(W):
    m = market()
    base = W.prepare(CUT_FULL, H.FakeSrc(m))
    m2 = dict(m)
    m2["SBER"] = m["SBER"].assign(close=lambda d: d["close"] * 1.0, open=lambda d: d["open"])
    m2["SBER"].loc[:, ["high", "low"]] = m["SBER"][["high", "low"]].to_numpy() * 1.001      # цены SBER (не календарь) — не входят в E, L
    ch = W.prepare(CUT_FULL, H.FakeSrc(m2))
    assert ch["E"].tobytes() == base["E"].tobytes() and ch["L"].tobytes() == base["L"].tobytes(), "SBER входит в E, L"
    assert ch["bars_sha"] != base["bars_sha"], "sha входов не видит бары SBER"


def a_bars_sha(W):
    base = W.prepare(CUT_FULL, H.FakeSrc(market()))["bars_sha"]
    for t in ("IMOEX",) + H.pap()[::5]:
        m2 = dict(market())
        m2[t] = m2[t].copy()
        m2[t].loc[7, "close"] *= 1.0001
        sh = W.prepare(CUT_FULL, H.FakeSrc(m2))["bars_sha"]
        if t != "IMOEX":
            assert sh != base, "sha входов не видит бумагу %s" % t


def _feats():
    E, L, days, _ = EL()
    p = dict(days=days, E=E, L=L, bars_sha="b" * 64)
    return W0.features(p), p


W0 = WD


def a_store(W, mp, tmp):
    st, p = _feats()
    mp.setattr(W, "build_cut", lambda cut=None: (st, p))
    base = W.store_sha(st)
    for k in W.ARR:
        st2 = dict(st)
        v = np.array(st[k], copy=True)
        j = int(np.flatnonzero(np.isfinite(v.astype(float)))[-1]) if v.dtype.kind == "f" else len(v) - 1
        v.flat[j] = (v.flat[j] + 1) if v.dtype.kind in "iuf" else v.flat[j] + np.timedelta64(1, "D")
        st2[k] = v
        assert W.store_sha(st2) != base, "sha склада не видит массив %s" % k
    f = tmp / "s" / "wbr_store.npz"
    W.write(f)
    assert f.exists() and not any(".tmp" in x.name for x in f.parent.iterdir()), "запись не атомарна / временный файл остался"
    first = f.read_bytes()
    H.expect_refuse(lambda: W.write(f), "перезапись склада")
    assert f.read_bytes() == first, "файл склада изменён при отказе"
    ld = W.load(f)
    assert W.store_sha(ld) == W.store_sha(st) == ld["meta"]["store_sha256"] and ld["meta"]["v"] == "wbr-1" and ld["meta"]["tag"] == 84899, "load ≠ записанному"
    z = dict(np.load(f, allow_pickle=False))
    z["xb"] = z["xb"].copy()
    z["xb"][int(np.flatnonzero(np.isfinite(z["xb"]))[0])] += 1.0
    bad = tmp / "s" / "bad.npz"
    np.savez(bad, **z)
    H.expect_refuse(lambda: W.load(bad), "load с подменённым массивом")
    import json
    for key, val in (("code_sha256", "0" * 64), ("v", "wbr-0"), ("tag", 1)):
        z2 = dict(np.load(f, allow_pickle=False))
        md = json.loads(str(z2["meta"]))
        md[key] = val
        z2["meta"] = np.array(json.dumps(md))
        g = tmp / "s" / ("m_%s.npz" % key)
        np.savez(g, **z2)
        H.expect_refuse(lambda g=g: W.load(g), "load с чужим %s" % key)


def a_get(W, mp, tmp):
    st, p = _feats()
    mp.setattr(W, "build_cut", lambda cut=None: (st, p))
    mp.setattr(W, "OUT", tmp / "out" / "s.npz")
    mp.setattr(W, "SCR", tmp / "scr" / "s.npz")
    g = W.get()
    assert g["path"] == "память" and W.store_sha(g) == W.store_sha(st), "нет файлов — сборка в памяти тем же кодом"
    W.write(W.SCR)
    assert W.get()["path"] == str(W.SCR), "склад scratchpad не прочитан"
    z = dict(np.load(W.SCR, allow_pickle=False))
    z["w"] = z["w"] + 0.0
    z["w"][3] += 1.0
    np.savez(W.SCR.with_name("t.npz"), **z)
    W.SCR.with_name("t.npz").replace(W.SCR)
    assert W.get()["path"] == "память", "устаревший склад scratchpad не пропущен"
    W.write(W.OUT)
    assert W.get()["path"] == str(W.OUT), "OUT (после регистрации) не имеет приоритета"


def a_cli(W, tmp):
    f = getattr(W, "__file_copy__", None) or H.S18 / "wbr_data.py"
    import os
    r = subprocess.run([sys.executable, "-W", "ignore", str(f), "--bogus"], capture_output=True, text=True, cwd=H.ROOT, env=dict(os.environ, PYTHONPATH=str(H.ROOT)), timeout=300)
    assert r.returncode != 0 and "укажите" in r.stderr, "CLI без __main__ / без отказа: rc %d" % r.returncode


HON = [a_pap, a_consts, a_ends_known, a_breadth_known, a_amp_oracle, a_amp_pit, a_ols_oracle, a_ols_pit, a_donors, a_late_perm, a_features_oracle, a_features_late_own,
       a_prepare_oracle, a_prepare_pit, a_prepare_sber, a_bars_sha]
EFF_H = [a_store, a_get]

A_ROW = "        i = np.arange(max(0, s - WIN), s)\n"
MON = {
    "BRd-m01_amp_okno_s": ([("w = a[max(0, s - WIN): s]", "w = a[max(0, s - WIN): s + 1]")], (a_amp_pit, a_amp_oracle, a_features_oracle)),
    "BRd-m02_ols_okno_s": ([(A_ROW + "        i = i[ok[i]]", "        i = np.arange(max(0, s - WIN), s + 1)\n        i = i[ok[i]]")], (a_ols_pit, a_ols_oracle, a_features_oracle)),
    "BRd-m03_donor_iz_budushchego": ([(A_ROW + "        i = i[np.isfinite(aE[i])]", "        i = np.arange(max(0, s - 125), min(len(fE), s + 126))\n        i = i[np.isfinite(aE[i])]")], (a_donors, a_features_oracle)),
    "BRd-m04_donor_znak_snyat": ([("c = i[(sg[i] == sg[s]) & (np.searchsorted", "c = i[(np.searchsorted")], (a_donors, a_features_oracle)),
    "BRd-m05_donor_tercil_snyat": ([('c = i[(sg[i] == sg[s]) & (np.searchsorted(q, aE[i], side="right") == np.searchsorted(q, aE[s], side="right"))]', "c = i[(sg[i] == sg[s])]")],
                                   (a_donors, a_features_oracle)),
    "BRd-m06_donor_seed_ot_s": ([("default_rng([TAG, days[s].toordinal()])", "default_rng([TAG, s])")], (a_donors, a_features_oracle)),
    "BRd-m07_donor_bez_porogа_120": ([("        if len(i) < MIN_WIN:\n            continue\n        q =", "        q =")], (a_donors, a_features_oracle)),
    "BRd-m08_pozdnie_uchastki_po_otdelnosti": ([("    return np.where((dn >= 0)[:, None], L[np.maximum(dn, 0)], np.nan)",
                                                 "    r = np.random.default_rng(1)\n    return np.where((dn >= 0)[:, None], np.column_stack([L[np.maximum(r.permutation(dn), 0), j] for j in range(L.shape[1])]), np.nan)")],
                                                (a_late_perm, a_features_oracle)),
    "BRd-m09_bez_perestanovki": ([("    return np.where((dn >= 0)[:, None], L[np.maximum(dn, 0)], np.nan)", "    return L.copy()")], (a_late_perm, a_features_late_own, a_features_oracle)),
    "BRd-m10_rannij_uchastok_ot_donora": ([("n_p, _, _, bp, wp = breadth(E, E + late_perm(L, dn))",
                                             "Ed = np.where((dn >= 0)[:, None], E[np.maximum(dn, 0)], np.nan)\n    n_p, _, _, bp, wp = breadth(Ed, Ed + late_perm(L, dn))")], (a_features_oracle,)),
    "BRd-m11_pick_konstanta_nol": ([("        out = np.where(np.isfinite(out), out, A[:, c])\n    return out", "        out = np.where(np.isfinite(out), out, A[:, c])\n    return np.where(np.isfinite(out), out, 0.0)")], (a_ends_known, a_prepare_oracle)),
    "BRd-m12_okno_rannego_14_ffill": ([("(17, 16, 15)", "(17, 16, 15, 14)")], (a_consts, a_ends_known, a_prepare_oracle)),
    "BRd-m13_okno_zakrytiya_uzhe": ([("(52, 51, 50)", "(52, 51)")], (a_consts, a_ends_known, a_prepare_oracle)),
    "BRd-m14_pervyj_vmesto_poslednego": ([("(17, 16, 15)", "(15, 16, 17)")], (a_consts, a_ends_known, a_prepare_oracle)),
    "BRd-m15_okno_nachala_uzhe": ([("(0, 1, 2)", "(0, 1)")], (a_consts, a_ends_known, a_prepare_oracle)),
    "BRd-m16_SBER_sredi_16": ([("PAP = tuple(CD.POOL)", 'PAP = tuple(CD.POOL) + ("SBER",)')], (a_pap, a_prepare_oracle)),
    "BRd-m17_znak_nol_podderzhka": ([("b = np.where(good & (S[:, 0] != 0), (ok", "b = np.where(good, (ok")], (a_breadth_known, a_features_oracle)),
    "BRd-m18_b_bez_uderzhaniya": ([("(ok & (np.sign(E) == S) & (np.sign(F) == S)).sum(1)", "(ok & (np.sign(E) == S)).sum(1)")], (a_breadth_known, a_features_oracle)),
    "BRd-m19_w_po_znaku_rannego": ([("(ok & (np.sign(F) == SD)).sum(1)", "(ok & (np.sign(F) == S)).sum(1)")], (a_breadth_known, a_features_oracle)),
    "BRd-m20_MIN_PAP_5": ([("MIN_PAP, WIN, MIN_WIN, ACAP = 8, 250, 120, 6.0", "MIN_PAP, WIN, MIN_WIN, ACAP = 5, 250, 120, 6.0")], (a_consts, a_breadth_known)),
    "BRd-m21_WIN_200": ([("MIN_PAP, WIN, MIN_WIN, ACAP = 8, 250, 120, 6.0", "MIN_PAP, WIN, MIN_WIN, ACAP = 8, 200, 120, 6.0")], (a_consts, a_amp_oracle, a_features_oracle)),
    "BRd-m22_MIN_WIN_60": ([("MIN_PAP, WIN, MIN_WIN, ACAP = 8, 250, 120, 6.0", "MIN_PAP, WIN, MIN_WIN, ACAP = 8, 250, 60, 6.0")], (a_consts, a_amp_oracle, a_features_oracle)),
    "BRd-m23_ACAP_100": ([("MIN_PAP, WIN, MIN_WIN, ACAP = 8, 250, 120, 6.0", "MIN_PAP, WIN, MIN_WIN, ACAP = 8, 250, 120, 100.0")], (a_consts, a_amp_oracle)),
    "BRd-m24_polnaya_bez_pozdnej": ([("breadth(E, E + L)", "breadth(E, L)")], (a_features_oracle,)),
    "BRd-m25_znak_xb": ([("xb=b - bh", "xb=bh - b")], (a_features_oracle,)),
    "BRd-m26_xp_bez_ozhidaniya_perestavlennogo": ([("xp=bp - bph", "xp=bp - bh")], (a_features_oracle,)),
    "BRd-m27_bph_po_w_vmesto_wp": ([("np.column_stack([np.ones(len(bp)), aE, wp])", "np.column_stack([np.ones(len(bp)), aE, w])")], (a_features_oracle,)),
    "BRd-m28_cut_ne_dlya_baryh_bumag": ([("        b = src.bars(t, cut)", "        b = src.bars(t, WD_LAST)")], (a_prepare_pit,)),
    "BRd-m29_cut_ne_dlya_kalendarya": ([('    sb = src.bars("SBER", cut)', '    sb = src.bars("SBER", WD_LAST)')], (a_prepare_pit, a_prepare_oracle)),
    "BRd-m30_bars_sha_bez_bumag": ([("        h.update(RR.bars_sha(b).encode())\n", "")], (a_bars_sha,)),
    "BRd-m31_e_l_perepleteny": ([("    return cE - o, cD - cE", "    return cD - o, cD - cE")], (a_ends_known, a_prepare_oracle)),
}
STORE = {
    "BRd-m41_store_sha_bez_klyucha": ([("    for k in ARR:\n        h.update", "    for k in ARR[:-1]:\n        h.update")], a_store),
    "BRd-m42_load_bez_sverki_sha": ([('if store_sha(st) != md.get("store_sha256"):', "if False:")], a_store),
    "BRd-m43_load_bez_sverki_koda": ([('md.get("code_sha256") != code_sha() or ', "False and ")], a_store),
    "BRd-m44_write_perezapisyvaet": ([("    if path.exists():\n        raise SystemExit(\"%s существует", "    if False:\n        raise SystemExit(\"%s существует")], a_store),
    "BRd-m45_write_ne_atomarno": ([("    path.with_name(path.stem + \".tmp.npz\").replace(path)\n", "")], a_store),
    "BRd-m46_get_porogh_OUT": ([("    if OUT.exists():\n        return load(OUT)\n", "")], a_get),
    "BRd-m47_get_ustarevshij_scr": ([("        try:\n            return load(SCR)\n        except SystemExit as e:\n            print(\"wbr_store: %s — сборка в памяти\" % e)\n", "        return load(SCR)\n")], a_get),
}


@pytest.mark.parametrize("c", HON, ids=lambda f: f.__name__)
def test_honest_data(c):
    c(WD)


@pytest.mark.parametrize("c", EFF_H, ids=lambda f: f.__name__)
def test_honest_store(tmp_path, monkeypatch, c):
    c(WD, monkeypatch, tmp_path)


def test_control_copy_clean(tmp_path):
    W = H.mutant(tmp_path, "wbr_data", [], "ctl")
    W.WD_LAST = pd.Timestamp("2026-11-10")
    for c in HON:
        c(W)


@pytest.mark.parametrize("k", list(MON), ids=list(MON))
def test_data_mutant_caught(tmp_path, k):
    pairs, checks = MON[k]
    W = H.mutant(tmp_path, "wbr_data", pairs)
    W.WD_LAST = pd.Timestamp("2026-11-10")
    hit = []
    for c in checks:
        try:
            c(W)
        except CAUGHT as e:
            hit.append("%s: %s" % (c.__name__, str(e)[:60]))
        except (IndexError, ValueError, TypeError, ZeroDivisionError, FloatingPointError) as e:      # мутант ломает код: отличим от честного (там исключения нет)
            hit.append("%s: ИСКЛЮЧЕНИЕ %r" % (c.__name__, e))
    print("ПОЙМАН %d из %d: %s" % (len(hit), len(checks), hit))
    assert hit, "мутант %s не пойман" % k


@pytest.mark.parametrize("k", list(STORE), ids=list(STORE))
def test_store_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = STORE[k]
    W = H.mutant(tmp_path, "wbr_data", pairs)
    with pytest.raises(CAUGHT):
        check(W, monkeypatch, tmp_path)


@pytest.mark.skipif(not WD.SCR.exists(), reason="склад scratchpad автора не собран")
def test_real_scratch_store_invariants():
    """Реальный склад (scratchpad автора, только чтение; бары не читаются): sha массивов = зафиксированному; доли ∈ [0; 1]; донор ∈ [s − 250, s − 1], знак f_E совпадает; x = доля − ожидание;
    маска на днях d rck — 1 день (2024-11-07)."""
    from models_v2.s18 import wbr_walk as BWm
    from models_v2.s18 import wf_data as WFD
    try:
        st = WD.load(WD.SCR)
    except SystemExit as e:      # устарел относительно кода — не ошибка тестировщика
        pytest.skip("склад scratchpad устарел: %s" % e)
    assert WD.store_sha(st) == BWm.STORE_SHA, "sha массивов реального склада ≠ STORE_SHA"
    for k in ("b", "w", "bp", "wp"):
        v = st[k][np.isfinite(st[k])]
        assert ((v >= 0) & (v <= 1)).all(), "%s вне [0; 1]" % k
    dn, s = st["dn"], np.arange(len(st["dn"]))
    h = dn >= 0
    assert (dn[h] < s[h]).all() and (dn[h] >= s[h] - 250).all() and (np.sign(st["fE"])[dn[h]] == np.sign(st["fE"])[h]).all(), "реальные доноры: окно / знак"
    for x, a, hh in (("xb", "b", "bh"), ("xp", "bp", "bph"), ("xw", "w", "wh")):
        assert np.nanmax(np.abs(st[x] - (st[a] - st[hh]))) <= 1e-12, "%s ≠ доля − ожидание" % x
    d = pd.read_parquet(WFD.RCK, columns=["d"])["d"]
    pos = st["dates"].get_indexer(pd.DatetimeIndex(d))
    assert (pos >= 0).all(), "день d пары вне склада"
    bad = ~np.isfinite(np.column_stack([st["xb"], st["xp"], st["xw"]])[pos]).all(1)
    assert bad.sum() == 1 and str(pd.Timestamp(d[bad].iloc[0]).date()) == "2024-11-07", "маска на D_M ≠ 1 дню (2024-11-07)"
    assert (st["n"][pos].min() >= 0) and np.median(st["n"][pos]) == 16, "n бумаг: медиана 16"


def test_cli_honest_and_mutant(tmp_path):
    a_cli(WD, tmp_path)
    W = H.mutant(tmp_path, "wbr_data", [('if __name__ == "__main__":', "if False:")])
    with pytest.raises(AssertionError):
        a_cli(W, tmp_path)
