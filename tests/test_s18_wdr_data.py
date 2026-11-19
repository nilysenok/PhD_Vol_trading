"""W15-DR, тестировщик: склад `wdr_data` на синтетических барах (независимые оракулы на чистом Python) и мутанты (копии в tmp_path).
Проверки `a_*(W)` берут модуль W (честный или мутантная копия) и падают AssertionError / SystemExit. Seeds: 85130 бары, 85131 плоский день."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import s18_wdr_helpers as H
from models_v2.s18 import wdr_data as WDD

CAUGHT = H.CAUGHT
guard = H.guard      # сторож боевых артефактов (№ 204 г): до == после


def prep(W, days=5, seed=85130, flat=False):
    b = H.make_bars(days, seed, flat)
    return b, W.prepare(b, None)


def a_units(W):
    b, p = prep(W)
    for s, day in enumerate(H.day_slices(b)):
        o, r, a, bb = W.day_units(p, s)
        eo, er, ea, eb = H.ora_units(day)
        assert o[0] == 0.0, "o_1 != 0"
        for got, exp in ((o, eo), (r, er), (a, ea), (bb, eb)):
            assert len(got) == len(exp) == 52, "число баров сессии %d: %d" % (s, len(got))
            assert np.allclose(got, exp, rtol=0, atol=1e-13), "единицы баров сессии %d ≠ оракулу" % s


def a_known_answer(W):
    un = (np.array([0.0, 0.001, -0.002]), np.array([0.01, 0.02, -0.03]), np.array([0.012, 0.03, 0.004]), np.array([-0.001, 0.0, -0.035]))
    O, Hh, L, C = W.path(un, np.array([[0, 1, 2], [0, 2, 1]]))
    d = W.d_of(Hh, L)
    assert abs(d[0] - 20.25) < 1e-9 and abs(d[1] - 15.21) < 1e-9, "D по известному ответу %s ≠ (20.25, 15.21)" % d


def a_perm(W):
    for K in (2, 5, 52):
        i1 = W.perm_idx(pd.Timestamp("2019-03-04"), K, 40)
        assert i1.shape == (40, K) and (i1[:, 0] == 0).all(), "бар 1 не на месте"
        assert all(sorted(r[1:]) == list(range(1, K)) for r in i1), "не перестановка 1…K−1"
        assert np.array_equal(i1, W.perm_idx(pd.Timestamp("2019-03-04"), K, 40)), "поток не детерминирован"
    assert not np.array_equal(W.perm_idx(pd.Timestamp("2019-03-04"), 52, 5), W.perm_idx(pd.Timestamp("2019-03-05"), 52, 5)), "потоки двух дней совпали"


def a_consts(W):
    assert (W.TAG, W.R, W.VERSION) == (84199, 1000, "wdr-1"), "TAG / R / VERSION изменены"


def a_conserve(W):
    b, p = prep(W)
    for s, day in enumerate(H.day_slices(b)):
        un = W.day_units(p, s)
        idx = W.perm_idx(p["days"][s], 52)[:4]
        O, Hh, L, C = W.path(un, idx)
        for j in range(len(idx)):
            assert np.sort(un[1][idx[j]]).tobytes() == np.sort(un[1]).tobytes(), "набор r изменён"
            assert (np.maximum(O[j], C[j]) - Hh[j]).max() <= 1e-14 and (L[j] - np.minimum(O[j], C[j])).max() <= 1e-14, "экстремумы не едут с баром"
            eo, eh, el, ec = H.ora_path(un, idx[j])
            assert np.allclose([O[j], Hh[j], L[j], C[j]], [eo, eh, el, ec], atol=1e-13), "путь ≠ оракулу"
            rv = 1e4 * sum(float(x) ** 2 for x in np.diff(np.r_[0.0, C[j]]))
            assert abs(rv / H.ora_rv(day) - 1) < 1e-10, "RV перестановки ≠ RV"


def a_identity(W):
    b, p = prep(W)
    for s, day in enumerate(H.day_slices(b)):
        un = W.day_units(p, s)
        _, Hh, L, _ = W.path(un, np.arange(52)[None, :])
        assert abs(W.d_of(Hh, L)[0] / H.ora_d_prices(day) - 1) < 1e-10, "тождественная перестановка: D ≠ D по ценам"


def a_build(W):
    b, p = prep(W)
    st = W.build_prep(p)
    for s, day in enumerate(H.day_slices(b)):
        un = tuple(map(list, H.ora_units(day)))
        idx = W.perm_idx(p["days"][s], 52)
        dp = np.array([H.ora_d(*H.ora_path(un, row)[1:3]) for row in idx])
        D_ = H.ora_d_prices(day)
        rv = H.ora_rv(day)
        for k, e in (("D", D_), ("E", dp.mean()), ("se", dp.std(ddof=1) / np.sqrt(W.R)), ("rv", rv), ("u", (D_ - dp.mean()) / rv), ("dr", D_ / rv), ("er", dp.mean() / rv)):
            assert abs(st[k][s] / e - 1) < 1e-9 or abs(st[k][s] - e) < 1e-12, "%s сессии %d ≠ оракулу" % (k, s)
        assert abs(st["u"][s] - (st["dr"][s] - st["er"][s])) < 1e-12, "u ≠ dr − er"


def a_flat(W):
    b, p = prep(W, 2, 85131, True)
    st = W.build_prep(p)
    assert np.allclose(st["E"], st["D"], rtol=1e-12) and np.allclose(st["se"], 0, atol=1e-9) and np.allclose(st["u"], 0, atol=1e-9), "инвариантный день: E ≠ D"


def a_pit(W):
    b = H.make_bars(5)
    full = W.build_prep(W.prepare(b, None))
    cut = W.build_prep(W.prepare(b[b["begin"].dt.normalize() <= b["begin"].dt.normalize().unique()[2]], None))
    for k in ("rv", "K", "D", "E", "se", "u", "dr", "er"):
        assert np.asarray(cut[k])[:3].tobytes() == np.asarray(full[k])[:3].tobytes(), "%s: признак зависит от баров после cut" % k


def a_no_cross_day(W):
    b = H.make_bars(5)
    base = W.build_prep(W.prepare(b, None))
    c = b.copy()
    m = c["begin"].dt.normalize() == c["begin"].dt.normalize().unique()[1]
    for col in ("open", "high", "low", "close"):
        c.loc[m, col] = c.loc[m, col] * 1.1
    alt = W.build_prep(W.prepare(c, None))
    for k in ("D", "E", "u", "dr", "er"):
        for s in (0, 2, 3, 4):
            assert alt[k][s] == base[k][s] or abs(alt[k][s] / base[k][s] - 1) < 1e-12, "%s: сессия %d зависит от цен другого дня" % (k, s)


def _meta(W, st, **over):
    md = dict(v=W.VERSION, code_sha256=W.code_sha(), bars_sha256="x", tag=W.TAG, R=W.R, store_sha256=W.store_sha(st))
    md.update(over)
    return md


def _save(W, path, st, md, tamper=False):
    arr = {k: np.asarray(st[k]).copy() for k in W.ARR}
    if tamper:
        arr["D"][0] += 1.0
    np.savez(path, meta=np.array(json.dumps(md)), **arr)


def a_load(W, tmp):
    st = W.build_prep(W.prepare(H.make_bars(3), None))
    f = tmp / "ok.npz"
    _save(W, f, st, _meta(W, st))
    got = W.load(f)
    assert got["D"].tobytes() == st["D"].tobytes(), "load вернул другое"
    for name, md, tam in (("версия", _meta(W, st, v="wdr-0"), False), ("код", _meta(W, st, code_sha256="0" * 64), False), ("TAG", _meta(W, st, tag=1), False),
                          ("R", _meta(W, st, R=10), False), ("массивы", _meta(W, st), True)):
        g = tmp / ("bad_%s.npz" % name)
        _save(W, g, st, md, tam)
        H.expect_refuse(lambda: W.load(g), "load при чужом(ой) %s" % name)


def a_write_once(W, tmp, monkeypatch):
    b = H.make_bars(3)
    st = W.build_prep(W.prepare(b, None))
    monkeypatch.setattr(W, "build_cut", lambda cut=None: (st, b))
    f = tmp / "w" / "s.npz"
    W.write(f)
    assert f.exists() and not list(f.parent.glob("*.tmp.npz")), "склад не записан / остался временный файл"
    first = f.read_bytes()
    H.expect_refuse(lambda: W.write(f), "повторная запись")
    assert f.read_bytes() == first, "повторная запись изменила файл"


def a_get_stale_out(W, tmp, monkeypatch):
    st = W.build_prep(W.prepare(H.make_bars(3), None))
    f = tmp / "out.npz"
    _save(W, f, st, _meta(W, st, code_sha256="0" * 64))
    monkeypatch.setattr(W, "OUT", f)
    monkeypatch.setattr(W, "build_cut", lambda cut=None: (_ for _ in ()).throw(AssertionError("молчаливая пересборка при устаревшем OUT")))
    H.expect_refuse(W.get, "get() при устаревшем OUT")


R_ = "    return ref + o[idx], ref + a[idx], ref + b[idx], C"
PERM = "return np.hstack([np.zeros((n, 1), int), rest])"
ALL = {
    "TD-m01_ekstremumy_ne_perenesheny": ([(R_, "    return ref + o[idx], ref + a, ref + b, C")], (a_conserve, a_known_answer)),
    "TD-m02_r_ne_pereneseny": ([("r[idx[:, 1:]]", "np.tile(r[1:], (len(idx), 1))")], (a_conserve,)),
    "TD-m03_bar1_pereset": ([(PERM, "return np.random.default_rng([TAG, pd.Timestamp(day).toordinal()]).permuted(np.tile(np.arange(K), (n, 1)), axis=1)")], (a_perm, a_conserve)),
    "TD-m04_np_roll_opora": (["q = np.r_[lp[0, 0], lp[:-1, 3]]", "q = np.roll(lp[:, 3], 1)"], (a_units, a_build)),
    "TD-m05_D_po_close": ([('p["px"][a0:a1, 1].max() / p["px"][a0:a1, 2].min()', 'p["px"][a0:a1, 3].max() / p["px"][a0:a1, 3].min()')], (a_build,)),
    "TD-m06_perestanovka_s_povtorami": ([("rng.permuted(np.tile(np.arange(1, K), (n, 1)), axis=1) if K > 1", "rng.integers(1, max(K, 2), size=(n, K - 1)) if K > 1")], (a_perm, a_conserve)),
    "TD-m07_bar_sleduyushchego_dnya": ([('    a0, a1 = p["st"][s], p["st"][s + 1]\n    lp, r', '    a0, a1 = p["st"][s], p["st"][min(s + 2, len(p["st"]) - 1)]\n    lp, r')], (a_units, a_pit)),
    "TD-m08_u_po_srednemu_RV": ([("u=(Dd - E) / rv", "u=(Dd - E) / np.nanmean(rv)")], (a_build, a_pit)),
    "TD-m09_potok_odin_na_vse_dni": ([("[TAG, pd.Timestamp(day).toordinal()]", "[TAG, 0]")], (a_perm,)),
    "TD-m10_potok_bez_seed": ([("np.random.default_rng([TAG, pd.Timestamp(day).toordinal()])", "np.random.default_rng()")], (a_perm,)),
    "TD-m11_se_ddof0": ([("dp.std(ddof=1)", "dp.std(ddof=0)")], (a_build,)),
    "TD-m12_D_bez_kvadrata": ([("D.SCALE * (H.max(1) - L.min(1)) ** 2", "D.SCALE * (H.max(1) - L.min(1))")], (a_known_answer, a_identity)),
    "TD-m13_TAG": ([("84199, 1000", "84198, 1000")], (a_consts,)),
    "TD-m14_R": ([("84199, 1000", "84199, 500")], (a_consts,)),
    "TD-m15_perestanovka_ne_primenena": ([("_, H, L, _ = path(un, perm_idx(p[\"days\"][s], a1 - a0))", "_, H, L, _ = path(un, np.arange(a1 - a0)[None, :].repeat(R, 0))")], (a_build,)),
}
TMPCHK = {
    "TD-m16_load_bez_sha_massivov": ([('if store_sha(st) != md.get("store_sha256"):', "if False:")], a_load),
    "TD-m17_load_bez_sha_koda": ([('md.get("code_sha256") != code_sha()', "False")], a_load),
    "TD-m18_load_bez_versii": ([('md.get("v") != VERSION', "False")], a_load),
}
WCHK = {
    "TD-m19_write_perezapisyvaet": ([('    if path.exists():\n        raise SystemExit("%s существует', '    if False:\n        raise SystemExit("%s существует')], a_write_once),
    "TD-m20_get_molchalivyj_fallback": ([("    if OUT.exists():\n        return load(OUT)", "    if OUT.exists():\n        try:\n            return load(OUT)\n        except SystemExit:\n            pass")], a_get_stale_out),
}


@pytest.mark.parametrize("c", [a_units, a_known_answer, a_perm, a_consts, a_conserve, a_identity, a_build, a_flat, a_pit, a_no_cross_day], ids=lambda f: f.__name__)
def test_honest_data(c):
    c(WDD)


def test_honest_load_write_get(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a_load(WDD, tmp_path / "a")
    a_write_once(WDD, tmp_path / "b", monkeypatch)


def test_honest_get_stale(tmp_path, monkeypatch):
    a_get_stale_out(WDD, tmp_path, monkeypatch)


def test_control_copy_clean(tmp_path):
    W = H.mutant(tmp_path, "wdr_data", [], "ctl")
    for c in (a_units, a_known_answer, a_perm, a_consts, a_conserve, a_identity, a_build, a_flat, a_pit, a_no_cross_day):
        c(W)


@pytest.mark.parametrize("k", list(ALL), ids=list(ALL))
def test_data_mutant_caught(tmp_path, k):
    pairs, checks = ALL[k]
    pairs = [pairs] if isinstance(pairs[0], str) else pairs
    W = H.mutant(tmp_path, "wdr_data", pairs)
    hit = []
    for c in checks:
        try:
            c(W)
        except CAUGHT as e:
            hit.append("%s: %s" % (c.__name__, str(e)[:60]))
    print("ПОЙМАН %d из %d: %s" % (len(hit), len(checks), hit))
    assert hit, "мутант %s не пойман" % k


@pytest.mark.parametrize("k", list(TMPCHK) + list(WCHK), ids=list(TMPCHK) + list(WCHK))
def test_io_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = (TMPCHK | WCHK)[k]
    W = H.mutant(tmp_path, "wdr_data", pairs)
    d = tmp_path / "d"
    d.mkdir()
    with pytest.raises(CAUGHT):
        check(W, d, monkeypatch) if check in (a_write_once, a_get_stale_out) else check(W, d)


def test_scan_flags_roll_mutant(tmp_path):
    from models_v2.s18 import w1_guard as GU
    W = H.mutant(tmp_path, "wdr_data", [("q = np.r_[lp[0, 0], lp[:-1, 3]]", "q = np.roll(lp[:, 3], 1)")])
    assert any("roll" in b for b in GU.scan(W.__file_copy__, "DR")), "скан не видит np.roll"
    assert GU.team_scan("DR") == [], "скан честного кода непуст"
