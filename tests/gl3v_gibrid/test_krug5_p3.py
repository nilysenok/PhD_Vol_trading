"""Круг 5 (Z08, К08): правила Э+ — P3 (w ≥ 0 без Σw = 1) и P2с (свои веса по бумагам, стянутые к общим с долей 0,5): известные ответы, перебор (честная половина),
«веса не меняются при подмене rv со строк tp > d», мутации (а) в оценку входит строка tp > d, (б) P3 с условием Σw = 1."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_p as PP, pravila_p3 as P3, smes as S

COLS = list(PP.BAZA)


def sint_pul(n=300, nt=3, seed=0, rv_kind="dvojnoj", start_last=0):
    """nt бумаг × n дат; три ряда пула. 'dvojnoj': все ряды = a, rv = 2a (уровень 2 входит в веса); 'svoi': rv бумаги i = её ряд i (точный). Последняя бумага — с даты start_last."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2019-01-01", periods=n + 1)
    rows = []
    for i in range(nt):
        for j in range(start_last if i == nt - 1 else 0, n):
            a = 1e-4 * np.exp(rng.normal(0, 0.3, 3))
            r = dict(ticker=f"T{i}", date=cal[j], tp=cal[j + 1])
            r |= ({c: a[0] for c in COLS} | dict(rv=2 * a[0])) if rv_kind == "dvojnoj" else (dict(zip(COLS, a)) | dict(rv=a[i % 3]))
            rows.append(r)
    return pd.DataFrame(rows)


def tselevaya(w, X, rv, om):
    z = np.einsum("ij,j->i", X, w)  # не matmul: на macOS BLAS даёт ложные предупреждения
    return float(np.dot(om, rv / z + np.log(z)))


# ---- P3: известные ответы ---------------------------------------------------------------------------------------------------------------------
def test_p3_izvestnyj_otvet_uroven_vhodit_v_vesa_i_summa_ne_edinica():
    rng = np.random.default_rng(1)
    a = 1e-4 * np.exp(rng.normal(0, 0.3, (400, 1)))
    om = np.full(400, 1 / 400)
    assert P3.minimum_p3(a, 2 * a[:, 0], om) == pytest.approx([2.0], abs=1e-6)  # rv = 2f: единственный столбец получает вес 2
    assert PP.minimum_simpleksa_k(a, 2 * a[:, 0], om, False) == pytest.approx([1.0])  # с условием Σw = 1 — вес 1 (так P3 отличается от P2)
    X = 1e-4 * np.exp(rng.normal(0, 0.4, (400, 2)))
    w = P3.minimum_p3(X, 0.5 * X[:, 0] + 1.5 * X[:, 1], rng.dirichlet(np.ones(400)))
    assert w == pytest.approx([0.5, 1.5], abs=1e-5) and w.sum() != pytest.approx(1.0)  # точное сочетание с суммой 2


def test_p3_perebor_ne_huzhe_sluchajnyh_i_ne_huzhe_p2():
    """Честная половина: ни один из 4000 случайных w ≥ 0 и ни один сдвиг решения не даёт потерю ниже; решение не хуже решения P2 (Σw = 1 — частный случай)."""
    rng = np.random.default_rng(2)
    X = 1e-4 * np.exp(rng.normal(0, 0.4, (300, 4)))
    rv = 1.6e-4 * np.exp(rng.normal(0, 0.5, 300))
    om = rng.dirichlet(np.ones(300))
    w = P3.minimum_p3(X, rv, om)
    best = tselevaya(w, X, rv, om)
    cand = rng.lognormal(0, 1, (4000, 4)) * rng.uniform(0.1, 3, (4000, 1)) / 4
    assert min(tselevaya(c, X, rv, om) for c in cand) >= best - 1e-9
    for k in range(4):
        for d in (-0.02, 0.02):
            c = w.copy()
            c[k] = max(0.0, c[k] + d)
            assert tselevaya(c, X, rv, om) >= best - 1e-9
    assert best <= tselevaya(PP.minimum_simpleksa_k(X, rv, om, False), X, rv, om) + 1e-12 and (w >= 0).all()
    assert abs(w.sum() - 1) > 0.05  # уровень 1,6 из rv входит в сумму весов


# ---- P3 и Э+ на пуле --------------------------------------------------------------------------------------------------------------------------
def proverit_p3(pul):
    v = P3.vesa_p3(pul)
    pozdnie = [j for j in v if pul.R.nk[j] >= S.MIN_ISTORIYA]
    assert pozdnie
    for j in pozdnie:
        assert v[j].sum() == pytest.approx(2.0, abs=1e-6)
    f, ok = P3.prognoz_p3(pul, v), pul.R.nk[pul.R.m0[pul.R.dj]] >= S.MIN_ISTORIYA
    assert ok.any()
    np.testing.assert_allclose(f[ok], pul.rv[ok], rtol=1e-6)  # точный ряд с уровнем 2: прогноз P3 = rv


def test_p3_na_pule_dvojnoj_uroven_i_do_126_dat_p1():
    pul = PP.Pul(sint_pul(), COLS)
    proverit_p3(pul)
    v = P3.vesa_p3(pul)
    rano = [j for j in v if pul.R.nk[j] < S.MIN_ISTORIYA]
    assert rano and all(np.allclose(v[j], 1 / 3) for j in rano)
    f, early = P3.prognoz_p3(pul, v), pul.R.nk[pul.R.m0[pul.R.dj]] < S.MIN_ISTORIYA
    np.testing.assert_allclose(f[early], np.exp(pul.LX.mean(axis=1))[early])  # до 126 известных дат — P1


def test_mutaciya_b_p3_s_usloviem_summa_edinica_vidna(monkeypatch):
    pul = PP.Pul(sint_pul(), COLS)
    proverit_p3(pul)
    monkeypatch.setattr(P3, "minimum_p3", lambda X, rv, om: PP.minimum_simpleksa_k(X, rv, om, False))
    with pytest.raises(AssertionError):
        proverit_p3(pul)


# ---- P2с ---------------------------------------------------------------------------------------------------------------------------------------
def test_p2s_izvestnyj_otvet_pol_svoih_i_pol_obshchih_vesov():
    pul = PP.Pul(sint_pul(rv_kind="svoi"), COLS)
    R, v = pul.R, P3.vesa_p2s(pul)
    j0 = next(int(j) for j in pul.nach if R.nk[int(j)] >= S.MIN_ISTORIYA)
    wc = pul.ves_p2(j0, None, False)
    for i, (a, _) in enumerate(R.sl):
        p = np.arange(a, a + int(R.k[j0, i]))
        wi = PP.minimum_simpleksa_k(pul.X[p], pul.rv[p], np.full(len(p), 1.0 / len(p)), False)
        assert wi == pytest.approx(np.eye(3)[i], abs=1e-4)  # свой ряд бумаги точен — свои веса почти одиночные
        np.testing.assert_allclose(v[j0][i], 0.5 * wi + 0.5 * wc, atol=1e-12)
        assert v[j0][i].sum() == pytest.approx(1.0) and (v[j0][i] >= 0).all()
    assert not np.allclose(v[j0][0], v[j0][1])  # веса различаются по бумагам


def test_p2s_do_126_dat_ravnye_a_bumaga_bez_izvestnyh_strok_beret_obshchie():
    pul = PP.Pul(sint_pul(rv_kind="svoi", start_last=170), COLS)
    R, v = pul.R, P3.vesa_p2s(pul)
    assert all(np.allclose(v[int(j)], 1 / 3) for j in pul.nach if R.nk[int(j)] < S.MIN_ISTORIYA)
    j0 = next(int(j) for j in pul.nach if R.nk[int(j)] >= S.MIN_ISTORIYA and R.k[int(j), 2] == 0)  # третья бумага ещё не имеет известных строк
    np.testing.assert_allclose(v[j0][2], pul.ves_p2(j0, None, False), atol=1e-14)
    assert not np.allclose(v[j0][0], v[j0][2])


def test_p2s_prognoz_beret_vesa_svoej_bumagi_i_p1_do_126_dat():
    pul = PP.Pul(sint_pul(rv_kind="svoi"), COLS)
    v = P3.vesa_p2s(pul)
    f, R = P3.prognoz_p2s(pul, v), pul.R
    j = 250
    r = int(np.flatnonzero((R.dj == j) & (R.ti == 1))[0])
    j0 = int(R.m0[j])
    np.testing.assert_allclose(f[r], v[j0][1] @ pul.X[r], rtol=1e-14)
    early = R.nk[R.m0[R.dj]] < S.MIN_ISTORIYA
    np.testing.assert_allclose(f[early], np.exp(pul.LX.mean(axis=1))[early])


# ---- утечка: веса и прогнозы не зависят от rv со строк tp > d --------------------------------------------------------------------------------
def vesa_do(df, d, kind="dvojnoj"):
    """Веса P3 и P2с на датах пересмотра ≤ d при подмене всех rv со строк tp > d."""
    d = np.datetime64(pd.Timestamp(d))
    d2 = df.copy()
    d2.loc[d2["tp"].to_numpy("datetime64[ns]") > d, "rv"] *= 3.7
    out = []
    for x in (df, d2):
        pul = PP.Pul(x, COLS)
        j = int(np.searchsorted(pul.R.D, d, side="right")) - 1
        out.append((pul, j, P3.vesa_p3(pul), P3.vesa_p2s(pul)))
    (pa, j, a3, a2), (pb, _, b3, b2) = out
    razn = max([float(np.abs(a3[k] - b3[k]).max()) for k in a3 if k <= j] + [float(np.abs(a2[k] - b2[k]).max()) for k in a2 if k <= j])
    ok = pa.R.dj <= j
    fa, fb = P3.prognoz_p3(pa, a3), P3.prognoz_p3(pb, b3)
    ga, gb = P3.prognoz_p2s(pa, a2), P3.prognoz_p2s(pb, b2)
    return max(razn, float(np.abs(fa[ok] - fb[ok]).max()), float(np.abs(ga[ok] - gb[ok]).max()))


def test_vesa_p3_p2s_ne_zavisyat_ot_budushchih_rv_i_mutaciya_a_vidna(monkeypatch):
    df = sint_pul(n=300, rv_kind="svoi")
    cal = pd.bdate_range("2019-01-01", periods=301)
    for d in (cal[200], cal[260]):
        assert vesa_do(df, d) == 0.0
    with monkeypatch.context() as mp:  # (а) в оценку входят строки с tp до d + 30 дней
        mp.setattr(S, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right"))
        assert vesa_do(df, cal[260]) > 1e-9
