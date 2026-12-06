"""K23, G2–G3: базы `ostatok_beta_gruppy` (β r бумаги на g — среднюю r остальных бумаг группы) и `ostatok_dva` (β на пару (r индекса, g)). Известный ответ —
независимая формула numpy (`np.linalg.lstsq` на окне t−w…t−1, циклами), не код правил; сигналы S1/S2 на этих x; вырожденное окно; мутанты «β включает бар t»,
«корзина включает саму бумагу», «в ostatok_dva забыт второй фактор». Контракт — `KARTOCHKA_11.md`. Синтетика, сети нет."""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.pravila import novye_bazy, signaly
from test_kontr_pr_k21_baza import dohod, ist_iz, kadry, pr, ryad_cen, z_ruchnoj

W = 60


@pytest.fixture
def papka(tmp_path, monkeypatch):
    (tmp_path / "tg.csv").write_text("ticker,gruppa\nA,g1\nB,g1\nC,g1\nD,g2\nE,g3\nF,g3\n", encoding="utf-8")
    monkeypatch.setattr(novye_bazy, "PAPKA", tmp_path)


def mir(n=170, bez=()):
    """Бумаги A, B, C (группа g1), индекс; bez — {тикер: номера баров, которых нет}."""
    cs = {t: ryad_cen(10 + i, n, 0.012) for i, t in enumerate("ABC")}
    ci = ryad_cen(99, n, 0.008, 1000.0)
    bary = {t: kadry(c) for t, c in cs.items()}
    for t, ks in dict(bez).items():
        bary[t] = bary[t].drop(index=list(ks)).reset_index(drop=True)
    return bary, kadry(ci), cs, ci


def g_ruchnoj(bary, sosedi, kuda):
    """g_t по датам бумаги `kuda`: среднее r_t соседей, у которых бар t есть (r — по предыдущему бару самого соседа)."""
    r = {t: pd.Series(np.r_[np.nan, np.diff(np.log(bary[t]["close"].values))], index=pd.DatetimeIndex(bary[t]["datetime"])) for t in sosedi}
    g = np.full(len(kuda), np.nan)
    for i, dt in enumerate(pd.DatetimeIndex(kuda["datetime"])):
        v = [r[t].get(dt, np.nan) for t in sosedi]
        v = [q for q in v if not np.isnan(q)]
        g[i] = sum(v) / len(v) if v else np.nan
    return g


def x_ruchnoj(r, regs, w):
    """e_t = r_t − Σ β_k·reg_k,t, β — МНК со свободным членом (`lstsq`) по барам t−w…t−1; нужны все w троек и бар t; x — накопленная сумма e (NaN, где e нет)."""
    e = np.full(len(r), np.nan)
    for t in range(w + 1, len(r)):
        A = np.column_stack([np.ones(w)] + [q[t - w:t] for q in regs])
        if np.isnan(A).any() or np.isnan(r[t - w:t]).any() or np.isnan([q[t] for q in regs]).any() or np.isnan(r[t]):
            continue
        b = np.linalg.lstsq(A, r[t - w:t], rcond=None)[0]
        e[t] = r[t] - sum(bk * q[t] for bk, q in zip(b[1:], regs))
    x = np.full(len(r), np.nan)
    ok = ~np.isnan(e)
    x[ok] = np.cumsum(e[ok])
    return x


def ozhidanie(baza, bary, ci_df, w=W):
    r = dohod(bary["A"]["close"].values)
    g = g_ruchnoj(bary, ["B", "C"], bary["A"])
    if baza == "ostatok_beta_gruppy":
        return x_ruchnoj(r, [g], w)
    ri = np.full(len(r), np.nan)
    ri[1:] = np.diff(np.log(ci_df["close"].values))
    return x_ruchnoj(r, [ri, g], w)


def schet(baza, bary, ci_df, w=W):
    ist = ist_iz(bary, ci_df)
    return novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", "A"), "A", pr(baza, vhod={"gruppy": "tg", "beta_okno": w}))


BAZY = ["ostatok_beta_gruppy", "ostatok_dva"]


# --- G2 / G3: известный ответ ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("baza", BAZY)
@pytest.mark.parametrize("bez", [(), ((("B", (50, 51)),)), ((("C", (100,)),))])
def test_znanyj_otvet_x(papka, baza, bez):
    bary, ci_df, _, _ = mir(bez=bez)
    ozh = ozhidanie(baza, bary, ci_df)
    x = schet(baza, bary, ci_df)
    assert np.isfinite(ozh).sum() > 60 and np.isnan(ozh[:W + 1]).all()
    assert np.allclose(x, ozh, rtol=1e-8, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize("baza", BAZY)
def test_znanyj_otvet_signaly_s1_s2(papka, baza):
    bary, ci_df, _, _ = mir()
    ist = ist_iz(bary, ci_df)
    ozh = ozhidanie(baza, bary, ci_df)
    vh = {"gruppy": "tg", "beta_okno": W}
    n = signaly.gotovit(ist, "A", "S1", pr(baza, "S1", vhod=vh))
    zr = z_ruchnoj(ozh, 10)
    assert np.allclose(n.zz, zr, rtol=1e-7, atol=1e-8, equal_nan=True)
    assert np.array_equal(n.sig, np.where(zr < -1.0, 1, np.where(zr > 1.0, -1, 0)).astype(np.int8)) and (n.sig != 0).sum() > 8
    s2 = signaly.gotovit(ist, "A", "S2", pr(baza, "S2", vhod=vh))
    m = np.array([np.nan] * 9 + [ozh[t - 9:t + 1].mean() for t in range(9, len(ozh))])
    sd = np.array([np.nan] * 9 + [max(ozh[t - 9:t + 1].std(ddof=1), 1e-12) for t in range(9, len(ozh))])
    with np.errstate(invalid="ignore"):
        ozh2 = np.where(ozh <= m - sd, 1, np.where(ozh >= m + sd, -1, 0))
    assert np.array_equal(s2.sig, ozh2.astype(np.int8)) and (s2.sig != 0).any()


def test_beta_gruppy_s_vse_znanyj_otvet():
    """`vse`: g = среднее r остальных 16 бумаг; β — МНК r SBER на g."""
    bum = list(novye_bazy.gruppirovka("vse"))
    n = 150
    bary = {t: kadry(ryad_cen(30 + i, n, 0.012)) for i, t in enumerate(bum)}
    ist = ist_iz(bary, kadry(ryad_cen(99, n, 0.008, 1000.0)))
    x = novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", "SBER"), "SBER", pr("ostatok_beta_gruppy", vhod={"gruppy": "vse", "beta_okno": W}))
    r = dohod(bary["SBER"]["close"].values)
    g = g_ruchnoj(bary, [t for t in bum if t != "SBER"], bary["SBER"])
    assert np.allclose(x, x_ruchnoj(r, [g], W), rtol=1e-8, atol=1e-10, equal_nan=True) and np.isfinite(x[W + 1:]).all()


def test_tochnyj_ostatok_dva_posle_shoka_i_beta_ne_vidit_bar_t(papka):
    """r_A = 1,5·r_инд − 0,7·g на всех барах, кроме T: там +0,05. β по барам до T = (1,5; −0,7), e_T = 0,05; без второго фактора остаток иной."""
    n, T = 150, 120
    bary, ci_df, cs, ci = mir(n)
    ri = dohod(ci)
    g = g_ruchnoj(bary, ["B", "C"], bary["A"])
    r = 1.5 * ri - 0.7 * g
    r[T] += 0.05
    r[0] = 0.0
    bary["A"] = kadry(100.0 * np.exp(np.cumsum(r)))
    x = schet("ostatok_dva", bary, ci_df)
    assert x[T] - x[T - 1] == pytest.approx(0.05, abs=1e-9) and x[T - 1] - x[T - 2] == pytest.approx(0.0, abs=1e-9)
    x1 = novye_bazy.x_baza(ist_iz(bary, ci_df), ist_iz(bary, ci_df).ryad("1d", "osnovnaya", "A"), "A", pr("ostatok_beta", vhod={"beta_okno": W}))
    assert abs((x1[T - 1] - x1[T - 2])) > 1e-4


def test_beta2_ravna_lstsq_na_sluchajnyh_oknah():
    rng = np.random.default_rng(5)
    a, b = rng.normal(0, 0.01, 200), rng.normal(0, 0.01, 200)
    y = 0.3 + 1.2 * a - 0.5 * b + rng.normal(0, 0.005, 200)
    ba, bb = novye_bazy.beta2(y, a, b, 50)
    for t in (51, 90, 199):
        k = np.linalg.lstsq(np.column_stack([np.ones(50), a[t - 50:t], b[t - 50:t]]), y[t - 50:t], rcond=None)[0]
        assert ba[t] == pytest.approx(k[1], rel=1e-7) and bb[t] == pytest.approx(k[2], rel=1e-7)
    assert np.isnan(ba[:50]).all() and np.isnan(bb[:50]).all()


# --- вырожденное окно -------------------------------------------------------------------------------------------------------------------

def test_dva_vyrozhdennoe_okno_beta_ne_opredeleny_signala_net(papka):
    """На барах 1…79 r_B = r_C = 2·r_инд → g = 2·r_инд (коллинеарны). Окна, целиком лежащие в этом отрезке (бары t ≤ 80), вырождены: x нет, сигнала нет."""
    n = 170
    bary, ci_df, cs, ci = mir(n)
    ri = dohod(ci)
    for t in "BC":
        r = dohod(cs[t])
        r[1:80] = 2 * ri[1:80]
        r[0] = 0.0
        bary[t] = kadry(100.0 * np.exp(np.cumsum(r)))
    ist = ist_iz(bary, ci_df)
    p = pr("ostatok_dva", vhod={"gruppy": "tg", "beta_okno": W})
    x = novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", "A"), "A", p)
    assert np.isnan(x[:81]).all() and np.isfinite(x[81:]).all()
    assert not signaly.gotovit(ist, "A", "S1", p).sig[:90].any()
    b = novye_bazy.beta2(dohod(cs["A"]), ri, g_ruchnoj(bary, ["B", "C"], bary["A"]), W)
    assert np.isnan(b[0][:81]).all() and np.isnan(b[1][:81]).all() and np.isfinite(b[0][81:]).all()


def test_dva_postoyannaya_gruppa_vyrozhdena(papka):
    """r_B = r_C = 0 → g ≡ 0, дисперсия второго фактора нулевая: β не определены, x нет нигде."""
    bary, ci_df, _, _ = mir()
    for t in "BC":
        bary[t] = kadry(np.full(170, 50.0))
    assert np.isnan(schet("ostatok_dva", bary, ci_df)).all()


# --- мутанты --------------------------------------------------------------------------------------------------------------------------

def _ravno(baza):
    bary, ci_df, _, _ = mir()
    return np.allclose(schet(baza, bary, ci_df), ozhidanie(baza, bary, ci_df), rtol=1e-8, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize("baza", BAZY)
def test_mutant_beta_vklyuchaet_bar_t_pojman(papka, monkeypatch, baza):
    assert _ravno(baza)
    ish, ish2 = novye_bazy.beta, novye_bazy.beta2
    monkeypatch.setattr(novye_bazy, "beta", lambda r, ri, w: np.r_[ish(r, ri, w)[1:], np.nan])
    monkeypatch.setattr(novye_bazy, "beta2", lambda y, a, b, w: tuple(np.r_[q[1:], np.nan] for q in ish2(y, a, b, w)))
    assert not _ravno(baza)


@pytest.mark.parametrize("baza", BAZY)
def test_mutant_korzina_vklyuchaet_samu_bumagu_pojman(papka, monkeypatch, baza):
    assert _ravno(baza)
    ish = novye_bazy.sosedi
    monkeypatch.setattr(novye_bazy, "sosedi", lambda imya, t: [t] + ish(imya, t))
    assert not _ravno(baza)


def test_mutant_v_dva_zabyt_vtoroj_faktor_pojman(papka, monkeypatch):
    assert _ravno("ostatok_dva")
    monkeypatch.setattr(novye_bazy, "beta2", lambda y, a, b, w: (novye_bazy.beta(y, a, w), np.zeros(len(y))))        # g не вычитается
    assert not _ravno("ostatok_dva")


def test_dva_ne_ravno_ni_odnofaktornym(papka):
    bary, ci_df, _, _ = mir()
    d, g = schet("ostatok_dva", bary, ci_df), schet("ostatok_beta_gruppy", bary, ci_df)
    ist = ist_iz(bary, ci_df)
    i = novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", "A"), "A", pr("ostatok_beta", vhod={"beta_okno": W}))
    assert not np.allclose(d[-1], g[-1]) and not np.allclose(d[-1], i[-1]) and not np.allclose(g[-1], i[-1])


def test_net_sosedej_net_signala(papka):
    """D — единственная в своей группе: корзины нет — x и сигнала нет у обеих баз."""
    n = 170
    bary = {t: kadry(ryad_cen(10 + i, n, 0.012)) for i, t in enumerate("ABCD")}
    ist = ist_iz(bary, kadry(ryad_cen(99, n, 0.008, 1000.0)))
    for baza in BAZY:
        s = signaly.gotovit(ist, "D", "S1", pr(baza, vhod={"gruppy": "tg", "beta_okno": W}))
        assert not s.sig.any() and np.isnan(s.zz).all()
