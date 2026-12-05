"""K16, поля `vhod.baza` и `dop.rezhim_vol_min`: известные ответы (ручной счёт, отдельно от кода), честность (порча будущих баров индекса не меняет
решений), мутант «индекс дня D виден внутри дня D», проверка допусков. Дивиденды — `test_kontr_pr_k16_div.py`."""
import json

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import indikatory as ik, signaly, variant

T = "X"
VYH = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5}


def kadry(close, n0="2020-01-01", h=None, l=None):
    c = np.asarray(close, float)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"datetime": pd.bdate_range(n0, periods=len(c)), "open": o,
                         "high": np.maximum(o, c) + 0.01 if h is None else h, "low": np.minimum(o, c) - 0.01 if l is None else l,
                         "close": c, "volume": 1000.0, "sessiya": "den"})


def istochnik(akciya, indeks):
    return signaly.Istochnik(lambda tf: {T: akciya}, lambda tf: indeks)


def pravila(sid="S1", **kw):
    s = {"vhod": {"okno": 5, "porog": 1.5, "baza": "otnositelno_indeksa"}, "vyhod": VYH, **kw}
    return getattr(variant.iz_slovarya({"id": "t", "S1": s, "S2": s}), sid)


# --- G1: vhod.baza -----------------------------------------------------------------------------------------------------------------

def stsenarij_x(sdvig=0.1, n=40, bar=25):
    """Бумага стоит на 100; индекс 1000, с бара `bar` — 1000·exp(sdvig): x = ln100 − ln I падает на sdvig (бумага отстала от индекса)."""
    akciya = np.full(n, 100.0)
    ind = np.where(np.arange(n) >= bar, 1000.0 * np.exp(sdvig), 1000.0)
    return kadry(akciya), kadry(ind)


def test_baza_znanyj_otvet_dlinnaya_pri_otstavanii():
    """Окно 5: на баре 25 четыре значения x равны, пятое ниже на 0,1: z = (−0,1 + 0,02)/√0,002 = −1,7889; на баре 26 z = −0,06/√0,003 = −1,0954."""
    a, i = stsenarij_x()
    n = signaly.gotovit(istochnik(a, i), T, "S1", pravila())
    assert n.zz[25] == pytest.approx((-0.1 + 0.02) / np.sqrt(0.002)) and n.zz[26] == pytest.approx(-0.06 / np.sqrt(0.003))
    assert list(np.flatnonzero(n.sig)) == [25] and n.sig[25] == 1                       # порог 1,5: только бар 25
    assert n.sila[25] == pytest.approx(abs(n.zz[25]))                                    # сила для отбора N — |z| ряда x
    assert not signaly.gotovit(istochnik(a, i), T, "S1", pravila(vhod={"okno": 5, "porog": 1.5, "baza": "cena"})).sig.any()   # по цене бумаги сигнала нет
    nv = signaly.gotovit(istochnik(a, i), T, "S1", pravila(vhod={"okno": 5, "porog": 1.5, "baza": "otnositelno_indeksa"}))
    assert nv.vyh[27] == False and nv.vyh[28] == True                                    # z(27) = −0,73, z(28) = −0,447 < 0,5 → выход «к средней» по x


def test_baza_znanyj_otvet_korotkaya_pri_operezhenii_i_dlinnye():
    a, i = stsenarij_x(sdvig=-0.1)                                                       # индекс упал → x вырос → бумага опередила индекс
    n = signaly.gotovit(istochnik(a, i), T, "S1", pravila())
    assert list(np.flatnonzero(n.sig)) == [25] and n.sig[25] == -1
    assert not signaly.gotovit(istochnik(a, i), T, "S1", pravila(napravleniya="dlinnye")).sig.any()


def test_baza_polosa_s2_i_granica():
    """S2: x <= m − k·σ, k = 1,78 (граница ниже |z| = 1,7889) — вход; k = 1,80 — нет."""
    a, i = stsenarij_x()
    for k, est in ((1.78, True), (1.80, False)):
        n = signaly.gotovit(istochnik(a, i), T, "S2", pravila("S2", vhod={"okno": 5, "porog": k, "baza": "otnositelno_indeksa"}))
        assert bool(n.sig[25]) is est


def test_baza_net_bara_indeksa_net_signala_i_vyhoda():
    """Нет бара индекса на дне 25: x[25] неизвестен — окна 25…29 пусты: на баре 25 сигнала нет, z — NaN, выход «к средней» (бар 29) не срабатывает."""
    a, i = stsenarij_x()
    i2 = i.drop(index=25).reset_index(drop=True)
    n = signaly.gotovit(istochnik(a, i2), T, "S1", pravila())
    assert n.sig[25] == 0 and np.isnan(n.zz[25:30]).all()
    assert not n.vyh[25:30].any()
    assert n.vyh[30] and np.isfinite(n.zz[30])                                            # после окна x известен снова: пять равных x → z ≈ 0 → выход
    assert signaly.gotovit(istochnik(a, i), T, "S1", pravila()).vyh[29]                  # при полном индексе выход на 29 есть


def test_baza_cena_po_umolchaniyu_ne_menyaet_hesh_i_chitaetsya():
    d = {"id": "t", "S1": {"vyhod": VYH}, "S2": {"vyhod": VYH}}
    v = variant.iz_slovarya(d)
    assert v.S1.vhod.baza == "cena" and v.S1.dop.rezhim_vol_min is None and v.dividendy is False
    v2 = variant.iz_slovarya({**d, "S1": {"vyhod": VYH, "vhod": {"baza": "cena"}, "dop": {"rezhim_vol_min": None}}, "dividendy": False})
    assert variant.hesh(v) == variant.hesh(v2)
    for izm in ({"vhod": {"baza": "otnositelno_indeksa"}}, {"dop": {"rezhim_vol_min": 1.2}}):
        assert variant.hesh(variant.iz_slovarya({**d, "S1": {"vyhod": VYH, **izm}})) != variant.hesh(v)
    assert variant.hesh(variant.iz_slovarya({**d, "dividendy": True})) != variant.hesh(v)
    assert variant.iz_slovarya(json.loads(json.dumps(variant.v_slovar(variant.iz_slovarya({**d, "dividendy": True}))))).dividendy is True
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({**d, "S1": {"vyhod": VYH, "vhod": {"baza": "indeks"}}})
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({**d, "dividendy": "da"})


# --- G4 (индекс): честность и мутант «индекс дня D виден внутри дня D» ---------------------------------------------------------------

TC = pd.Timestamp("2019-03-14 13:20")


def _portit_indeks(b10, tc, seed=3):
    rng = np.random.default_rng(seed)
    out = {}
    for t, df in b10.items():
        d = df.copy()
        m = (d["datetime"] > tc).values
        f = np.exp(0.3 * rng.standard_normal(m.sum()))
        for c in ("open", "high", "low", "close"):
            d.loc[m, c] = d.loc[m, c].values * f
        out[t] = d
    return out


def _nabory_s_indeksom(b10, ind10, tf_signala, tf_vhoda):
    tfd, ind = S.vse_tf(b10), S.indeks_iz_10m(ind10)
    ist = S.istochnik_iz(tfd, ind)
    p = pravila(tf_signala=tf_signala, tf_vhoda=tf_vhoda, vhod={"okno": 4, "porog": 0.8, "baza": "otnositelno_indeksa"},
                vyhod={"srednyaya": {"tip": "z", "z": 0.3}, "max_bar": 6})
    return signaly.gotovit(ist, "AFLT", "S1", p)


def _reshenie_do_tc(tf_signala, tf_vhoda, delaem_mutant=False):
    """True, если решения (sig, zz, vyh) баров входа не позже TC не зависят от порчи индекса после TC."""
    b10 = S.bary_10m(dney=14, start="2019-03-04", bumagi=("AFLT", "SBER"), sigma=0.004)
    chistyj = _nabory_s_indeksom(b10, b10, tf_signala, tf_vhoda)
    isporch = _nabory_s_indeksom(b10, _portit_indeks(b10, TC), tf_signala, tf_vhoda)
    vremya = pd.to_datetime(chistyj.t)
    m = (vremya <= TC)
    assert m.sum() > 40 and chistyj.sig[m].any()                                       # проверка содержательна: есть сигналы до TC
    assert (chistyj.sig != isporch.sig).any() or not np.allclose(chistyj.zz, isporch.zz, equal_nan=True)   # порча индекса вообще что-то меняет
    return (np.array_equal(chistyj.sig[m], isporch.sig[m]) and np.array_equal(chistyj.vyh[m], isporch.vyh[m])
            and np.allclose(chistyj.zz[m], isporch.zz[m], equal_nan=True, rtol=0, atol=1e-12))


@pytest.mark.parametrize("tf_signala,tf_vhoda", [("1d", "1h"), ("1d", "10m"), ("4h", "10m"), ("1h", "10m")])
def test_baza_chestnost_budushchie_bary_indeksa(tf_signala, tf_vhoda):
    assert _reshenie_do_tc(tf_signala, tf_vhoda)


def test_baza_mutant_indeks_dnya_D_vidno_vnutri_dnya_D_pojman(monkeypatch):
    """Мутант: дневной бар индекса (и бумаги) виден барам входа того же дня. Правка проходит тест, мутант — нет."""
    assert _reshenie_do_tc("1d", "1h")

    def mutant(vh, drugoj):
        if drugoj is vh:
            return np.arange(vh.n, dtype=np.int64), np.ones(vh.n, dtype=bool)
        j = np.searchsorted(drugoj.t, vh.t, side="right") - 1
        return np.where(j < 0, -1, j).astype(np.int64), np.ones(vh.n, dtype=bool)
    monkeypatch.setattr(signaly, "_otobrazhenie", mutant)
    assert not _reshenie_do_tc("1d", "1h")                                                 # на мутанте решения баров до TC зависят от порчи индекса


# --- G2: dop.rezhim_vol_min --------------------------------------------------------------------------------------------------------

def vr_ruchnoj(h, l, c):
    """ATR14/SMA50(ATR14) циклами (без pandas): None, пока нет ATR14 или SMA50."""
    n = len(c)
    tr = [h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, n)]
    a14 = [None] * n
    for i in range(13, n):
        a14[i] = sum(tr[i - 13:i + 1]) / 14
    out = [None] * n
    for i in range(n):
        if i >= 13 + 49:
            a50 = sum(a14[i - 49:i + 1]) / 50
            out[i] = a14[i] / a50
    return out, a14


def kadry_tr(tr_po_barah):
    """Закрытие 100 без движения, high − low = TR бара (симметрично вокруг 100) → TR бара равен заданному."""
    tr = np.asarray(tr_po_barah, float)
    return kadry(np.full(len(tr), 100.0), h=100.0 + tr / 2, l=100.0 - tr / 2)


def _dop(rez_min=None, rez_max=None, tr=None):
    sg = signaly.Ryad(kadry_tr(tr), "1d")
    p = pravila(dop={"rezhim_vol_min": rez_min, "rezhim_vol_max": rez_max})
    cl, cs = signaly._fil_dop(sg, p, np.ones(sg.n, bool), np.ones(sg.n, bool))
    return cl, cs


def test_vol_min_strogo_bolshe_i_net_sma50():
    tr = np.r_[np.full(80, 1.0), np.full(40, 3.0)]
    vr, a14 = vr_ruchnoj(*(lambda d: (d["high"].values, d["low"].values, d["close"].values))(kadry_tr(tr)))
    assert vr[61] is None and vr[62] == pytest.approx(1.0) and vr[80] == pytest.approx((13 + 3) / 14 / np.mean([a for a in a14[31:81]]))
    for por in (1.2, 1.0, 0.5):
        assert min(abs(x - por) for x in vr if x is not None) > 1e-9 or por == 1.0
        cl, cs = _dop(rez_min=por, tr=tr)
        ozhid = np.array([x is not None and x > por for x in vr])           # строго больше; нет SMA50 (бары < 62) — вход закрыт
        assert np.array_equal(cl, ozhid) and np.array_equal(cs, ozhid), por
    assert not _dop(rez_min=1.0, tr=tr)[0][62:80].any()                       # vr ровно 1,0: граница не включается
    assert _dop(rez_min=1.2, tr=tr)[0][80:].any() and not _dop(rez_min=1.2, tr=tr)[0][:80].any()
    assert a14[40] is not None and vr[40] is None and not _dop(rez_min=0.001, tr=tr)[0][40]   # a14 есть, a50 нет — закрыто, а не «отношение огромно»


def test_vol_min_vmeste_s_max_i_dopuski():
    tr = np.r_[np.full(80, 1.0), np.full(40, 3.0)]
    vr, _ = vr_ruchnoj(*(lambda d: (d["high"].values, d["low"].values, d["close"].values))(kadry_tr(tr)))
    cl, _ = _dop(rez_min=1.05, rez_max=1.3, tr=tr)
    assert np.array_equal(cl, np.array([x is not None and 1.05 < x < 1.3 for x in vr])) and cl.any()
    assert not _dop(rez_min=1.0, rez_max=1.0, tr=tr)[0].any()                 # окно (1,0; 1,0) пусто
    d = {"id": "t", "S1": {"vyhod": VYH, "dop": {"rezhim_vol_min": 1.2}}, "S2": {"vyhod": VYH}}
    assert variant.iz_slovarya(d).S1.dop.rezhim_vol_min == 1.2
    for plokho in (0, -1, 0.0):
        with pytest.raises(variant.VariantOshibka):
            variant.iz_slovarya({**d, "S1": {"vyhod": VYH, "dop": {"rezhim_vol_min": plokho}}})
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({**d, "S1": {"vyhod": VYH, "dop": {"rezhim_vol_min": "1.2"}}})


def test_vol_min_na_signalah_dopolnyaet_vol_max():
    """На случайном ряде: sig с rezhim_vol_min = sig без фильтра на барах, где отношение ATR строго больше значения; min и max разбивают сигналы."""
    ist = S.istochnik_1d(n=420, seed=5)
    kw = {"vhod": {"okno": 8, "porog": 0.7}, "vyhod": VYH}
    n0 = signaly.gotovit(ist, "AFLT", "S1", pravila(**kw))
    nmin = signaly.gotovit(ist, "AFLT", "S1", pravila(dop={"rezhim_vol_min": 1.0}, **kw))
    nmax = signaly.gotovit(ist, "AFLT", "S1", pravila(dop={"rezhim_vol_max": 1.0}, **kw))
    d = ist.ryad("1d", "osnovnaya", "AFLT")
    vr, _ = vr_ruchnoj(d.h, d.l, d.c)
    est = np.array([x is not None for x in vr])
    bolshe = np.array([x is not None and x > 1.0 for x in vr])
    assert (n0.sig != 0).sum() > 40 and (nmin.sig != 0).any() and (nmax.sig != 0).any()
    assert np.array_equal(nmin.sig, np.where(bolshe, n0.sig, 0))
    assert np.array_equal((nmin.sig != 0) ^ (nmax.sig != 0), (n0.sig != 0) & est)
