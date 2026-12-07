"""K36, поле `dop.shirota`: известные ответы (доля из 17 бумаг с z цены < −порог / > +порог на том же баре; границы включены, `null` не проверяется; меньше 10 бумаг в знаменателе — закрыт;
бумаги без бара t в знаменатель не входят), независимая формула долей циклами, честность (порча баров после t у всех бумаг сигнал не меняет; порча бара t чужой бумаги — меняет)."""
import numpy as np
import pytest

import kontr_pr_k36 as K
from moex_volatility.kontr.pravila import shirota

SH = {"okno": 20, "porog": 2.0}


def sh(**kw):
    return {"shirota": {**SH, **kw}}


def sig(dfs, dop, **kw):
    return K.gotov(dfs, dop, **kw).sig


def vniz(k, n_drugih=16, c25_aflt=90.0, kod="dn"):
    """AFLT + n_drugih бумаг, из них k — в состоянии `kod`, остальные нейтральные."""
    t = K.tikery(n_drugih)
    return K.vselennaya(c25_aflt, {x: (kod if i < k else "nt") for i, x in enumerate(t)})


def test_baza_signal_na_bare_25():
    assert np.flatnonzero(sig(vniz(0), None)).tolist() == [25]


@pytest.mark.parametrize("k,ozhidaemoe", [(1, 1), (2, 0)])
def test_dolya_max_dlinnaya(k, ozhidaemoe):
    """Внизу AFLT и k других из 17: 2/17 = 0,1176 ≤ 0,12 — вход есть; 3/17 = 0,176 — закрыт."""
    assert sig(vniz(k), sh(dolya_max=0.12))[25] == ozhidaemoe


@pytest.mark.parametrize("k,ozhidaemoe", [(8, 1), (7, 0)])
def test_dolya_min_dlinnaya(k, ozhidaemoe):
    """9/17 = 0,529 ≥ 0,5 — вход есть; 8/17 = 0,47 — закрыт."""
    assert sig(vniz(k), sh(dolya_min=0.5))[25] == ozhidaemoe


def test_oba_predela_i_korotkaya_storona():
    assert sig(vniz(1), sh(dolya_min=0.1, dolya_max=0.12))[25] == 1 and sig(vniz(0), sh(dolya_min=0.1, dolya_max=0.12))[25] == 0     # 1/17 = 0,059 < 0,1
    vv = vniz(1, c25_aflt=112.0, kod="up")                                                                # AFLT вверху (короткая), 1 другая вверху: d⁺ = 2/17
    assert sig(vv, sh(dolya_max=0.12))[25] == -1 and sig(vniz(2, c25_aflt=112.0, kod="up"), sh(dolya_max=0.12))[25] == 0
    assert sig(vniz(10, c25_aflt=112.0, kod="dn"), sh(dolya_max=0.12))[25] == -1                          # короткая смотрит на d⁺ (1/17), а не на d⁻ (10/17)
    assert sig(vniz(10, kod="up"), sh(dolya_max=0.12))[25] == 1                                           # длинная смотрит на d⁻ (1/17), а не на d⁺ (10/17)


def test_granicy_vklyucheny_pri_10_bumagah():
    """AFLT + 9 других, 1 другая внизу: d⁻ = 0,2 ровно; dolya_max = 0,2 и dolya_min = 0,2 — вход есть; на шаг внутрь — закрыт."""
    v = vniz(1, 9)
    assert sig(v, sh(dolya_max=0.2))[25] == 1 and sig(v, sh(dolya_min=0.2))[25] == 1
    assert sig(v, sh(dolya_max=0.1999))[25] == 0 and sig(v, sh(dolya_min=0.2001))[25] == 0


def test_menshe_10_bumag_zakryto_pri_lyubyh_granicah():
    assert sig(vniz(0, 9), {"shirota": SH})[25] == 1                                               # 10 бумаг, границы null — вход есть
    assert sig(vniz(0, 8), {"shirota": SH})[25] == 0                                                       # 9 бумаг — закрыт
    assert sig(vniz(0, 8), sh(dolya_max=1.0))[25] == 0 and sig(vniz(0, 8), sh(dolya_min=0.0))[25] == 0


def test_bumagi_bez_bara_ne_v_znamenatele_i_chuzhoj_bar_tolko_t():
    """17 бумаг, у 7 других бара 25 нет (бар 26 у них «внизу»): в знаменателе 10, внизу 2 (AFLT и одна) → d⁻ = 0,2 — коридор [0,2; 0,25] открыт; 8 без бара — 9 бумаг, закрыт."""
    t = K.tikery(16)
    drugie = {x: "nt" for x in t}
    drugie[t[0]] = "dn"
    v = K.vselennaya(90.0, drugie, bez_bara=t[1:8], budushchee="dn")
    assert sig(v, sh(dolya_min=0.2, dolya_max=0.25))[25] == 1
    v8 = K.vselennaya(90.0, drugie, bez_bara=t[1:9], budushchee="dn")
    assert sig(v8, {"shirota": SH})[25] == 0


def test_doli_nezavisimaya_formula():
    """Доли на 60 случайных барах семнадцати бумаг со случайно пропущенными барами = циклы по определению (z = (C − среднее окна) / σ, ddof = 1, бар t в окне, бумага без бара t или окна — не в знаменателе)."""
    rng = np.random.default_rng(11)
    nb, okno, porog = 60, 8, 1.0
    zakr = {t: 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, nb))) for t in K.BUMAGI}
    net = {t: set(rng.choice(nb, 6, replace=False).tolist()) for t in K.BUMAGI}
    dfs = {t: K.df_bary(K.bary_zakrytij(zakr[t]), propustit=net[t]) for t in K.BUMAGI}
    ist = K.signaly.Istochnik(lambda tf: dfs, lambda tf: None)
    p = K.pravilo({"shirota": {"okno": okno, "porog": porog}})
    vniz_, vverh_, n_ = shirota.doli(ist, p, p.dop.shirota, ist.ryad("1d", "osnovnaya", "AFLT").t, False, "fajl")
    dni = ist.ryad("1d", "osnovnaya", "AFLT").t
    for j, tt in enumerate(dni):
        vn_ = vv_ = n = 0
        for t in K.BUMAGI:
            idx = [i for i in range(nb) if i not in net[t]]
            r = ist.ryad("1d", "osnovnaya", t)
            if tt not in r.t:
                continue
            k = list(r.t).index(tt)
            if k + 1 < okno:
                continue
            w = [zakr[t][i] for i in idx[k + 1 - okno:k + 1]]
            m, s = sum(w) / okno, (sum((x - sum(w) / okno) ** 2 for x in w) / (okno - 1)) ** 0.5
            z = (w[-1] - m) / max(s, 1e-12)
            n += 1
            vn_ += z < -porog
            vv_ += z > porog
        assert n_[j] == n and (n == 0 or (vniz_[j] == pytest.approx(vn_ / n) and vverh_[j] == pytest.approx(vv_ / n))), j
    assert n_.max() == 17 and (vniz_[~np.isnan(vniz_)] > 0).any()


def isporchennye(dfs, ot, seed=2):
    rng, out = np.random.default_rng(seed), {}
    for t, df in dfs.items():
        d = df.copy()
        m = np.asarray(d.index >= ot)
        k = rng.uniform(0.6, 1.6, int(m.sum()))
        for c in ("open", "high", "low", "close"):
            d.loc[m, c] = d.loc[m, c].values * k
        out[t] = d
    return out


def test_porcha_posle_bara_t_u_vseh_bumag_ne_menyaet_signal_a_porcha_bara_t_menyaet():
    v = vniz(1)
    dop = sh(dolya_max=0.12)
    osnova = sig(v, dop)
    assert osnova[25] == 1
    assert np.array_equal(sig(isporchennye(v, 26), dop)[:26], osnova[:26])                                # бары после t — у AFLT и у всех чужих
    drugoj = dict(v)
    drugoj[K.tikery(16)[5]] = K.vselennaya(90.0, {K.tikery(16)[5]: "dn"})[K.tikery(16)[5]]            # контроль значимости: чужая бумага на баре t «внизу» — доля 3/17, вход закрыт
    assert sig(drugoj, dop)[25] == 0
    assert not np.array_equal(sig(isporchennye(v, 25), dop)[:26], osnova[:26])                           # порча бара t всех бумаг меняет сигнал
