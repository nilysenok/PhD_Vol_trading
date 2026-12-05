"""G5: честность. Порча всех баров после t не меняет решение бара t (исполнение «закрытие t»: позицию на конец бара t; «открытие t+1»: входы решения —
сигналы, выходы, z, ATR — и позиции до t) для каждого вида правила; старший ТФ не виден младшим барам до закрытия; отбор N сильнейших — только по
закрытым барам; выбор параметров и списка бумаг года Y не меняется от порчи цен года Y. Мутанты: сигнал виден на бар раньше; окно выбора включает год Y
(мутанты комиссии при частичном выходе и «стоп+цель→цель» — в test_kontr_pr_avtomat.py)."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import avtomat, otbor_bumag, pokazateli_schet as ps, signaly, variant

BUM = variant.BUMAGI[:5]
TF_MIN = {"10m": 10, "1h": 60, "4h": 240, "1d": 1440}
BAZA = {"vhod": {"okno": 12, "porog": 1.0}, "tf_signala": "10m", "tf_vhoda": "10m",
        "vyhod": {"srednyaya": {"tip": "z", "z": 0.3}, "max_bar": 6, "stop_atr": 1.0, "cel_atr": 2.0, "atr_okno": 8}}


def kejs(**izm):
    d = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BAZA.items()}
    for k, v in izm.items():
        d[k] = {**d.get(k, {}), **v} if isinstance(v, dict) and isinstance(d.get(k), dict) else v
    return d


KEJSY = {
    "bazovyj_10m": kejs(),
    "peresechenie_s2": kejs(vyhod={"srednyaya": {"tip": "peresechenie"}}),
    "razvorot": kejs(vhod={"razvorot": True}),
    "dlinnye": kejs(napravleniya="dlinnye"),
    "doliya": kejs(vyhod={"srednyaya": {"tip": "doliya", "doliya": 0.5}}),
    "chastichnyj": kejs(vyhod={"chastichnyj": {"doliya": 0.5, "uroven_atr": 1.0}}),
    "pauza": kejs(vyhod={"pauza": 3}),
    "trend_po_trendu_4h": kejs(trend={"rezhim": "po_trendu", "tf": "4h", "okno": 5, "naklon": True}),
    "trend_bez_trenda_1h": kejs(trend={"rezhim": "bez_trenda", "tf": "1h", "adx_okno": 4, "adx_porog": 40.0}),
    "obem": kejs(obem={"min_obem": {"okno": 10, "doli": 0.6}, "max_obem": {"okno": 5, "doli": 1.2}, "oborot": {"okno": 10, "min_rub": 1.0}}),
    "rynok_1h": kejs(rynok={"rezhim": "vyshe", "tf": "1h", "okno": 6}),
    "dop": kejs(dop={"rezhim_vol_max": 2.0, "serija": {"n": 3, "k": 1}}),
    "signal_1h_vhod_10m": kejs(tf_signala="1h", vhod={"okno": 6, "porog": 1.0}),
    "signal_4h_vhod_1h": kejs(tf_signala="4h", tf_vhoda="1h", vhod={"okno": 4, "porog": 0.8}),
    "signal_1d_vhod_1h": kejs(tf_signala="1d", tf_vhoda="1h", vhod={"okno": 4, "porog": 0.8}),
    "n_sil": kejs(otbor={"n_sil": 2, "sila": "vyhod"}),
    "sessii_vse": kejs(sessii="vse"),
}
TC = [pd.Timestamp("2019-03-12 13:20"), pd.Timestamp("2019-03-14 10:50")]


def isportit(b10, tc, seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    for t, df in b10.items():
        d = df.copy()
        m = (d["datetime"] > tc).values
        f = np.exp(0.15 * rng.standard_normal(m.sum()))
        for c in ("open", "high", "low", "close"):
            d.loc[m, c] = d.loc[m, c].values * f
        d.loc[m, "volume"] = d.loc[m, "volume"].values * np.exp(rng.standard_normal(m.sum()))
        out[t] = d
    return out


def schet(cfg, sid, b10, e):
    """Для каждой бумаги: (Nabor, pos, gross, kom, времена начала баров входа)."""
    ist = S.istochnik_iz(S.vse_tf(b10), S.indeks_iz_10m(b10))
    p = variant.iz_slovarya({"id": "c", "S1": cfg, "S2": cfg}).S1 if sid == "S1" else variant.iz_slovarya({"id": "c", "S1": cfg, "S2": cfg}).S2
    nab = {t: signaly.gotovit(ist, t, sid, p) for t in BUM}
    n_ = {t: len(nab[t].c) for t in BUM}
    dop = otbor_bumag.maska_n_sil([nab[t].t for t in BUM], [nab[t].sig for t in BUM], [nab[t].sila for t in BUM], [(0, n_[t]) for t in BUM], p.otbor.n_sil)
    par = avtomat.parametry(p, e, 0.0005)
    res = {t: (nab[t],) + avtomat.zapusk(nab[t], d, 0, n_[t], par)[:3] + (dop[BUM.index(t)],) for t, d in zip(BUM, dop)}
    return res, p


def chestno(imya, sid, e, tc):
    """True, если порча баров после tc не меняет ничего на барах входа, закрывшихся не позже конца бара tc."""
    b10 = S.bary_10m(dney=14, seed=4, bumagi=BUM, sigma=0.003)
    cfg = KEJSY[imya]
    a, p = schet(cfg, sid, b10, e)
    b, _ = schet(cfg, sid, isportit(b10, tc), e)
    dur = pd.Timedelta(minutes=TF_MIN[p.tf_vhoda])
    for t in BUM:
        start = pd.to_datetime(a[t][0].t)
        k = int(np.sum(np.asarray(start + dur <= tc + pd.Timedelta(minutes=10))))
        assert k > 20, (imya, k)
        na, nb = a[t][0], b[t][0]
        for pole in ("sig", "sila", "vyh", "zz", "atr"):
            if not np.array_equal(getattr(na, pole)[:k], getattr(nb, pole)[:k], equal_nan=True):
                return False
        for j in (1, 2, 3, 4):
            if not np.array_equal(a[t][j][:k], b[t][j][:k]):
                return False
    return True


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("imya", sorted(KEJSY))
def test_porcha_posle_t_ne_menyaet_reshenie_t(imya, e):
    sid = "S2" if imya == "peresechenie_s2" else "S1"
    for tc in TC:
        assert chestno(imya, sid, e, tc), (imya, e, tc)


def test_starshij_tf_ne_viden_do_zakrytiya():
    """Сигнал 4h при входе на 10m: порча второй половины 4-часового бара не меняет сигнал и состояние на барах входа до его закрытия."""
    assert chestno("signal_1h_vhod_10m", "S1", 0, pd.Timestamp("2019-03-12 12:20"))       # середина часового бара 12:00–13:00 → до 12:30 закрытых баров нет
    b10 = S.bary_10m(dney=14, seed=4, bumagi=BUM, sigma=0.003)
    cfg = KEJSY["signal_4h_vhod_1h"]
    a, p = schet(cfg, "S1", b10, 0)
    # дневной бар 12.03 закрывается на последнем часовом баре дня — до него состояние берётся из прошлого дня
    t = BUM[0]
    n = a[t][0]
    den = pd.to_datetime(n.t).normalize()
    assert (den == pd.Timestamp("2019-03-12")).sum() > 3
    for chast in (cfg, KEJSY["signal_1d_vhod_1h"]):
        assert chestno("signal_4h_vhod_1h" if chast is cfg else "signal_1d_vhod_1h", "S1", 0, pd.Timestamp("2019-03-12 16:00"))


def test_otbor_n_sil_ispolzuet_tolko_zakrytye_bary():
    for tc in TC:
        assert chestno("n_sil", "S1", 0, tc) and chestno("n_sil", "S1", 1, tc)


# --- выбор параметров и списка бумаг года Y не зависит от цен года Y ---------------------------------------------------------------

def _dannye_vybor(ysk=None, god=2018, seed=11):
    """Дневные бары 2014–2020; в году god цены разворачиваются (логарифм цены относительно первого дня года меняет знак)."""
    b = S.bary_1d(1650, seed, bumagi=BUM, sigma=0.02)
    if god is None:
        return b
    for t, df in b.items():
        d = df.copy()
        m = (d["datetime"].dt.year == god).values
        i0 = np.flatnonzero(m)[0]
        c0 = d["close"].values[i0 - 1]
        for c in ("open", "high", "low", "close"):
            x = d[c].values.copy()
            x[m] = c0 * np.exp(-3.0 * np.log(x[m] / c0))      # движение года разворачивается и утраивается: контртренд теряет, выбор на году Y меняется
            d[c] = x
        d["high"], d["low"] = d[["open", "high", "low", "close"]].max(axis=1), d[["open", "high", "low", "close"]].min(axis=1)
        b[t] = d
    return b


def _variant_vybor():
    base = {"vhod": {"okno": 20, "porog": 1.5}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 10, "stop_atr": 1.5, "cel_atr": 3.0}}
    s1 = {**base, "parametry": {"rezhim": "svoi", "setka": {"vhod.porog": [1.0, 2.5], "vyhod.max_bar": [3, 15]}, "kriterij": "summa", "okno_let": 1},
          "otbor": {"pribylnost": {"okno_let": 1, "min_summa": 0.0}}}
    return variant.iz_slovarya({"id": "v", "S1": s1, "S2": base})


def _vybory(b):
    ist = S.istochnik_iz({"1d": b}, {"1d": S.indeks_1d(1650)})
    per = ps.Period(pd.Timestamp("2015-03-27"), pd.Timestamp("2020-02-28"), pd.Timestamp("2015-03-27"), 2)
    vyb = {}
    ps.schitat_variant(ist, _variant_vybor(), per, S.stavka_const, es=(0, 1), bumagi=BUM, vybory=vyb)
    return vyb


def test_vybor_goda_Y_ne_zavisit_ot_cen_goda_Y():
    v0 = _vybory(_dannye_vybor(god=None))
    v1 = _vybory(_dannye_vybor(god=2018))
    for e in (0, 1):
        for y in (2017, 2018):
            assert v0[("S1", e, y)] == v1[("S1", e, y)], (e, y)             # выбор на 2018 — по данным до конца 2017: порча 2018 его не меняет
    assert any(v0[("S1", e, 2019)] != v1[("S1", e, 2019)] for e in (0, 1))     # проверка не пустая: на 2019 порча 2018 влияет (окно 2017–2018)


def test_mutant_okno_vklyuchaet_god_Y_pojman(monkeypatch):
    def okno_s_godom_Y(god, let, nachalo=None):
        a = pd.Timestamp(year=god - let, month=1, day=1)
        return (max(a, pd.Timestamp(nachalo)) if nachalo is not None else a), pd.Timestamp(year=god, month=12, day=31)
    monkeypatch.setattr(otbor_bumag, "okno", okno_s_godom_Y)
    v0 = _vybory(_dannye_vybor(god=None))
    v1 = _vybory(_dannye_vybor(god=2018))
    assert any(v0[("S1", e, 2018)] != v1[("S1", e, 2018)] for e in (0, 1)), "мутант «окно с годом Y» не пойман"


def test_mutant_signal_na_bar_ran_she_pojman(monkeypatch):
    def vperyod(vh, drugoj):
        n = vh.n
        if drugoj is vh:
            return np.minimum(np.arange(n) + 1, n - 1).astype(np.int64), np.ones(n, dtype=bool)
        idx, zav = signaly.ik.izvestnyj(vh.t, drugoj.t)
        return np.minimum(idx + 1, drugoj.n - 1), zav
    monkeypatch.setattr(signaly, "_otobrazhenie", vperyod)
    assert not chestno("bazovyj_10m", "S1", 0, TC[0]), "мутант «сигнал виден на бар раньше» не пойман"
    assert not chestno("signal_1h_vhod_10m", "S1", 0, TC[0])
