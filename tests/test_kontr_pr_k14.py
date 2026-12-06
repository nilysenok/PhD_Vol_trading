"""K14, G1–G2. T2: дневной бар (сигнал `1d`, `trend.tf = 1d`, `rynok.tf = 1d`) виден барам входа младше дня только с первого бара следующего
торгового дня при любых `sessii`: порча дневных close/high/low дня D не меняет решений на барах дня D; мутант «виден с последнего основного бара дня D»
пойман. 1h/4h старшие бары видны младшим только после своего закрытия (`sessii = osnovnaya`), время закрытия считается отдельно от кода.
IRAO: бары раньше 2015-01-20 не входят в источник кругов и ворот (`krug.istochnik`), остальные бумаги не затронуты."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import dannye_tf, indikatory as ik, krug, signaly, variant
from test_kontr_pr_vorota import sreda  # noqa: F401  (фикстура сценария ворот на временном каталоге)

BUM = variant.BUMAGI[:3]
D = pd.Timestamp("2019-03-12")
VYH = {"srednyaya": {"tip": "z", "z": 0.3}, "max_bar": 6, "stop_atr": 1.0, "cel_atr": 2.0, "atr_okno": 8}
KEJSY = {
    "signal_1d_vhod_1h": {"tf_signala": "1d", "tf_vhoda": "1h", "vhod": {"okno": 5, "porog": 0.5}, "vyhod": VYH},
    "signal_1d_peresechenie": {"tf_signala": "1d", "tf_vhoda": "1h", "vhod": {"okno": 5, "porog": 0.5},
                               "vyhod": {"srednyaya": {"tip": "peresechenie"}, "max_bar": 6}},
    "trend_1d_vhod_10m": {"tf_signala": "10m", "tf_vhoda": "10m", "vhod": {"okno": 12, "porog": 0.5}, "vyhod": VYH,
                          "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 5}},
    "trend_adx_1d_vhod_1h": {"tf_signala": "1h", "tf_vhoda": "1h", "vhod": {"okno": 6, "porog": 0.5}, "vyhod": VYH,
                             "trend": {"rezhim": "bez_trenda", "tf": "1d", "adx_okno": 3, "adx_porog": 60.0}},
    "rynok_1d_vhod_1h": {"tf_signala": "1h", "tf_vhoda": "1h", "vhod": {"okno": 6, "porog": 0.5}, "vyhod": VYH,
                         "rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 5}},
}
POLYA = ("sig", "sila", "vyh", "zz", "atr")


def isportit_den(df, den, k):
    """Дневной ряд: close, high, low дня den умножены на k (open не тронут)."""
    d = df.copy()
    m = (pd.to_datetime(d["datetime"]).dt.normalize() == den).values
    assert m.sum() == 1
    for c in ("close", "high", "low"):
        d.loc[m, c] = d.loc[m, c].values * k
    return d


def nabory(cfg, sid, b10, sessii, k=None):
    tfd, ind = S.vse_tf(b10), S.indeks_iz_10m(b10)
    if k is not None:
        tfd["1d"] = {t: isportit_den(df, D, k) for t, df in tfd["1d"].items()}
        ind["1d"] = isportit_den(ind["1d"], D, k)
    ist = S.istochnik_iz(tfd, ind)
    pr = variant.iz_slovarya({"id": "c", "S1": {**cfg, "sessii": sessii}, "S2": {**cfg, "sessii": sessii}})
    return {t: signaly.gotovit(ist, t, sid, getattr(pr, sid)) for t in BUM}


def b10():
    return S.bary_10m(dney=30, seed=7, bumagi=BUM, sigma=0.004)


def dnevnye_resheniya(n, den):
    m = pd.to_datetime(n.t).normalize() == den
    return m, {p: getattr(n, p)[m] for p in POLYA}


def chestno_t2(imya, sid, sessii, ks=(0.2, 5.0)):
    """True, если порча дневного бара D (в обе стороны) не меняет ни одного решения на барах дня D и меняет решения первого бара D+1."""
    b = b10()
    chistye = nabory(KEJSY[imya], sid, b, sessii)
    for k in ks:
        isp = nabory(KEJSY[imya], sid, b, sessii, k)
        for t in BUM:
            m, a = dnevnye_resheniya(chistye[t], D)
            _, c = dnevnye_resheniya(isp[t], D)
            assert m.sum() >= 9
            for p in POLYA:
                if not np.array_equal(a[p], c[p], equal_nan=True):
                    return False
    return True


def sleduyushchij_den_menyaetsya(imya, sid, sessii):
    """Контроль непустоты: порча дневного бара D меняет решения баров дня D+1 (там дневной бар D уже известен)."""
    b = b10()
    a, c = nabory(KEJSY[imya], sid, b, sessii), nabory(KEJSY[imya], sid, b, sessii, 0.2)
    den1 = D + pd.Timedelta(days=1)
    for t in BUM:
        _, x = dnevnye_resheniya(a[t], den1)
        _, y = dnevnye_resheniya(c[t], den1)
        if any(not np.array_equal(x[p], y[p], equal_nan=True) for p in POLYA):
            return True
    return False


@pytest.mark.parametrize("sessii", ["osnovnaya", "vse"])
@pytest.mark.parametrize("imya", sorted(KEJSY))
def test_t2_porcha_dnevnogo_bara_D_ne_menyaet_reshenij_dnya_D(imya, sessii):
    sid = "S2" if imya == "signal_1d_peresechenie" else "S1"
    assert chestno_t2(imya, sid, sessii), (imya, sessii)
    assert sleduyushchij_den_menyaetsya(imya, sid, sessii), (imya, sessii)


def test_t2_dnevnoj_bar_viden_s_pervogo_bara_sleduyushchego_dnya():
    """Известный ответ на индексах: первый бар входа дня D+1 видит дневной бар D, все бары дня D — дневной бар D−1; выходной ряд без бара — прежний."""
    vh = pd.to_datetime(["2020-01-06 10:00", "2020-01-06 18:00", "2020-01-07 10:00", "2020-01-07 18:00", "2020-01-10 10:00"]).values.astype("int64")
    sg = pd.to_datetime(["2020-01-06", "2020-01-07", "2020-01-08"]).values.astype("int64")
    idx, zav = ik.izvestnyj_den(vh, sg)
    assert list(idx) == [-1, -1, 0, 0, 2] and list(zav) == [True, False, True, False, True]


def test_t2_myutant_vidno_s_poslednego_osnovnogo_bara_dnya_pojman(monkeypatch):
    staryj = ik.izvestnyj          # прежнее толкование T2: дневной бар известен на закрытии последнего бара входа внутри дня

    def myutant(vh, drugoj):
        return staryj(vh, drugoj)
    monkeypatch.setattr(signaly.ik, "izvestnyj_den", myutant)
    assert not chestno_t2("signal_1d_vhod_1h", "S1", "osnovnaya"), "мутант T2 (сигнал) не пойман"
    assert not chestno_t2("trend_1d_vhod_10m", "S1", "osnovnaya"), "мутант T2 (тренд) не пойман"
    assert not chestno_t2("rynok_1d_vhod_1h", "S1", "osnovnaya"), "мутант T2 (рынок) не пойман"
    assert not chestno_t2("signal_1d_peresechenie", "S2", "osnovnaya"), "мутант T2 (событие пересечения) не пойман"


def test_t2_dnevnoj_vhod_ne_zatronut():
    """Вход на дне при сигнале на дне (тот же ряд): тождественное отображение, как раньше (дневной вариант и якорь)."""
    b = S.bary_1d(60, 3, bumagi=BUM[:1], sigma=0.02)
    ist = S.istochnik_iz({"1d": b}, {"1d": S.indeks_1d(60)})
    vh = ist.ryad("1d", "osnovnaya", BUM[0])
    idx, zav = signaly._otobrazhenie(vh, vh)
    assert list(idx) == list(range(vh.n)) and zav.all()
    ind = ist.indeks("1d", "osnovnaya")
    idx2, _ = signaly._otobrazhenie(vh, ind)
    assert list(idx2) == list(range(vh.n))         # индекс и бумага на одних днях: известен бар того же дня (закрытие дня = закрытие бара входа)


# --- 1h и 4h старшие бары видны младшим только после своего закрытия (sessii = osnovnaya) ---------------------------------------------

def _yachejka(ts, tf):
    m = ts.hour * 60 + ts.minute
    if tf == "10m":
        return (ts.normalize(), m)
    m = max(m, 600)
    shag = 60 if tf == "1h" else 240
    return (ts.normalize(), 600 + (m - 600) // shag * shag)


def zakrytiya(b10_t, tf):
    """{ячейка: момент закрытия} по 10-минуткам основной сессии: закрытие = начало последней 10-минутки ячейки + 10 минут (счёт отдельно от кода)."""
    ts = pd.DatetimeIndex(b10_t["datetime"])
    ts = ts[(ts.hour * 60 + ts.minute >= 590) & (ts.hour * 60 + ts.minute < 1140)]
    z = {}
    for x in ts:
        k = _yachejka(x, tf)
        z[k] = max(z.get(k, x), x)
    return {k: v + pd.Timedelta(minutes=10) for k, v in z.items()}


def starshie_zakryty():
    b = S.bary_10m(dney=8, seed=2, bumagi=BUM[:1], sigma=0.003)
    ist = S.istochnik_iz(S.vse_tf(b), S.indeks_iz_10m(b))
    t = BUM[0]
    for tf_vh, tf_sg in (("10m", "1h"), ("10m", "4h"), ("1h", "4h")):
        vh, sg = ist.ryad(tf_vh, "osnovnaya", t), ist.ryad(tf_sg, "osnovnaya", t)
        idx, _ = signaly._otobrazhenie(vh, sg)
        zv, zs = zakrytiya(b[t], tf_vh), zakrytiya(b[t], tf_sg)
        tv, ts_ = pd.to_datetime(vh.t), pd.to_datetime(sg.t)
        assert (idx >= 0).sum() > vh.n // 2
        for i in range(vh.n):
            if idx[i] < 0:
                continue
            kon_i = zv[_yachejka(tv[i], tf_vh)]
            if zs[_yachejka(ts_[idx[i]], tf_sg)] > kon_i:
                return False                                   # старший бар виден до своего закрытия
            posledn_dnya = i + 1 == vh.n or tv[i + 1].normalize() != tv[i].normalize()
            if not posledn_dnya and idx[i] + 1 < sg.n and zs[_yachejka(ts_[idx[i] + 1], tf_sg)] <= kon_i:
                return False                                   # виден не самый свежий закрытый бар
            # Известное свойство (не заглядывание, оставлено как есть): у 10-минутного входа последний бар дня 18:50 видит старший бар 18:00
            # только на баре 09:50 следующего дня (бар 09:50 по `searchsorted` относится к предыдущему старшему бару) — запаздывание на один бар.
    return True


def test_starshie_1h_4h_vidny_tolko_posle_zakrytiya():
    assert starshie_zakryty()


def test_starshie_myutant_vidny_s_nachala_bara_pojman(monkeypatch):
    def myutant(vh, drugoj):
        j = np.searchsorted(drugoj, vh, side="right") - 1
        return np.where(j < 0, -1, j).astype(np.int64), np.ones(len(vh), dtype=bool)
    monkeypatch.setattr(signaly.ik, "izvestnyj", myutant)
    assert not starshie_zakryty(), "мутант «старший бар виден с начала» не пойман"


# --- IRAO: бары раньше 2015-01-20 не входят в расчёт ----------------------------------------------------------------------------------

def _bary_irao():
    b1d = S.bary_1d(300, 4, start="2014-06-02", bumagi=("IRAO", "AFLT"))
    b10 = S.bary_10m(dney=10, seed=3, start="2015-01-15", bumagi=("IRAO", "AFLT"))
    return {"1d": b1d, "10m": S.vse_tf(b10)["10m"]}


def minimumy():
    tfd = _bary_irao()
    ist = krug.istochnik(lambda tf: tfd[tf], lambda tf: S.indeks_1d(300, start="2014-06-02"))
    out = {}
    for tf in ("1d", "10m"):
        for t in ("IRAO", "AFLT"):
            r = ist.ryad(tf, "vse", t)
            out[(tf, t)] = (pd.Timestamp(r.t.min()), r.n)
    return out, tfd


def test_irao_bary_do_2015_01_20_ne_vhodyat_ostalnye_ne_zatronuty():
    m, tfd = minimumy()
    for tf in ("1d", "10m"):
        assert m[(tf, "IRAO")][0] >= pd.Timestamp("2015-01-20")
        assert m[(tf, "AFLT")][1] == len(tfd[tf]["AFLT"]) and m[(tf, "AFLT")][0] == pd.Timestamp(tfd[tf]["AFLT"]["datetime"].min())
    assert m[("1d", "IRAO")][0] == pd.Timestamp("2015-01-20")                      # сам день консолидации входит
    ostalos = tfd["1d"]["IRAO"]["datetime"] >= pd.Timestamp("2015-01-20")
    assert m[("1d", "IRAO")][1] == int(ostalos.sum()) < len(tfd["1d"]["IRAO"])
    assert m[("10m", "IRAO")][1] == len(tfd["10m"]["IRAO"][tfd["10m"]["IRAO"]["datetime"] >= pd.Timestamp("2015-01-20")])
    assert tfd["1d"]["IRAO"]["datetime"].min() < pd.Timestamp("2015-01-20")        # проверка не пустая: вход содержал бары до консолидации


def test_irao_myutanty_pojmany(monkeypatch):
    monkeypatch.setattr(dannye_tf, "IRAO_NACHALO", pd.Timestamp("2015-01-21"))
    m, _ = minimumy()
    assert m[("1d", "IRAO")][0] != pd.Timestamp("2015-01-20"), "мутант «граница на день позже» не пойман"
    monkeypatch.setattr(dannye_tf, "IRAO_NACHALO", pd.Timestamp("2000-01-01"))
    m, _ = minimumy()
    assert m[("1d", "IRAO")][0] < pd.Timestamp("2015-01-20"), "мутант «фильтра нет» не пойман"


def test_irao_vorota_idut_cherez_tot_zhe_istochnik(sreda, monkeypatch):  # noqa: F811
    """Сценарий ворот строит источник тем же `krug.istochnik`: данные IRAO до 2015-01-20 в расчёт не попадают."""
    import os
    from moex_volatility.kontr.pravila import vorota
    vidyeno = []
    orig = dannye_tf.bez_irao_do_konsolidacii

    def shpion(bary):
        vidyeno.append(bary)
        rez = orig(bary)
        assert pd.Timestamp(bary["IRAO"]["datetime"].min()) < pd.Timestamp("2015-01-20")     # вход содержал бары до консолидации
        assert pd.Timestamp(rez["IRAO"]["datetime"].min()) >= pd.Timestamp("2015-01-20")     # ворота получили IRAO уже без них
        return rez
    monkeypatch.setattr(dannye_tf, "bez_irao_do_konsolidacii", shpion)
    os.environ.pop(dannye_tf.TOKEN_ENV, None)
    vorota.zapusk("vv1", sreda["out"], istochnik=sreda["ist"], varianty_dir=sreda["var"], stavka_fn=S.stavka_const,
                   sobytiya_tablica=sreda["sob"])                                    # K19: синтетическая таблица выплат вместо dividendy.csv
    assert vidyeno, "ворота не вызвали подготовку данных IRAO"
