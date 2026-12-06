"""K17, поле варианта `den` (дневной бар по основной сессии): известный ответ (ручной счёт), независимость от утренних и вечерних 10-минуток (порча не меняет
ни бара, ни сигнала, ни цены исполнения), одинаковое правило для бумаги и индекса, дивиденды и ворота при `den = osnovnaya`, значение по умолчанию не меняет хэши
кругов 1–4, мутанты «close из последнего бара дня, включая вечер» и «индекс по всем сессиям, бумага — по основной», сверка на разработке для 3 бумаг."""
import json
import math
import os
import subprocess
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import dannye_tf, krug, pokazateli_schet as ps, signaly, srezy, variant, vorota
from test_kontr_pr_vorota import DANNYE, KOD, napisat_verify, sobytiya_sint

T = "X"
TIKERY = ("AFLT", "SBER", "LKOH")
DOC = krug.VARIANTY.parent


# --- сборка дневного бара из 10-минуток: ручной ответ ---------------------------------------------------------------------------------

def bar(den, chm, o, h, l, c, v):
    ch, m = chm
    return dict(datetime=pd.Timestamp(den) + pd.Timedelta(hours=ch, minutes=m), open=o, high=h, low=l, close=c, volume=v)


def ruchnye_bary():
    """03.03: утро + вечер без основной сессии (бара нет); 02.03: все три сессии; 04.03: основная сессия из двух баров. Порядок строк перемешан."""
    rows = [bar("2020-03-02", (7, 0), 10, 11, 9.5, 10.5, 1), bar("2020-03-02", (9, 50), 20, 21, 19, 20.5, 2),
            bar("2020-03-02", (12, 0), 20.5, 25, 20, 24, 3), bar("2020-03-02", (18, 50), 24, 24.5, 23, 23.5, 4),
            bar("2020-03-02", (19, 0), 30, 40, 1, 35, 100), bar("2020-03-02", (23, 40), 35, 36, 34, 36, 50),
            bar("2020-03-03", (7, 0), 5, 6, 4, 5, 9), bar("2020-03-03", (19, 0), 6, 7, 5, 6, 9),
            bar("2020-03-04", (9, 50), 50, 51, 49, 50.5, 7), bar("2020-03-04", (18, 50), 50.5, 52, 50, 51, 8)]
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


def test_den_osnovnoj_znanyj_otvet():
    for df in (ruchnye_bary(), ruchnye_bary().assign(sessiya=lambda d: dannye_tf.sessiya(d["datetime"]))):       # со столбцом сессии и без него
        d = dannye_tf.den_osnovnoj(df)
        assert list(d.columns) == dannye_tf.KOLONKI and (d["sessiya"] == "den").all()
        assert list(d["datetime"]) == [pd.Timestamp("2020-03-02"), pd.Timestamp("2020-03-04")]                   # 03.03 без основной сессии — бара нет
        assert d.loc[0, ["open", "high", "low", "close", "volume"]].tolist() == [20, 25, 19, 23.5, 9]            # без утра (10, 9.5) и вечера (40, 1, 36, 150)
        assert d.loc[1, ["open", "high", "low", "close", "volume"]].tolist() == [50, 52, 49, 51, 15]
    assert dannye_tf.den_osnovnoj(ruchnye_bary().iloc[:0]).empty                                                  # пустой вход — пустой выход


# --- синтетический мир: 10-минутки трёх бумаг и индекса, утро и вечер есть ---------------------------------------------------------------

def mir(dney=120, seed=3, isporchen=(), k=3.0):
    """(10-минутки бумаг, 10-минутки индекса, 1d файла диссертации = все сессии дня). isporchen — дни (кроме первого), у которых утро и вечер умножены на k."""
    b10 = S.bary_10m(dney, seed, bumagi=TIKERY)
    if len(isporchen):
        isp = pd.DatetimeIndex(isporchen)
        for t, df in b10.items():
            m = df["datetime"].dt.normalize().isin(isp) & (dannye_tf.sessiya(df["datetime"]) != "osnovnaya")
            for c in ("open", "high", "low", "close"):
                df.loc[m, c] = df.loc[m, c] * k
    tf = S.vse_tf(b10)
    ind = S.indeks_iz_10m(b10)
    return tf["10m"], ind["10m"], (tf["1d"], ind["1d"])


def istochnik(b10, i10, fajl=None, dividendy=None):
    """Источник: 10-минутки; дневной файл — только если дан (иначе обращение к нему — ошибка, значит `osnovnaya` его не читает)."""
    def bary(tf):
        if tf == "10m":
            return b10
        assert fajl is not None, f"запрошен ТФ {tf}: при den = osnovnaya дневной файл не читается"
        return fajl[0]

    def indeks(tf):
        if tf == "10m":
            return i10
        assert fajl is not None, f"запрошен ТФ {tf}: при den = osnovnaya дневной файл не читается"
        return fajl[1]
    return signaly.Istochnik(bary, indeks, dividendy)


def pravila(sid="S1", **kw):
    s = {"vhod": {"okno": 10, "porog": 1.0, "baza": "otnositelno_indeksa"}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.4}, "max_bar": 5, "stop_atr": 1.5}, **kw}
    return getattr(variant.iz_slovarya({"id": "t", "S1": s, "S2": s}), sid)


FILTRY = dict(trend={"rezhim": "po_trendu", "tf": "1d", "okno": 20}, rynok={"rezhim": "vyshe", "tf": "1d", "okno": 10})
POLYA = ("t", "o", "h", "l", "c", "atr", "sig", "sila", "vyh", "zz")


def ravny(a, b):
    return all(np.array_equal(getattr(a, f), getattr(b, f), equal_nan=True) for f in POLYA)


def ozhidaemye_dni(df):
    """Независимая сверка: по дням (дата, закрытие последнего 10-минутного бара с временем в [09:50, 19:00)), без столбца сессии и без кода сборки."""
    m = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
    o = df[(m >= 9 * 60 + 50) & (m < 19 * 60)]
    posl = o.loc[o.groupby(o["datetime"].dt.normalize())["datetime"].idxmax()]
    return posl["datetime"].dt.normalize().values, posl["close"].values


def oshibki(ist, b10, i10, tikery=TIKERY):
    """Расхождения дневного ряда `osnovnaya` (бумаги и индекс) с независимым ожиданием; пусто — совпало."""
    bad = []
    for t in tikery:
        d, c = ozhidaemye_dni(b10[t])
        r = ist.ryad("1d", "osnovnaya", t, False, "osnovnaya")
        if not (np.array_equal(r.t.astype("datetime64[ns]"), d.astype("datetime64[ns]")) and np.array_equal(r.c, c)):
            bad.append(t)
    d, c = ozhidaemye_dni(i10)
    r = ist.indeks("1d", "osnovnaya", "osnovnaya")
    if not (np.array_equal(r.t.astype("datetime64[ns]"), d.astype("datetime64[ns]")) and np.array_equal(r.c, c)):
        bad.append("IMOEX")
    return bad


def neizmenno_pri_porche(ist_a, ist_b, p=None, **kw):
    """Наборы сигналов бумаг при den = osnovnaya на мире без порчи (a) и с испорченными утром и вечером (b) равны по всем массивам, и сигналов хватает."""
    p = p or pravila(**kw)
    ok, est = True, False
    for t in TIKERY:
        a = signaly.gotovit(ist_a, t, "S1", p, False, "osnovnaya")
        b = signaly.gotovit(ist_b, t, "S1", p, False, "osnovnaya")
        ok &= ravny(a, b)
        est |= bool((a.sig != 0).any())
    return ok and est


def test_osnovnaya_ravna_zakrytiyu_poslednego_bara_osnovnoj_sessii_na_sinteticheskih():
    b10, i10, _ = mir()
    assert oshibki(istochnik(b10, i10), b10, i10) == []
    d = istochnik(b10, i10).ryad("1d", "osnovnaya", "AFLT", False, "osnovnaya")
    assert d.n == 120 and d.tf == "1d"
    v = b10["AFLT"]
    sut = v[v["datetime"].dt.normalize() == v["datetime"].dt.normalize().iloc[0]]
    osn = sut[sut["sessiya"] == "osnovnaya"]
    assert (d.o[0], d.h[0], d.l[0], d.c[0]) == (osn["open"].iloc[0], osn["high"].max(), osn["low"].min(), osn["close"].iloc[-1])
    assert d.v[0] == pytest.approx(osn["volume"].sum(), rel=1e-12)
    assert d.c[0] != sut["close"].iloc[-1]                                      # вечерний бар дня (23:40) в закрытие не вошёл


def test_porcha_utra_i_vechera_ne_menyaet_signal_i_cenu_ispolneniya():
    """Порча утренних и вечерних 10-минуток всех дней (бумаги и индекс) не меняет ни одного массива набора: сигналов, уровней, ATR, z, цен баров (open/close)."""
    dni = pd.bdate_range("2019-03-04", periods=120)[1:]
    b10, i10, _ = mir()
    b10p, i10p, _ = mir(isporchen=dni)
    assert not np.array_equal(b10["AFLT"]["close"].values, b10p["AFLT"]["close"].values)         # порча действительно есть
    assert neizmenno_pri_porche(istochnik(b10, i10), istochnik(b10p, i10p))
    assert neizmenno_pri_porche(istochnik(b10, i10), istochnik(b10p, i10p), **FILTRY)            # и при фильтрах тренда и рынка по дневному индексу
    p1 = pravila(vhod={"okno": 10, "porog": 1.0, "baza": "cena"})
    assert neizmenno_pri_porche(istochnik(b10, i10), istochnik(b10p, i10p), p=p1)                # и при z по цене бумаги


def test_porcha_vechera_menyaet_fajl_no_ne_osnovnuyu_kontrol():
    """Контроль значимости порчи: дневной файл (все сессии) от неё меняется, `osnovnaya` — нет; в основной день со вчерашним вечером не связан."""
    dni = pd.bdate_range("2019-03-04", periods=120)[1:]
    b10, i10, fa = mir()
    b10p, i10p, fap = mir(isporchen=dni)
    p = pravila()
    a = signaly.gotovit(istochnik(b10, i10, fa), "AFLT", "S1", p, False, "fajl")
    b = signaly.gotovit(istochnik(b10p, i10p, fap), "AFLT", "S1", p, False, "fajl")
    assert not np.array_equal(a.c, b.c)                                                          # закрытие дня по файлу = вечерний бар: порча видна
    ao = signaly.gotovit(istochnik(b10, i10, fa), "AFLT", "S1", p, False, "osnovnaya")
    bo = signaly.gotovit(istochnik(b10p, i10p, fap), "AFLT", "S1", p, False, "osnovnaya")
    assert ravny(ao, bo) and not np.array_equal(ao.c, a.c)                                       # днём «основная» ≠ «файл»


def test_den_fajl_po_umolchaniyu_ne_menyaetsya_i_osnovnaya_ne_chitaet_dnevnoj_fajl():
    b10, i10, fa = mir()
    p = pravila()
    ist = istochnik(b10, i10, fa)
    assert ravny(signaly.gotovit(ist, "AFLT", "S1", p), signaly.gotovit(ist, "AFLT", "S1", p, False, "fajl"))
    assert ist.ryad("1d", "osnovnaya", "AFLT") is ist.ryad("1d", "osnovnaya", "AFLT", False, "fajl")
    assert ist.ryad("1d", "osnovnaya", "AFLT", False, "osnovnaya") is not ist.ryad("1d", "osnovnaya", "AFLT")
    assert ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya") is ist.ryad("10m", "osnovnaya", "AFLT")     # на другие ТФ не действует
    assert ist.indeks("1d", "osnovnaya", "osnovnaya") is not ist.indeks("1d", "osnovnaya")
    signaly.gotovit(istochnik(b10, i10), "AFLT", "S1", pravila(**FILTRY), False, "osnovnaya")                   # без дневного файла вообще (иначе assert в источнике)


# --- мутанты ----------------------------------------------------------------------------------------------------------------------------

def vse_sessii(df):
    """Мутантная сборка: дневной бар из всех баров календарного дня (close — последний бар дня, включая вечер)."""
    d = df.sort_values("datetime")
    out = d.groupby(d["datetime"].dt.normalize()).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                                                    volume=("volume", "sum")).rename_axis("datetime").reset_index()
    out["sessiya"] = "den"
    return out[dannye_tf.KOLONKI]


def test_mutant_close_iz_poslednego_bara_dnya_vklyuchaya_vecher_pojman(monkeypatch):
    dni = pd.bdate_range("2019-03-04", periods=120)[1:]
    b10, i10, _ = mir()
    b10p, i10p, _ = mir(isporchen=dni)
    assert oshibki(istochnik(b10, i10), b10, i10) == [] and neizmenno_pri_porche(istochnik(b10, i10), istochnik(b10p, i10p))
    monkeypatch.setattr(dannye_tf, "den_osnovnoj", vse_sessii)
    assert oshibki(istochnik(b10, i10), b10, i10) == list(TIKERY) + ["IMOEX"]
    assert not neizmenno_pri_porche(istochnik(b10, i10), istochnik(b10p, i10p))


def test_mutant_indeks_po_vsem_sessiyam_bumaga_po_osnovnoj_pojman(monkeypatch):
    dni = pd.bdate_range("2019-03-04", periods=120)[1:]
    b10, i10, _ = mir()
    b10p, i10p, _ = mir(isporchen=dni)
    assert oshibki(istochnik(b10, i10), b10, i10) == []
    monkeypatch.setattr(signaly.Istochnik, "den_indeksa", lambda self: vse_sessii(self._indeks_tf("10m")))
    assert oshibki(istochnik(b10, i10), b10, i10) == ["IMOEX"]                                    # бумаги в порядке, индекс собран иначе
    assert not neizmenno_pri_porche(istochnik(b10, i10), istochnik(b10p, i10p))


# --- загрузка, хэш ---------------------------------------------------------------------------------------------------------------------

BAZA = {"vhod": {"okno": 20, "porog": 1.5}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 10}}


def test_pole_den_zagruzka_umolchanie_i_oshibki():
    v = variant.iz_slovarya({"id": "a", "S1": BAZA, "S2": BAZA})
    assert v.den == "fajl"
    assert variant.iz_slovarya({"id": "a", "S1": BAZA, "S2": BAZA, "den": "osnovnaya"}).den == "osnovnaya"
    assert variant.iz_slovarya(json.loads(json.dumps(variant.v_slovar(v)))).den == "fajl"
    for plokho in ("vse", "", 1, None, True):
        with pytest.raises(variant.VariantOshibka):
            variant.iz_slovarya({"id": "a", "S1": BAZA, "S2": BAZA, "den": plokho})


def test_hesh_ne_menyaetsya_pri_umolchanii_i_menyaetsya_pri_osnovnoj():
    v = variant.iz_slovarya({"id": "a", "S1": BAZA, "S2": BAZA})
    assert variant.hesh(v) == variant.hesh(replace(v, den="fajl"))
    assert variant.hesh(replace(v, den="osnovnaya")) != variant.hesh(v)
    assert "den" not in variant._bez_novyh_umolchanij(variant.v_slovar(v))
    assert variant._bez_novyh_umolchanij(variant.v_slovar(replace(v, den="osnovnaya")))["den"] == "osnovnaya"


def test_hesh_vsej_variantov_krugov_1_4_ravny_zapisannym():
    """Хэш варианта в таблицах кругов 1–4 (столбец `hesh_varianta`) совпадает с хэшем карточки сейчас: поле `den` прежние хэши не меняет."""
    n = 0
    for k in (1, 2, 3, 4):
        t = pd.read_csv(DOC / f"KRUG_{k}.csv", usecols=["variant", "hesh_varianta"]).drop_duplicates()
        for vid, h in zip(t["variant"], t["hesh_varianta"]):
            assert variant.hesh(variant.zagruzit(krug.VARIANTY / f"{vid}.json"))[:16] == h, vid
            n += 1
    assert n == 34 + 42 + 26 + 24


# --- дивиденды при den = osnovnaya ------------------------------------------------------------------------------------------------------

N, G, D = 40, 25, 5.0


def mir_dividend(vechernij_mnozhitel=1.5):
    """Одна бумага X на 40 дней: закрытие основной сессии 100 + 0,1·d, с дня G — на D ниже (гэп отсечки); вечерний бар закрывается на 50 % выше (в файле диссертации
    закрытие дня — вечернее). Индекс постоянный."""
    rows, irows = [], []
    for d, den in enumerate(pd.bdate_range("2020-01-06", periods=N)):
        c = 100.0 + 0.1 * d - D * (d >= G)                                                     # закрытие основной сессии дня d
        pred = 100.0 + 0.1 * (d - 1) - D * (d - 1 >= G) if d else c                           # закрытие основной сессии предыдущего дня
        o = pred - D if d == G else pred                                                       # открытие основной сессии: в день отсечки — гэп вниз на дивиденд
        for chm, op, cl in (((7, 0), c, c), ((9, 50), o, c - 0.05), ((18, 50), c - 0.05, c), ((23, 40), c, c * vechernij_mnozhitel)):
            rows.append(bar(den, chm, op, max(op, cl) + 0.01, min(op, cl) - 0.01, cl, 1000))
            irows.append(bar(den, chm, 1500, 1500.5, 1499.5, 1500, 0))
    b, i = pd.DataFrame(rows), pd.DataFrame(irows)
    b["sessiya"], i["sessiya"] = dannye_tf.sessiya(b["datetime"]), dannye_tf.sessiya(i["datetime"])
    return b, i


def test_dividendy_pri_den_osnovnaya_den_otsechki_i_pravilo_to_zhe():
    b, i = mir_dividend()
    ist0 = istochnik({T: b}, i)
    r0 = ist0.ryad("1d", "osnovnaya", T, False, "osnovnaya")
    dni = r0.t.astype("datetime64[ns]").astype("datetime64[D]")
    assert r0.n == N
    lc = dni[G - 1]                                                     # последний день с дивидендом; отсечка — бар G
    ist = istochnik({T: b}, i, dividendy={T: [(lc, D)]})
    p = pravila(vhod={"okno": 5, "porog": 1.0, "baza": "cena"})
    nb = signaly.gotovit(ist, T, "S1", p, True, "osnovnaya")
    x = D / r0.c[G - 1]                                                 # закрытие предыдущего бара ряда — по основной сессии (не вечернее)
    assert np.flatnonzero(nb.dv).tolist() == [G] and nb.dv[G] == pytest.approx(math.log(1 + x) + math.log(1 - x))
    assert nb.c[G - 1] == pytest.approx(r0.c[G - 1] * (1 - x)) and nb.c[G] == pytest.approx(r0.c[G])      # поправка назад по ценам основной сессии
    assert abs(math.log(nb.o[G] / nb.c[G - 1])) < 1e-9                  # разрыв отсечки (открытие G = закрытие G−1 − D) в скорректированном ряду убран
    # контроль: по дневному файлу (закрытие — вечерний бар, +50 %) дивиденд относится к другой цене и поправка другая
    istf = istochnik({T: b}, i, ({T: vse_sessii(b)}, vse_sessii(i)), {T: [(lc, D)]})
    nf = signaly.gotovit(istf, T, "S1", p, True, "fajl")
    assert abs(nf.dv[G] - nb.dv[G]) > 1e-4


def test_raschet_varianta_den_osnovnaya_i_dividendy_ne_zavisit_ot_vechera():
    """Целиком расчёт варианта на трёх бумагах: dividendy=true меняет числа; результат при `osnovnaya` не зависит от порчи вечера; `fajl` — зависит."""
    dni = pd.bdate_range("2019-03-04", periods=150)[1:]
    b10, i10, fa = mir(150)
    b10p, i10p, fap = mir(150, isporchen=dni)
    r = istochnik(b10, i10).ryad("1d", "osnovnaya", "AFLT", False, "osnovnaya")
    d64 = r.t.astype("datetime64[ns]").astype("datetime64[D]")
    sob = {t: [(d64[g - 1], 0.05 * istochnik(b10, i10).ryad("1d", "osnovnaya", t, False, "osnovnaya").c[g - 1]) for g in (50, 90, 130)] for t in TIKERY}
    per = ps.Period(pd.Timestamp("2019-03-04"), pd.Timestamp("2019-09-30"), None, 0)
    s = {"vhod": {"okno": 10, "porog": 1.0}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.4}, "max_bar": 6, "stop_atr": 1.5}}
    vs = {"S1": s, "S2": {**s, "vyhod": {"srednyaya": {"tip": "peresechenie"}, "max_bar": 6}}}

    def rez(b, i, f, div, den):
        v = variant.iz_slovarya({"id": "v", **vs, "dividendy": div, "den": den})
        return ps.schitat_variant(istochnik(b, i, f, sob), v, per, S.stavka_const, es=(0, 1), bumagi=TIKERY)

    def chisla(r):
        return [(e, sid, k, x) for e in (0, 1) for sid in ("S1", "S2") for k, x in getattr(r[e], sid).shest.items()]
    a = rez(b10, i10, fa, False, "osnovnaya")
    assert chisla(a) == chisla(rez(b10p, i10p, fap, False, "osnovnaya"))                       # вечер испорчен — числа те же
    assert chisla(a) != chisla(rez(b10p, i10p, fap, False, "fajl")) and chisla(rez(b10, i10, fa, False, "fajl")) != chisla(rez(b10p, i10p, fap, False, "fajl"))
    ad = rez(b10, i10, fa, True, "osnovnaya")
    assert chisla(ad) == chisla(rez(b10p, i10p, fap, True, "osnovnaya")) and chisla(ad) != chisla(a)     # дивиденды работают и не зависят от вечера
    assert sum(len(getattr(a[e], sid).sdelki) for e in (0, 1) for sid in ("S1", "S2")) > 0


# --- ворота: тот же код при den = osnovnaya (синтетика во временном каталоге) --------------------------------------------------------

VID = "vden"
SESSIYA = {"vhod": {"okno": 10, "porog": 1.0}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5, "stop_atr": 1.5}}


@pytest.fixture
def sreda_vorot(tmp_path):
    doc, kat, var = tmp_path / "doc", tmp_path / "kat", tmp_path / "var"
    for d in (doc, kat, var):
        d.mkdir()
    (kat / "vorota").mkdir()
    b10 = S.bary_10m(100, 5, start="2025-09-01")
    pd.concat([dannye_tf.agregirovat(df, "10m").assign(ticker=t) for t, df in b10.items()], ignore_index=True).to_parquet(kat / "vorota" / "bars_10m.parquet")
    ind = S.indeks_iz_10m(b10)["10m"]
    ind.assign(ticker="IMOEX").to_parquet(kat / "vorota" / "indeks_10m.parquet")                    # дневных файлов нет совсем: osnovnaya их не читает
    subprocess.run(["git", "init", "-q"], cwd=doc, check=True)
    (doc / "KARTOCHKA_9.md").write_text(f"Карточка круга 9\nВарианты: {VID}\n", encoding="utf-8")
    subprocess.run(["git", "add", "KARTOCHKA_9.md"], cwd=doc, check=True)
    kart = {"id": VID, "S1": SESSIYA, "S2": SESSIYA, "den": "osnovnaya"}
    (var / f"{VID}.json").write_text(json.dumps(kart), encoding="utf-8")
    napisat_verify(doc, VID, var / f"{VID}.json")
    reestr = tmp_path / "VOROTA_REESTR.csv"
    ist = vorota.realnyj_istochnik(katalog=kat, reestr=reestr, doc=doc, kod=KOD, dannye_=DANNYE)
    sob = sobytiya_sint(start="2025-09-01", n=100, s="2025-09-15", dlina=70, shag=20)             # K19: синтетические выплаты вместо dividendy.csv
    return dict(var=var, ist=ist, out=tmp_path / "out", b10=b10, ind=ind, sob=sob)


def test_vorota_schitayut_variant_s_den_osnovnaya_tem_zhe_kodom(sreda_vorot):
    s = sreda_vorot
    os.environ.pop(dannye_tf.TOKEN_ENV, None)
    rez = vorota.zapusk(VID, s["out"], istochnik=s["ist"], varianty_dir=s["var"], stavka_fn=S.stavka_const, sobytiya_tablica=s["sob"])
    assert set(rez) == {0, 1} and os.environ.get(dannye_tf.TOKEN_ENV) is None
    v = variant.zagruzit(s["var"] / f"{VID}.json")
    assert v.den == "osnovnaya"
    b10 = {tk: dannye_tf.agregirovat(df, "10m") for tk, df in s["b10"].items()}
    ist = krug.istochnik(lambda tf: b10, lambda tf: s["ind"], dannye_tf.VOROTA_KONEC, s["sob"])
    torgovali = 0
    for suf, div in (("", True), ("_bezdiv", False)):                              # K19: основное определение — с дивидендами, справочное — без
        t = pd.read_csv(s["out"] / f"VOROTA_{VID}{suf}.csv", dtype={"hesh_varianta": str})
        assert list(t["srez"]) == ["osnovnoj"] * 2 + ["2022_2025"] * 2 + ["2026_01_02"] * 2
        assert list(t["ispolnenie"]) == ["zakrytie_t", "otkrytie_t1"] * 3
        assert (t[t["srez"] == "osnovnoj"]["period_pokazatelej"] == "03.01.2022-03.02.2026").all()
        vd = replace(v, dividendy=div)
        assert (t["hesh_varianta"] == variant.hesh(vd)[:16]).all()                  # хэш — определения (с дивидендами / без), как в KRUG
        pryamo = ps.schitat_variant(ist, vd, ps.VOROTA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
        a, _, _ = srezy.tablicy(vd, pryamo)
        assert len(a) == 6
        for i, row in enumerate(a):
            assert t.loc[i, "srez"] == row["srez"]
            for k in ("S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj", "S1_dohodnost_pct", "S2_prosadka_pct", "korrelyaciya", "sdelok_vsego_S1"):
                pusto = row[k] is None or (isinstance(row[k], float) and np.isnan(row[k]))        # K20: в срезе 2026_01_02 часть показателей пуста
                assert (pd.isna(t.loc[i, k]) if pusto else np.isclose(t.loc[i, k], row[k], rtol=1e-8, equal_nan=True)), (suf, i, k)
        torgovali += t["sdelok_vsego_S1"].sum() + t["sdelok_vsego_S2"].sum()
    assert torgovali > 0                                                                               # вариант торговал: сравнение не пустое


# --- сверка на разработке: 3 бумаги и индекс ---------------------------------------------------------------------------------------

def test_razrabotka_close_osnovnoj_ravno_zakrytiyu_poslednego_bara_osnovnoj_sessii():
    """На данных разработки (≤ 30.12.2021) для SBER, LKOH, MTLR и IMOEX: дневной close `osnovnaya` каждого дня равен закрытию последнего 10-минутного бара
    с началом в [09:50, 19:00) того же дня; дни совпадают; open/high/low/volume — по тем же барам."""
    if not (dannye_tf.KATALOG / "razrabotka" / "bars_10m.parquet").exists():
        pytest.skip("нет out/pravila/razrabotka (сборка K12)")
    b10 = dannye_tf.zagruzit("10m", "razrabotka")
    i10 = dannye_tf.zagruzit_indeks("10m", "razrabotka")
    ist = istochnik(b10, i10)                                           # дневной файл не подан: обращение к нему — ошибка
    chislo_dnej = {}
    for t, df in [(t, b10[t]) for t in ("SBER", "LKOH", "MTLR")] + [("IMOEX", i10)]:
        m = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
        o = df[(m >= 9 * 60 + 50) & (m < 19 * 60)]
        g = o.groupby(o["datetime"].dt.normalize())
        r = ist.indeks("1d", "osnovnaya", "osnovnaya") if t == "IMOEX" else ist.ryad("1d", "osnovnaya", t, False, "osnovnaya")
        ozh = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(), "volume": g["volume"].sum()})
        assert np.array_equal(r.t, ozh.index.values.astype("datetime64[ns]").astype(np.int64)), t
        for a, c in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"), ("v", "volume")):
            assert np.array_equal(getattr(r, a), ozh[c].values.astype(np.float64)), (t, c)
        assert pd.Timestamp(r.t[-1]) <= pd.Timestamp("2021-12-30") and r.n > 1500
        chislo_dnej[t] = r.n
    assert all(n > 1500 for n in chislo_dnej.values())
