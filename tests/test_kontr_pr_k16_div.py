"""K16, поле `dividendy`: известные ответы начисления и поправки цен (ручной счёт), стопы и индикаторы в скорректированных ценах, честность (решения до t не
зависят от выплат после t), быстрый автомат равен медленному, граница разработки/ворот и таблица `dividendy.csv`; мутанты «дивиденд короткой позиции
с плюсом» и «поправка использует выплату на день раньше отсечки» (мутант «индекс дня D виден внутри дня D» — в `test_kontr_pr_k16_baza.py`)."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
import test_kontr_pr_avtomat as TA
from moex_volatility.kontr.pravila import avtomat, avtomat_medl, dividendy, krug, pokazateli_schet as ps, signaly, variant

LOG = math.log
T = "X"
PAKET = Path(avtomat.__file__).resolve().parent
N, G, D = 60, 40, 5.0                      # баров; бар отсечки; дивиденд (руб.)
DATY = pd.bdate_range("2020-01-01", periods=N)
LC = np.datetime64(DATY[G - 1], "D")       # последний день с дивидендом — бар 39, отсечка — бар 40
SOB = [(LC, D)]


def ryady():
    """Закрытия растут на 0,1 в день; на баре 40 гэп вниз ровно на дивиденд (открытие 40 = закрытие 39 − D), дальше цены ниже на D."""
    base = 100.0 + 0.1 * np.arange(N)
    c = base - D * (np.arange(N) >= G)
    o = np.r_[c[0], c[:-1]]
    o[G] = c[G - 1] - D
    return pd.DataFrame({"datetime": DATY, "open": o, "high": np.maximum(o, c) + 0.01, "low": np.minimum(o, c) - 0.01, "close": c,
                         "volume": 1000.0, "sessiya": "den"})


def x_div(df):
    return D / df["close"].iloc[G - 1]


def proverka_korrektirovki():
    """Ответ без кода: цены баров до отсечки умножены на (1 − x), x = D/закрытие бара 39; после — как были; разрыв отсечки пропал; dv[G] = ln(1+x)+ln(1−x)."""
    df = ryady()
    ry = signaly.Ryad(df, "1d", SOB)
    x = x_div(df)
    F = np.where(np.arange(N) < G, 1 - x, 1.0)
    ok = all(np.allclose(getattr(ry, a), df[b].values * F, rtol=0, atol=1e-12) for a, b in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close")))
    ok = ok and np.array_equal(ry.craw, df["close"].values) and abs(ry.c[G - 1] - (df["close"].iloc[G - 1] - D)) < 1e-9
    ok = ok and abs(LOG(ry.o[G] / ry.c[G - 1])) < 1e-12                       # разрыв отсечки в скорректированном ряду исчез
    ok = ok and np.flatnonzero(ry.dv).tolist() == [G] and ry.dv[G] == pytest.approx(LOG(1 + x) + LOG(1 - x))
    return bool(ok)


def test_dividendy_korrektirovka_znanyj_otvet():
    assert proverka_korrektirovki()
    assert signaly.Ryad(ryady(), "1d").dv is None                              # без выплат — ряд прежний (dv нет)
    dni = DATY.values.astype("datetime64[D]")
    assert dividendy.korrektirovka(dni, ryady()["close"].values, [(np.datetime64("2030-01-01"), 1.0)]) == (None, None)   # выплата вне ряда
    with pytest.raises(ValueError):                                            # дивиденд не меньше цены — ошибка данных
        dividendy.korrektirovka(dni, ryady()["close"].values, [(LC, 500.0)])
    F, dv = dividendy.korrektirovka(dni, ryady()["close"].values, SOB + [(LC, 1.0)])      # две выплаты одного дня складываются
    assert F[0] == pytest.approx(1 - 6.0 / 103.9) and dv[G] == pytest.approx(LOG(1 + 6 / 103.9) + LOG(1 - 6 / 103.9))


def test_dividendy_mutant_vyplata_na_den_ranshe_pojman(monkeypatch):
    """Мутант: бар отсечки на один раньше (поправка начинается с бара 39). Правка проходит проверку, мутант — нет."""
    assert proverka_korrektirovki()
    iskhodnaya = dividendy.bar_otsechki
    monkeypatch.setattr(dividendy, "bar_otsechki", lambda dni, lc: iskhodnaya(dni, lc) - 1)
    assert not proverka_korrektirovki()


# --- начисление в автомате --------------------------------------------------------------------------------------------------------

def parametry(e=0, sl=0.0, maxh=0):
    return np.array([e, 0.0, sl, 0.0, maxh, 0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)


def nabor(napr, vhod, vyhod, atr=1.0, ryad=None):
    ry = ryad or signaly.Ryad(ryady(), "1d", SOB)
    sig, vyh = np.zeros(N, np.int8), np.zeros(N, bool)
    sig[vhod] = napr
    vyh[vyhod] = True
    return signaly.Nabor(ry.t, ry.o, ry.h, ry.l, ry.c, np.full(N, atr) if np.isscalar(atr) else atr, sig, np.zeros(N), vyh, np.full(N, np.nan), ry.dv)


def schet_bystro(nab, par):
    pos, g, k, tr = avtomat.zapusk(nab, np.ones(N, bool), 0, N, par)
    return pos, g, tr


def schet_medlenno(nab, par):
    pos, g, k, tr = avtomat_medl.prognat_medlenno(nab.o, nab.h, nab.l, nab.c, nab.atr, nab.sig, nab.vyh, nab.zz, np.ones(N, bool), 0, N, par, nab.dv)
    return pos, g, tr


def ozhidaemoe():
    """(имя, napr, e, бар сигнала входа, бар сигнала выхода, ожидаемый доход на единицу позиции) — по ценам без поправки."""
    df = ryady()
    c, o = df["close"].values, df["open"].values
    L1 = LOG(1 + x_div(df))                                                    # ln(1 + D / закрытие бара 39)
    return [
        ("cherez_otsechku_zakrytie", 1, 0, 35, 45, LOG(c[45] / c[35]) + L1),
        ("cherez_otsechku_otkrytie", 1, 1, 35, 45, LOG(o[46] / o[36]) + L1),
        ("vyhod_na_otkrytii_otsechki", 1, 1, 35, 39, LOG(o[40] / o[36]) + L1),
        ("ne_uderzhivalas_vhod_posle", 1, 0, 40, 45, LOG(c[45] / c[40])),
        ("ne_uderzhivalas_vyhod_do", 1, 0, 30, 38, LOG(c[38] / c[30])),
        ("vhod_na_otkrytii_otsechki", 1, 1, 39, 45, LOG(o[46] / o[40])),
    ]


@pytest.mark.parametrize("imya,napr,e,vh,vy,ozhid", ozhidaemoe(), ids=[x[0] for x in ozhidaemoe()])
@pytest.mark.parametrize("napr_znak", [1, -1], ids=["dlinnaya", "korotkaya"])
@pytest.mark.parametrize("schet", [schet_bystro, schet_medlenno], ids=["bystryj", "medlennyj"])
def test_dividendy_nachislenie_znanyj_otvet(imya, napr, e, vh, vy, ozhid, napr_znak, schet):
    """Длинная получает ln(1+x), короткая платит; позиция, не державшаяся через отсечку, ничего не получает. Доход сделки и сумма по барам совпадают."""
    pos, g, tr = schet(nabor(napr * napr_znak, vh, vy), parametry(e))
    assert g.sum() == pytest.approx(napr_znak * ozhid, abs=1e-12) and len(tr) == 1
    assert tr[0, 2] == pytest.approx(napr_znak * ozhid, abs=1e-12)


def test_dividendy_bez_vyplat_pryezhnij_rezultat():
    """Без таблицы выплат поведение прежнее: dv нет, результат равен прогону без поправок."""
    nab = nabor(1, 35, 45, ryad=signaly.Ryad(ryady(), "1d"))
    assert nab.dv is None
    assert schet_bystro(nab, parametry(0))[1].sum() == pytest.approx(LOG(ryady()["close"].values[45] / ryady()["close"].values[35]))


# --- мутант: дивиденд короткой позиции с плюсом ---------------------------------------------------------------------------------------

def _mutant(fajl, staroe, novoe, medlennyj):
    src = (PAKET / fajl).read_text(encoding="utf-8").replace("cache=True", "cache=False")
    assert src.count(staroe) == 1, staroe
    ns = {}
    exec(compile(src.replace(staroe, novoe), f"<mutant:{fajl}>", "exec"), ns)
    if medlennyj:
        return lambda nab, par: ns["prognat_medlenno"](nab.o, nab.h, nab.l, nab.c, nab.atr, nab.sig, nab.vyh, nab.zz, np.ones(N, bool), 0, N, par, nab.dv)[:2]
    def f(nab, par):
        pos, g, k, tr = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros((N + 2, 4))
        ns["prognat"](nab.o, nab.h, nab.l, nab.c, nab.atr, nab.sig, nab.vyh, nab.zz, np.ones(N, bool), 0, N, par, pos, g, k, tr, nab.dv)
        return pos, g
    return f


@pytest.mark.parametrize("medlennyj,fajl,staroe,novoe", [
    (True, "avtomat_medl.py", "        x = self.p * dv\n", "        x = abs(self.p) * dv\n"),
    (False, "avtomat.py", "            x = p * dv[t]\n", "            x = abs(p) * dv[t]\n")], ids=["medlennyj", "bystryj"])
def test_dividendy_mutant_korotkaya_s_plyusom_pojman(medlennyj, fajl, staroe, novoe):
    imya, napr, e, vh, vy, ozhid = ozhidaemoe()[0]
    f = _mutant(fajl, staroe, novoe, medlennyj)
    pos, g = f(nabor(-1, vh, vy), parametry(e))
    assert g.sum() != pytest.approx(-ozhid, abs=1e-9)                          # мутант считает короткой +ln(1+x) − …: ответ не тот
    assert f(nabor(1, vh, vy), parametry(e))[1].sum() == pytest.approx(ozhid, abs=1e-12)    # на длинной мутант неотличим — ловит именно короткая


# --- стопы и индикаторы в скорректированных ценах --------------------------------------------------------------------------------------

def test_dividendy_stop_v_skorrektirovannyh_cenah():
    """Длинная с бара 35 (закрытие 103,5), стоп 1 ATR = 2. Цены без поправки: гэп отсечки на 98,9 ниже стопа 101,5 — выход по открытию. В скорректированных
    ценах разрыва нет (ATR — в тех же единицах: 2·m), стоп не сработал; позиция держится до бара 45 и получает дивиденд."""
    df, par = ryady(), parametry(0, sl=1.0)
    c, o = df["close"].values, df["open"].values
    syroj = signaly.Ryad(df, "1d")
    pos, g, tr = schet_bystro(nabor(1, 35, 45, atr=2.0, ryad=syroj), par)
    assert g.sum() == pytest.approx(LOG(o[G] / c[35])) and pos[G] == 0                       # стоп по гэпу открытия
    kor = signaly.Ryad(df, "1d", SOB)
    m = 1 - x_div(df)
    for schet in (schet_bystro, schet_medlenno):
        pos, g, tr = schet(nabor(1, 35, 45, atr=2.0 * np.where(np.arange(N) < G, m, 1.0), ryad=kor), par)
        assert pos[G] == 1 and pos[44] == 1 and pos[45] == 0
        assert g.sum() == pytest.approx(LOG(c[45] / c[35]) + LOG(1 + x_div(df)), abs=1e-12)


def stsenarij_z():
    base = 100.0 + 0.3 * np.sin(0.9 * np.arange(N))
    df = ryady().assign(close=lambda d: base - D * (np.arange(N) >= G))
    o = np.r_[df["close"].iloc[0], df["close"].values[:-1]]
    o[G] = df["close"].iloc[G - 1] - D
    df["open"], df["high"], df["low"] = o, np.maximum(o, df["close"]) + 0.01, np.minimum(o, df["close"]) - 0.01
    return df


def test_dividendy_signal_ne_voznikaet_ot_gepa_otsechki():
    """На ценах без поправки гэп отсечки (−5 при шуме 0,3) даёт z(G) ≪ −2 и ложный вход; на скорректированных z остаётся в пределах шума."""
    df = stsenarij_z()
    ist = signaly.Istochnik(lambda tf: {T: df}, lambda tf: df, {T: SOB})
    p = variant.iz_slovarya({"id": "t", "S1": {"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5}},
                             "S2": {"vyhod": {"max_bar": 5}}, "dividendy": True}).S1
    syroj, kor = signaly.gotovit(ist, T, "S1", p, False), signaly.gotovit(ist, T, "S1", p, True)
    assert syroj.zz[G] < -2.5 and syroj.sig[G] == 1
    assert np.abs(kor.zz[25:50]).max() < 2.0 and not kor.sig[25:50].any()
    assert kor.dv is not None and kor.dv[G] != 0 and syroj.dv is None
    assert np.allclose(kor.c, signaly.Ryad(df, "1d", SOB).c) and np.allclose(kor.atr[20:], ist.ryad("1d", "osnovnaya", T, True).kesh(("atr", 14), lambda: None)[20:])


# --- G4: честность ---------------------------------------------------------------------------------------------------------------

def _istochnik_sluchajnyj(sobytiya, n=520, seed=11):
    b = S.bary_1d(n, seed, bumagi=("AFLT",))
    return signaly.Istochnik(lambda tf: b, lambda tf: S.indeks_1d(n), {"AFLT": sobytiya}), b["AFLT"]


def test_dividendy_chestnost_reshenie_ne_zavisit_ot_budushchih_vyplat():
    """Решения (сигнал, выход, z, сила, ATR/цена) и сделки до бара t одинаковы с выплатами после t и без них; цены при этом отличаются на множитель."""
    df0 = S.bary_1d(520, 11, bumagi=("AFLT",))["AFLT"]
    dni = df0["datetime"].values.astype("datetime64[D]")
    c = df0["close"].values
    proshlye = [(dni[g - 1], 0.03 * c[g - 1]) for g in (120, 300)]
    budushchie = [(dni[g - 1], 0.04 * c[g - 1]) for g in (380, 450)]
    t = 350
    p = variant.iz_slovarya({"id": "t", "S1": {"vhod": {"okno": 10, "porog": 1.0}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.4}, "max_bar": 6,
                                                                                              "stop_atr": 1.5, "atr_okno": 14}},
                             "S2": {"vyhod": {"max_bar": 5}}, "dividendy": True}).S1
    a = signaly.gotovit(_istochnik_sluchajnyj(proshlye)[0], "AFLT", "S1", p, True)
    b = signaly.gotovit(_istochnik_sluchajnyj(proshlye + budushchie)[0], "AFLT", "S1", p, True)
    s = slice(0, t + 1)
    assert not np.allclose(a.c[s], b.c[s], rtol=1e-6)                         # цены прошлого сдвинуты будущими выплатами (множитель), …
    assert np.array_equal(a.sig[s], b.sig[s]) and np.array_equal(a.vyh[s], b.vyh[s])           # … а решения те же
    assert np.allclose(a.zz[s], b.zz[s], rtol=1e-9, atol=1e-12, equal_nan=True) and np.allclose(a.sila[s], b.sila[s], rtol=1e-9, atol=1e-12)
    assert np.allclose(a.atr[s] / a.c[s], b.atr[s] / b.c[s], rtol=1e-9, equal_nan=True)
    assert (a.sig[s] != 0).sum() > 15
    par = parametry(0, sl=1.5, maxh=6)
    ra = avtomat.zapusk(a, np.ones(len(a.c), bool), 0, t + 1, par)
    rb = avtomat.zapusk(b, np.ones(len(b.c), bool), 0, t + 1, par)
    assert np.array_equal(ra[0][s], rb[0][s]) and np.allclose(ra[1][s], rb[1][s], atol=1e-12) and len(ra[3]) == len(rb[3]) > 5
    assert np.allclose(ra[3][:, 2], rb[3][:, 2], atol=1e-12)


@pytest.mark.parametrize("tf", ["10m", "1h", "4h", "1d"])
def test_dividendy_vse_tf_pervyj_bar_posle_last_cum(tf):
    """Поправка по каждому ТФ: бары до первого бара с датой > last_cum умножены на одну константу (1 − x), остальные не тронуты; x по закрытию
    предыдущего бара этого ряда."""
    b10 = S.bary_10m(dney=8, start="2019-03-04", bumagi=("AFLT",), sigma=0.003)
    tfd = S.vse_tf(b10)
    lc = np.datetime64("2019-03-07")
    sob = [(lc, 1.0)]
    ist = signaly.Istochnik(lambda tf_: tfd[tf_], lambda tf_: tfd[tf_]["AFLT"], {"AFLT": sob})
    syroj, kor = ist.ryad(tf, "vse", "AFLT"), ist.ryad(tf, "vse", "AFLT", True)
    dni = pd.to_datetime(syroj.t).values.astype("datetime64[D]")
    g = int(np.flatnonzero(dni > lc)[0])
    x = 1.0 / syroj.c[g - 1]
    assert np.allclose(kor.c[:g] / syroj.c[:g], 1 - x) and np.array_equal(kor.c[g:], syroj.c[g:]) and np.array_equal(kor.v, syroj.v)
    assert dni[g - 1] <= lc < dni[g] and kor.dv[g] != 0 and np.count_nonzero(kor.dv) == 1


# --- граница разработки/ворот и таблица --------------------------------------------------------------------------------------------

def test_dividendy_zagruzka_granica_razrabotki_i_vorot():
    dev, vor = dividendy.zagruzit("2021-12-30"), dividendy.zagruzit("2026-02-03")
    vse_dev = [(t, lc) for t, v in dev.items() for lc, _ in v]
    assert len(vse_dev) >= 150 and max(lc for _, lc in vse_dev) < np.datetime64("2021-12-30")
    assert sum(len(v) for v in vor.values()) > len(vse_dev) + 50
    assert all(lc < np.datetime64("2026-02-03") for v in vor.values() for lc, _ in v)
    assert all(vor[t][: len(dev[t])] == dev[t] for t in dev)                   # ворота — тот же файл, продолженный по времени
    with pytest.raises(ValueError):
        dividendy.zagruzit("2026-03-02")


def test_dividendy_fajl_net_dat_posle_granicy_i_tolko_17_bumag(tmp_path):
    t = pd.read_csv(dividendy.CSV, dtype=str)
    assert (pd.to_datetime(t["record_date"]) < pd.Timestamp("2026-03-02")).all() and (pd.to_datetime(t["last_cum_date"]) < pd.Timestamp("2026-03-02")).all()
    assert set(t["ticker"]) <= set(variant.BUMAGI) and set(t["godna_korr"]) <= {"0", "1"}
    assert (pd.to_datetime(t["last_cum_date"]) < pd.to_datetime(t["record_date"])).all()
    vt = t[t["ticker"] == "VTBR"]
    assert (vt[vt["record_date"] < "2024-07-15"]["mnozhitel_ceny"] == "5000").all() and (vt[vt["record_date"] >= "2024-07-15"]["mnozhitel_ceny"] == "1").all()
    assert np.allclose(t["dps_rub"].astype(float) * t["mnozhitel_ceny"].astype(float), t["dps_v_cenah"].astype(float), rtol=1e-8)
    # строки с датой ≥ 2026-03-02 и негодные (godna_korr = 0) не загружаются, даже если попали в файл
    p = tmp_path / "d.csv"
    t2 = pd.concat([t.head(3), pd.DataFrame([{**t.iloc[0], "record_date": "2026-03-05", "last_cum_date": "2026-03-04"},
                                             {**t.iloc[1], "godna_korr": "0", "last_cum_date": "2018-01-09"}])])
    t2.to_csv(p, index=False)
    r = dividendy.zagruzit("2026-02-03", p)
    assert sum(len(v) for v in r.values()) == 3 and all(lc < np.datetime64("2026-03-02") for v in r.values() for lc, _ in v)


def test_dividendy_istochnik_granica_i_otkaz_bez_tablicy(monkeypatch):
    """krug.istochnik читает таблицу лениво и по границе разработки; ворота передают свою; источник без таблицы отказывает варианту с dividendy."""
    vyzovy = []
    monkeypatch.setattr(dividendy, "zagruzit", lambda konec, put=None: vyzovy.append(str(pd.Timestamp(konec).date())) or {"AFLT": []})
    ist = krug.istochnik(lambda tf: {}, lambda tf: None)
    assert vyzovy == [] and ist.sobytiya("AFLT") == [] and vyzovy == ["2021-12-30"]
    krug.istochnik(lambda tf: {}, lambda tf: None, pd.Timestamp("2026-02-03")).sobytiya("AFLT")
    assert vyzovy == ["2021-12-30", "2026-02-03"]
    with pytest.raises(ValueError, match="dividendy"):
        S.istochnik_1d(60, 1).sobytiya("AFLT")


RAZR = Path(__file__).resolve().parents[1] / "moex_volatility" / "kontr" / "out" / "pravila" / "razrabotka" / "bars_1d.parquet"


@pytest.mark.skipif(not RAZR.exists(), reason="нет данных разработки K12")
def test_dividendy_otsechka_na_dannyh_razrabotki():
    """На дневных барах разработки (≤ 2021-12-30) в первый день без дивиденда открытие ниже закрытия предыдущего бара примерно на дивиденд: медиана доли
    (закрытие₋₁ − открытие)/D в 0,6…1,0, у 80 % выплат — в 0,3…1,7; день за днём раньше/позже доля около нуля. Расчёт дат — T+2 по календарю торгов."""
    from moex_volatility.kontr.pravila import dannye_tf
    bary, tablica = dannye_tf.zagruzit("1d", "razrabotka"), dividendy.zagruzit("2021-12-30")
    doli, doli_ryadom = [], []
    for t, sobytiya in tablica.items():
        d = bary[t].sort_values("datetime").reset_index(drop=True)
        dni = d["datetime"].values.astype("datetime64[D]")
        for lc, dd in sobytiya:
            g = dividendy.bar_otsechki(dni, lc)
            if g < 2 or g + 2 >= len(d) or d["datetime"].iloc[g] < pd.Timestamp("2015-03-27"):
                continue
            doli.append((d["close"].iloc[g - 1] - d["open"].iloc[g]) / dd)
            doli_ryadom += [(d["close"].iloc[h - 1] - d["open"].iloc[h]) / dd for h in (g - 1, g + 1)]
    doli, doli_ryadom = np.array(doli), np.array(doli_ryadom)
    assert len(doli) >= 160 and 0.6 <= np.median(doli) <= 1.0 and np.mean((doli > 0.3) & (doli < 1.7)) >= 0.8
    assert abs(np.median(doli_ryadom)) < 0.1                                   # в соседние дни такого падения нет: день отсечки определён верно


# --- быстрый автомат равен медленному с поправкой, весь расчёт --------------------------------------------------------------------------

def test_dividendy_bystryj_raven_medlennomu():
    rng = np.random.default_rng(777)
    otlichiya = 0
    for i in range(220):
        scen = TA.sluchajnyj(rng, int(rng.integers(40, 300)))
        n = len(scen[3])
        dv = np.where(rng.random(n) < 0.06, rng.normal(0, 0.04, n), 0.0)
        a, b, p = int(rng.integers(0, 10)), int(rng.integers(n // 2, n + 1)), TA.sluchajnye_parametry(rng)
        pos, g, k, tr = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n + 2, 4))
        m = avtomat.prognat(*scen, a, b, p, pos, g, k, tr, dv)
        y = avtomat_medl.prognat_medlenno(*scen, a, b, p, dv)
        for u, v, imya in zip((pos, g, k, tr[:m]), y, ("pos", "gross", "kom", "sdelki")):
            assert u.shape == v.shape and np.array_equal(u, v), (i, imya)
        bez = TA.bystro(scen, a, b, p)
        otlichiya += int(not np.array_equal(g, bez[1]))
    assert otlichiya > 50                                                      # поправка в сценариях содержательна


def _variant_div(div):
    s = {"vhod": {"okno": 10, "porog": 1.0}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.4}, "max_bar": 6, "stop_atr": 1.5}}
    return variant.iz_slovarya({"id": "d", "S1": s, "S2": {**s, "vyhod": {"srednyaya": {"tip": "peresechenie"}, "max_bar": 6}}, "dividendy": div})


def test_dividendy_raschet_varianta_s_tablicej_i_bez():
    """Целиком расчёт варианта: dividendy=false не зависит от таблицы; dividendy=true без выплат равен false; с выплатами числа отличаются."""
    n = 1300
    b = S.bary_1d(n, 21)
    dni = b["AFLT"]["datetime"].values.astype("datetime64[D]")
    sob = {t: [(dni[g - 1], 0.04 * b[t]["close"].iloc[g - 1]) for g in (300, 640, 980, 1200)] for t in ("AFLT", "SBER", "LKOH", "TATN", "MGNT")}
    per = ps.Period(pd.Timestamp("2015-03-27"), pd.Timestamp("2019-03-29"), pd.Timestamp("2015-03-27"), 2)
    kw = dict(per=per, stavka_fn=S.stavka_const, es=(0, 1))

    def rez(div, tablica):
        ist = signaly.Istochnik(lambda tf: b, lambda tf: S.indeks_1d(n), tablica)
        return ps.schitat_variant(ist, _variant_div(div), **kw)
    r_false = rez(False, sob)
    r_net = rez(False, {})
    r_true_pusto = rez(True, {})
    r_true = rez(True, sob)
    for e in (0, 1):
        for sid in ("S1", "S2"):
            for u, v in ((r_false, r_net), (r_false, r_true_pusto)):
                assert np.array_equal(getattr(u[e], sid).sdelki, getattr(v[e], sid).sdelki)
                assert all(getattr(u[e], sid).shest[k] == getattr(v[e], sid).shest[k] for k in getattr(v[e], sid).shest)
    assert any(getattr(r_true[e], sid).shest["dohodnost_pct"] != getattr(r_false[e], sid).shest["dohodnost_pct"] for e in (0, 1) for sid in ("S1", "S2"))
