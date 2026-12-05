"""G1: каждое поле списка владельца — тест с известным ответом (сигналы S1/S2 на построенных рядах, ручной счёт).

Базовый ряд: 25 баров по 100, на баре 25 закрытие 90 (z = (90 − 99,5)/√5 ≈ −4,25 при окне 20), дальше 100. Ожидаемые сигналы считаются отдельно
от кода (`z_ruchnoj`).
"""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.pravila import indikatory as ik, signaly, variant

T = "X"


def kadry_1d(close, vol=None, n0="2020-01-01"):
    c = np.asarray(close, float)
    d = pd.bdate_range(n0, periods=len(c))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"datetime": d, "open": o, "high": np.maximum(o, c) + 0.01, "low": np.minimum(o, c) - 0.01, "close": c,
                         "volume": np.full(len(c), 1000.0) if vol is None else np.asarray(vol, float), "sessiya": "den"})


def ist(frames, indeks=None):
    """frames: {tf: DataFrame одной бумаги}; indeks: {tf: DataFrame}."""
    return signaly.Istochnik(lambda tf: {T: frames[tf]}, lambda tf: (indeks or {})[tf])


def pravila(**kw):
    d = {"id": "t", "S1": kw.get("S1", {}), "S2": kw.get("S2", {})}
    return variant.iz_slovarya(d)


BAZA = np.r_[np.full(25, 100.0), 90.0, np.full(14, 100.0)]
VYH = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5}


def z_ruchnoj(c, w, t):
    x = np.asarray(c[t - w + 1:t + 1], float)
    return (c[t] - x.mean()) / x.std(ddof=1)


def sig(p, sid="S1", close=BAZA, **kw):
    pp = variant.iz_slovarya({"id": "t", "S1": {**p, "vyhod": p.get("vyhod", VYH)}, "S2": {**p, "vyhod": p.get("vyhod", VYH)}})
    return signaly.gotovit(ist({"1d": kadry_1d(close, **kw)}), T, sid, getattr(pp, sid))


def test_s1_okno_i_porog():
    assert z_ruchnoj(BAZA, 20, 25) == pytest.approx(-4.2485, abs=1e-3)
    n = sig({"vhod": {"okno": 20, "porog": 2.0}})
    assert list(np.flatnonzero(n.sig)) == [25] and n.sig[25] == 1
    assert n.zz[25] == pytest.approx(z_ruchnoj(BAZA, 20, 25))
    assert not sig({"vhod": {"okno": 20, "porog": 5.0}}).sig.any()            # порог выше |z| — сигнала нет
    assert list(np.flatnonzero(sig({"vhod": {"okno": 10, "porog": 2.0}}).sig))[0] == 25   # окно 10: тот же бар, сигнал есть


def test_s2_polosa_vklyuchaet_granicu():
    """S2: вход при close <= средняя − k·σ; ровно на границе полосы вход есть, у S1 (строго z < −порог) нет."""
    c = np.r_[np.full(25, 100.0), 90.0, np.full(14, 100.0)]
    m, s = 99.5, np.sqrt(5.0)
    k = (m - 90.0) / s                                        # граница полосы ровно на закрытии
    assert sig({"vhod": {"okno": 20, "porog": k}}, "S2", c).sig[25] == 1
    assert sig({"vhod": {"okno": 20, "porog": k * 1.001}}, "S2", c).sig[25] == 0
    assert sig({"vhod": {"okno": 20, "porog": k * 0.999}}, "S1", c).sig[25] == 1


def test_s2_vyhod_peresecheniem_sredney_odin_raz():
    n = sig({"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {"srednyaya": {"tip": "peresechenie"}, "max_bar": 9}}, "S2")
    assert list(np.flatnonzero(n.vyh)) == [26]                  # бар 26: закрытие вернулось к средней (100 > 99,5)


def test_vyhod_z_i_net_i_doliya():
    n = sig({"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}}})
    assert n.vyh[26] and not n.vyh[25] and n.vyh[30] and not n.vyh[10]       # до заполнения окна (бар 10) z не определена — выхода нет
    n = sig({"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {"srednyaya": {"tip": "net"}, "max_bar": 5}})
    assert not n.vyh.any()
    n = sig({"vhod": {"okno": 20, "porog": 2.0}, "vyhod": {"srednyaya": {"tip": "doliya", "doliya": 0.5}}})
    assert not n.vyh.any() and n.zz[25] == pytest.approx(z_ruchnoj(BAZA, 20, 25))      # доля пути — внутри автомата по zz


def test_napravleniya_dlinnye_ubiraet_korotkie():
    c = np.r_[np.full(25, 100.0), 110.0, np.full(14, 100.0)]
    assert sig({"vhod": {"okno": 20, "porog": 2.0}}, close=c).sig[25] == -1
    assert not sig({"vhod": {"okno": 20, "porog": 2.0}, "napravleniya": "dlinnye"}, close=c).sig.any()
    assert sig({"vhod": {"okno": 20, "porog": 2.0}, "napravleniya": "dlinnye"}, close=BAZA).sig[25] == 1


def test_razvorot_vhod_posle_bara_obratno_k_sredney():
    c = BAZA.copy()
    c[26] = 92.0                                              # бар 26 закрылся выше бара 25 (90): разворот есть → вход на баре 26
    n = sig({"vhod": {"okno": 20, "porog": 2.0, "razvorot": True}}, close=c)
    assert n.sig[25] == 0 and n.sig[26] == 1                  # на самом бару отклонения входа нет (без разворота он был бы)
    assert sig({"vhod": {"okno": 20, "porog": 2.0}}, close=c).sig[25] == 1
    c2 = BAZA.copy()
    c2[26] = 88.0                                             # закрылся ниже — разворота нет, входа нет
    assert sig({"vhod": {"okno": 20, "porog": 2.0, "razvorot": True}}, close=c2).sig[26] == 0


def test_dop_rezhim_vol_i_serija_cvetov():
    # серия цветов: для длинной нужно >= k красных из n последних; на баре 25 красный лишь один
    assert not sig({"vhod": {"okno": 20, "porog": 2.0}, "dop": {"serija": {"n": 5, "k": 3}}}).sig.any()
    assert sig({"vhod": {"okno": 20, "porog": 2.0}, "dop": {"serija": {"n": 5, "k": 1}}}).sig[25] == 1
    c = np.r_[np.full(21, 100.0), 99.0, 98.0, 97.0, 96.0, 90.0, np.full(14, 100.0)]     # четыре красных подряд перед баром 25
    k = {"vhod": {"okno": 20, "porog": 2.0}, "dop": {"serija": {"n": 5, "k": 3}}}
    assert sig(k, close=c).sig[25] == 1
    # режим волатильности ATR14/SMA50(ATR14) < порога: до 50 баров истории SMA50 нет → фильтр закрывает вход
    assert not sig({"vhod": {"okno": 20, "porog": 2.0}, "dop": {"rezhim_vol_max": 1.2}}).sig.any()


def _atr_ruchnoj(n, w, h, l, c):
    tr = [h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, n)]
    return np.array([np.mean(tr[i - w + 1:i + 1]) if i >= w - 1 else np.nan for i in range(n)])


def test_atr_okno_i_rezhim_volatilnosti_polozhitelnyj():
    c = np.r_[np.full(100, 100.0), 90.0, np.full(19, 100.0)]
    k = {"vhod": {"okno": 20, "porog": 2.0}}
    n = sig({**k, "vyhod": {**VYH, "atr_okno": 5}}, close=c)
    d = kadry_1d(c)
    assert np.allclose(n.atr[5:], _atr_ruchnoj(len(c), 5, d["high"].values, d["low"].values, c)[5:])       # ATR(5): среднее TR за 5 баров
    a14 = _atr_ruchnoj(len(c), 14, d["high"].values, d["low"].values, c)
    a50 = np.array([np.mean(a14[i - 49:i + 1]) if i >= 63 else np.nan for i in range(len(c))])
    vr = a14[100] / a50[100]
    assert vr > 1.2                                                        # на баре обвала ATR выше своей средней (счёт отдельно)
    assert sig({**k, "dop": {"rezhim_vol_max": vr * 1.001}}, close=c).sig[100] == 1
    assert sig({**k, "dop": {"rezhim_vol_max": vr * 0.999}}, close=c).sig[100] == 0


def test_sila_z_i_vyhod():
    k = {"vhod": {"okno": 20, "porog": 2.0}}
    z = z_ruchnoj(BAZA, 20, 25)
    assert sig({**k, "otbor": {"sila": "z"}}).sila[25] == pytest.approx(abs(z))
    assert sig({**k, "otbor": {"sila": "vyhod"}}).sila[25] == pytest.approx(abs(z) - 2.0)
    assert sig({**k, "otbor": {"sila": "vyhod"}}, "S2").sila[25] == pytest.approx(abs(z) - 2.0)


def test_obem_min_max_oborot():
    v = np.full(40, 1000.0)
    k = {"vhod": {"okno": 20, "porog": 2.0}}
    v1 = v.copy(); v1[25] = 100.0          # объём бара 10 % от средней: «не меньше 0,5 средней» закрывает вход
    assert not sig({**k, "obem": {"min_obem": {"okno": 20, "doli": 0.5}}}, vol=v1).sig.any()
    assert sig({**k, "obem": {"min_obem": {"okno": 20, "doli": 0.05}}}, vol=v1).sig[25] == 1
    v2 = v.copy(); v2[25] = 5000.0         # «истощение»: объём бара < доли·средней; 5000 против средней ≈ 1200 закрывает вход
    assert not sig({**k, "obem": {"max_obem": {"okno": 5, "doli": 1.0}}}, vol=v2).sig.any()
    assert sig({**k, "obem": {"max_obem": {"okno": 5, "doli": 10.0}}}, vol=v2).sig[25] == 1
    # оборот: средний close·volume за 20 баров ≈ 99 500 · 1000/ ... → порог выше закрывает, ниже — пускает
    assert not sig({**k, "obem": {"oborot": {"okno": 20, "min_rub": 1.0e9}}}).sig.any()
    assert sig({**k, "obem": {"oborot": {"okno": 20, "min_rub": 1.0e4}}}).sig[25] == 1


def test_trend_po_trendu_i_bez_trenda():
    # растущий ряд с провалом: цена выше длинной средней — «по тренду» пускает длинную, «против» (short по тренду вниз) нет
    t = np.arange(120)
    c = 100 + 0.5 * t
    c[100] -= 12.0                       # откат вверх-тренда: z = −2,11, закрытие 138 выше SMA50 = 137,51 (счёт отдельно)
    k = {"vhod": {"okno": 20, "porog": 2.0}}
    n0 = sig(k, close=c)
    assert n0.sig[100] == 1
    assert sig({**k, "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 50}}, close=c).sig[100] == 1          # цена выше SMA50
    assert sig({**k, "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 50, "naklon": True}}, close=c).sig[100] == 1
    cn = 220 - 0.5 * t                   # нисходящий тренд: длинная против тренда запрещена, короткая по тренду разрешена
    cn[100] -= 12.0
    assert sig(k, close=cn).sig[100] == 1
    assert sig({**k, "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 50}}, close=cn).sig[100] == 0
    cs = 220 - 0.5 * t
    cs[100] += 12.0                      # всплеск вверх в нисходящем тренде — короткая; цена ниже SMA50 → по тренду вниз разрешена
    assert sig(k, close=cs).sig[100] == -1 and sig({**k, "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 50}}, close=cs).sig[100] == -1
    # ADX: у линейного тренда высокий (выше 25) → «bez_trenda» закрывает вход, порог 100 пускает
    adx = ik.adx(kadry_1d(c)["high"].values, kadry_1d(c)["low"].values, c, 14)
    assert adx[100] > 25
    assert sig({**k, "trend": {"rezhim": "bez_trenda", "tf": "1d", "adx_porog": 25.0}}, close=c).sig[100] == 0
    assert sig({**k, "trend": {"rezhim": "bez_trenda", "tf": "1d", "adx_porog": 100.0}}, close=c).sig[100] == 1


def test_adx_raven_adx_dissertacii():
    from moex_volatility.kontr.pravila import avtomat  # noqa: F401  (импорт numba-модуля до загрузки кода диссертации)
    from moex_volatility.kontr import pozicii_a
    swf, _ = pozicii_a.zagruzit_kod()
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(400)))
    h, l = c * 1.005, c * 0.995
    a1, a2 = ik.adx(h, l, c, 14), swf.calc_adx(h, l, c, 14)
    assert np.array_equal(np.isnan(a1), np.isnan(a2)) and np.allclose(a1[~np.isnan(a1)], a2[~np.isnan(a2)], atol=1e-10)


def test_rynok_indeks_vyshe_nizhe():
    n = len(BAZA)
    rost = kadry_1d(np.linspace(1000, 1400, n))                # индекс всё время выше своей средней
    pad = kadry_1d(np.linspace(1400, 1000, n))                 # ниже
    k = {"vhod": {"okno": 20, "porog": 2.0}}
    for ind, vyshe, nizhe in ((rost, 1, 0), (pad, 0, 1)):
        a = signaly.gotovit(ist({"1d": kadry_1d(BAZA)}, {"1d": ind}), T, "S1",
                            variant.iz_slovarya({"id": "t", "S1": {**k, "vyhod": VYH, "rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 10}}, "S2": {"vyhod": VYH}}).S1)
        b = signaly.gotovit(ist({"1d": kadry_1d(BAZA)}, {"1d": ind}), T, "S1",
                            variant.iz_slovarya({"id": "t", "S1": {**k, "vyhod": VYH, "rynok": {"rezhim": "nizhe", "tf": "1d", "okno": 10}}, "S2": {"vyhod": VYH}}).S1)
        assert (a.sig[25], b.sig[25]) == (vyshe, nizhe)


def chasovye(close_dnya):
    """Часовые бары (4 за день, 10:00–13:00, закрытие = значение дня на последнем) и дневные из них; индекс — список дат."""
    d = pd.bdate_range("2020-01-01", periods=len(close_dnya))
    rows, dn = [], []
    for dat, c in zip(d, close_dnya):
        for h in range(4):
            cc = c if h == 3 else 100.0
            rows.append((dat + pd.Timedelta(hours=10 + h), cc))
        dn.append((dat, c))
    h1 = pd.DataFrame(rows, columns=["datetime", "close"])
    h1["open"] = h1["close"].shift(1).fillna(h1["close"])
    h1["high"] = np.maximum(h1["open"], h1["close"]) + 0.01
    h1["low"] = np.minimum(h1["open"], h1["close"]) - 0.01
    h1["volume"], h1["sessiya"] = 1000.0, "osnovnaya"
    d1 = kadry_1d(close_dnya)
    return h1[["datetime", "open", "high", "low", "close", "volume", "sessiya"]], d1


def test_tf_signala_starshij_vidno_posle_zakrytiya():
    """Сигнал на дневных барах, вход на часовых (правило K14, T2 — дневной бар включает вечернюю сессию): сигнал дня 25 виден барам входа
    только с первого часового бара дня 26 и живёт весь день 26 (до первого бара дня 27, когда известен дневной бар 26)."""
    h1, d1 = chasovye(BAZA)
    p = variant.iz_slovarya({"id": "t", "S1": {"tf_signala": "1d", "tf_vhoda": "1h", "vhod": {"okno": 20, "porog": 2.0}, "vyhod": VYH}, "S2": {"vyhod": VYH}}).S1
    n = signaly.gotovit(ist({"1h": h1, "1d": d1}), T, "S1", p)
    ix = np.arange(len(h1))
    den = (h1["datetime"].dt.normalize() == d1["datetime"][25]).values
    sled = (h1["datetime"].dt.normalize() == d1["datetime"][26]).values
    assert list(ix[n.sig != 0]) == list(ix[sled])
    # ни на одном часовом баре дня 25, включая последний, сигнала нет (дневной бар дня 25 ещё не известен)
    assert not n.sig[ix[den]].any()
    # на первом баре дня 27 известен дневной бар 26 (z вернулся) → сигнала нет
    assert n.sig[ix[(h1["datetime"].dt.normalize() == d1["datetime"][27]).values][0]] == 0


def test_sessii_osnovnaya_otbrasyvaet_utro_i_vecher():
    t = pd.date_range("2020-01-06 08:00", periods=60, freq="10min")
    ses = np.where(t.hour * 60 + t.minute < 590, "utro", np.where(t.hour * 60 + t.minute < 1140, "osnovnaya", "vecher"))
    df = pd.DataFrame({"datetime": t, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0, "sessiya": ses})
    i = signaly.Istochnik(lambda tf: {T: df}, lambda tf: df)
    assert i.ryad("10m", "vse", T).n == 60 and i.ryad("10m", "osnovnaya", T).n == int((ses == "osnovnaya").sum()) < 60
    assert i.ryad("1d", "osnovnaya", T).n == 60          # у дневных бар фильтр сессий не применяется


def test_izvestnyj_chasy_v_4h():
    s_vh = pd.to_datetime(["2020-01-06 10:00", "2020-01-06 11:00", "2020-01-06 12:00", "2020-01-06 13:00", "2020-01-06 14:00"]).values.astype("int64")
    s_sg = pd.to_datetime(["2020-01-06 10:00", "2020-01-06 14:00"]).values.astype("int64")
    idx, zav = ik.izvestnyj(s_vh, s_sg)
    assert list(idx) == [-1, -1, -1, 0, 1] and list(zav) == [False, False, False, True, True]
    idx2, zav2 = ik.izvestnyj(s_vh, s_vh)
    assert list(idx2) == [0, 1, 2, 3, 4] and zav2.all()
