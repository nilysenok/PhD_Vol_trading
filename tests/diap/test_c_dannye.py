"""Ц1: данные этапа «Ц» (Т1.1–Т1.4, Т1.8, Т1.12 контракта `C_KONTRAKT.md`, раздел 5). Синтетические файлы в tmp_path с настоящей схемой;
настоящих файлов проекта (и периода проверки) тест не читает, в сеть не ходит."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))
import c_dannye as C  # noqa: E402
import c_urovni as U  # noqa: E402

TK = ["AAA", "BBB"]
DNI_R = list(pd.bdate_range("2021-12-20", "2022-01-10"))  # через границу разработки
DNI_V = list(pd.bdate_range("2026-01-26", "2026-02-10"))  # через границу 03.02.2026
DNI_ALL = DNI_R + DNI_V


def _dlinnaya(tickers, dni, chasy=range(10, 19), minuty=(0,), seed=0):
    """Длинная таблица баров (ticker, vremya, open…volume): случайное блуждание, high ≥ max(open, close), low ≤ min."""
    rng = np.random.default_rng(seed)
    rows = []
    for tk in tickers:
        c = 100.0 + 10 * rng.random()
        for d in dni:
            for h in chasy:
                for m in minuty:
                    o, c = c, c * (1 + rng.normal(0, 0.003))
                    rows.append((tk, pd.Timestamp(d) + pd.Timedelta(hours=h, minutes=m), o, max(o, c) * (1 + abs(rng.normal(0, 0.001))),
                                 min(o, c) * (1 - abs(rng.normal(0, 0.001))), c, int(rng.integers(100, 1000))))
    return pd.DataFrame(rows, columns=C.BAZA)


def _imoex_ryad(dni, start=3000.0):
    return pd.Series(start + np.arange(len(dni), dtype=float), index=pd.DatetimeIndex(dni), name="close")


def _zapisat_imoex(put, dni, kruglye=True):
    """Свечи IMOEX: 10:00 и 18:40 (закрытие дня = 18:40) плюс вечерние 19:00 и 23:40 с другими закрытиями; `begin` — строка."""
    rows = []
    for i, d in enumerate(dni):
        for hh, mm, c in ((10, 0, 3000.0 + i - 5), (18, 40, 3000.0 + i), (19, 0, 9999.0), (23, 40, 8888.0)):
            t = pd.Timestamp(d) + pd.Timedelta(hours=hh, minutes=mm)
            rows.append({"begin": t.strftime("%Y-%m-%d %H:%M:%S"), "end": (t + pd.Timedelta(minutes=9, seconds=59)).strftime("%Y-%m-%d %H:%M:%S"),
                         "open": c, "close": c, "high": c + 1, "low": c - 1, "value": 1.0, "volume": 0})
    pd.DataFrame(rows).to_parquet(put)


def _zapisat_stavki(tmp):
    """csv основного ряда (шаги 2017-12-18 … 2026-02-06 — последний позже границы) и дневной ряд ЦБ (после 17.12.2017 значения другие)."""
    f = tmp / "stavka.csv"
    f.write_text("data_vstupleniya,stavka_pct,istochnik\n2017-12-18,7.75,t\n2021-12-27,8.5,t\n2022-01-03,9.0,t\n2026-02-06,16.0,t\n", encoding="utf-8")
    dat = pd.date_range("2017-11-01", "2018-01-31", freq="D")
    znach = np.where(dat < pd.Timestamp("2017-11-06"), 8.25, np.where(dat < pd.Timestamp("2017-12-18"), 8.0, 9.99))
    pd.DataFrame({"date": dat, "value": znach, "ticker": "KEY_RATE_CBR"}).to_parquet(tmp / "cbr.parquet")
    return f, tmp / "cbr.parquet"


def _sozdat(tmp, tf="H1", dni=None, tickers=TK, seed=0):
    """Синтетические входы в `tmp`; возвращает словарь `puti`. H1 — один файл, M10 — файл на бумагу (с 09:50, 06:50…23:40)."""
    dni = DNI_ALL if dni is None else dni
    tmp.mkdir(parents=True, exist_ok=True)
    puti = {"imoex": tmp / "IMOEX.parquet", "kesh": tmp / "kesh", "msp": tmp / "msp.parquet"}
    puti["stavka"], puti["stavka_cbr"] = _zapisat_stavki(tmp)
    _zapisat_imoex(puti["imoex"], dni)
    if tf == "H1":
        x = _dlinnaya(tickers, dni, seed=seed).rename(columns={"vremya": "datetime"})
        x.to_parquet(tmp / "h1.parquet")
        puti["H1"] = tmp / "h1.parquet"
    else:
        (tmp / "m10").mkdir(exist_ok=True)
        for i, tk in enumerate(tickers):
            y = _dlinnaya([tk], dni, chasy=range(6, 24), minuty=range(0, 60, 10), seed=seed + i).drop(columns="ticker")
            y.rename(columns={"vremya": "timestamp"}).to_parquet(tmp / "m10" / ("%s.parquet" % tk))
        puti["M10"] = tmp / "m10"
    return puti


def _zamok(put, strok=()):
    """vorota_zamok.csv / vorota.csv: строки (strategiya, hash)."""
    put.write_text("v,vremya,nomer,strategiya,hash\n" + "".join("1,t,1,%s,%s\n" % s for s in strok), encoding="utf-8")
    return put


def _zagr(puti, rezhim="razrabotka", tf="H1", **kw):
    return C.zagruzit(rezhim, tf, puti=puti, bumagi=TK, **kw)


# ---------------------------------------------------------------- Т1.1 ворота

def test_t11_proverka_vne_vorot_otkaz(tmp_path):
    """Т1.1: zagruzit("proverka") вне vorota() — OtkazVorot, файлы не читаются (путей нет — иначе был бы другой отказ)."""
    with pytest.raises(C.OtkazVorot):
        C.zagruzit("proverka", "H1", puti={"H1": tmp_path / "net.parquet"}, bumagi=TK)
    with pytest.raises(C.OtkazVorot):
        C.zagruzit("proverka", "M10", puti={"M10": tmp_path / "net"}, bumagi=TK)


def test_t11_vorota_bez_zamka_otkaz(tmp_path):
    zam, vor = _zamok(tmp_path / "z.csv", [("S5", "aaa")]), _zamok(tmp_path / "v.csv")
    with pytest.raises(C.OtkazVorot):
        with C.vorota("S5", "bbb", put_zamka=zam, put_vorot=vor):  # другая пара
            pass
    with pytest.raises(C.OtkazVorot):
        with C.vorota("S6", "aaa", put_zamka=zam, put_vorot=vor):
            pass
    with pytest.raises(C.OtkazVorot):
        with C.vorota("S5", "aaa", put_zamka=tmp_path / "net.csv", put_vorot=vor):  # файла замка нет
            pass


def test_t11_vorota_s_rezultatom_otkaz(tmp_path):
    zam, vor = _zamok(tmp_path / "z.csv", [("S5", "aaa")]), _zamok(tmp_path / "v.csv", [("S5", "aaa")])
    with pytest.raises(C.OtkazVorot):
        with C.vorota("S5", "aaa", put_zamka=zam, put_vorot=vor):
            pass


def test_t11_vorota_otkryty_tolko_vnutri(tmp_path):
    """Внутри with — проверка читается (бары до 03.02.2026, кэша нет); после выхода и после исключения — снова закрыто."""
    puti = _sozdat(tmp_path / "d")
    zam, vor = _zamok(tmp_path / "z.csv", [("S5", "aaa")]), _zamok(tmp_path / "v.csv")
    with C.vorota("S5", "aaa", put_zamka=zam, put_vorot=vor):
        r = _zagr(puti, "proverka", kesh=True)
        assert r["rezhim"] == "proverka" and r["konec"] == pd.Timestamp("2026-02-03")
    assert not (tmp_path / "d" / "kesh").exists()  # в режиме проверки кэш не пишется
    with pytest.raises(C.OtkazVorot):
        _zagr(puti, "proverka")
    with pytest.raises(RuntimeError):
        with C.vorota("S5", "aaa", put_zamka=zam, put_vorot=vor):
            raise RuntimeError("сбой внутри")
    with pytest.raises(C.OtkazVorot):
        _zagr(puti, "proverka")


def test_t11_vorota_ne_oslablyayut_razrabotku(tmp_path):
    """Режим проверки внутри ворот читает даты до 03.02.2026, режим разработки — по-прежнему до 30.12.2021."""
    puti = _sozdat(tmp_path / "d")
    zam, vor = _zamok(tmp_path / "z.csv", [("S5", "aaa")]), _zamok(tmp_path / "v.csv")
    with C.vorota("S5", "aaa", put_zamka=zam, put_vorot=vor):
        assert _zagr(puti, "razrabotka", kesh=False)["bary"]["AAA"]["vremya"].max() <= pd.Timestamp("2021-12-30 23:59")


# ---------------------------------------------------------------- Т1.2, Т1.3 даты

@pytest.mark.parametrize("tf", ["H1", "M10"])
def test_t12_posle_030226_ne_chitaetsya(tmp_path, tf):
    """Т1.2: в файле строки до 10.02.2026 — в `rynok` режима проверки их нет, максимум ≤ 03.02.2026 (бары, IMOEX)."""
    puti = _sozdat(tmp_path / "d", tf=tf)
    zam, vor = _zamok(tmp_path / "z.csv", [("S5", "aaa")]), _zamok(tmp_path / "v.csv")
    with C.vorota("S5", "aaa", put_zamka=zam, put_vorot=vor):
        r = _zagr(puti, "proverka", tf, kesh=False)
        im = C.chitat_imoex(puti["imoex"], C.KONEC)  # Ц5а: чтение до 03.02.2026 — только внутри ворот (раньше стояло после with)
    for tk in TK:
        v = r["bary"][tk]["vremya"]
        assert v.max().normalize() == pd.Timestamp("2026-02-03") and v.max().hour == 18
        assert (v.dt.normalize() == pd.Timestamp("2026-02-04")).sum() == 0
    assert r["setka"].max() <= pd.Timestamp("2026-02-03 23:59") and r["dni"].max() == pd.Timestamp("2026-02-03")
    assert r["stavka"].index.max() == pd.Timestamp("2026-02-03")
    assert im.index.max() == pd.Timestamp("2026-02-03")
    assert im.loc[pd.Timestamp("2026-02-03")] == 3000.0 + DNI_ALL.index(pd.Timestamp("2026-02-03"))  # закрытие свечи 18:40, не 19:00 и 23:40


def test_t12_proverit_daty_otkaz(tmp_path):
    """Т1.2: таблица, индекс, ряд с датой позже 03.02.2026 — Otkaz в обоих режимах; даты внутри границы — вход без изменений."""
    df = pd.DataFrame({"vremya": pd.to_datetime(["2026-02-03 18:00", "2026-02-04 10:00"]), "x": [1, 2]})
    for rezhim in C.REZHIMY:
        with pytest.raises(C.Otkaz):
            C.proverit_daty(df, rezhim)
        with pytest.raises(C.Otkaz):
            C.proverit_daty(pd.DatetimeIndex(df["vremya"]), rezhim)
        with pytest.raises(C.Otkaz):
            C.proverit_daty(pd.Series([1.0, 2.0], index=df["vremya"]), rezhim)
        with pytest.raises(C.Otkaz):
            C.proverit_daty(pd.DataFrame({"date": df["vremya"]}), rezhim)
    ok = df.iloc[:1]
    assert C.proverit_daty(ok, "proverka") is ok
    with pytest.raises(C.Otkaz):
        C.proverit_daty(ok, "razrabotka")  # 03.02.2026 позже границы разработки


def test_t12_konec_pozzhe_granicy_otkaz():
    """Т1.2: sobrat_rynok с konec позже 03.02.2026 (и позже границы режима) — Otkaz; бары позже konec — Otkaz."""
    b, im = _dlinnaya(TK, DNI_R[:3]), _imoex_ryad(DNI_R[:3])
    st = pd.Series(0.07, index=pd.date_range("2021-12-01", "2022-03-01"))
    with pytest.raises(C.Otkaz):
        C.sobrat_rynok(b, im, st, "H1", "proverka", pd.Timestamp("2026-02-04"))
    with pytest.raises(C.Otkaz):
        C.sobrat_rynok(b, im, st, "H1", "razrabotka", pd.Timestamp("2022-01-03"))
    with pytest.raises(C.Otkaz):
        C.sobrat_rynok(b, im, st, "H1", "razrabotka", pd.Timestamp("2021-12-20"))  # бары 21–22.12 позже konec


@pytest.mark.parametrize("tf,v_dne", [("H1", 9), ("M10", 54)])
def test_t13_razrabotka_granica_3012(tmp_path, tf, v_dne):
    """Т1.3: 30.12.2021 остаётся, 31.12.2021 и 03.01.2022 — нет (бары, IMOEX, ставка); режим по умолчанию — разработка."""
    puti = _sozdat(tmp_path / "d", tf=tf)
    assert inspect.signature(C.zagruzit).parameters["rezhim"].default == "razrabotka"
    r = C.zagruzit(tf=tf, puti=puti, bumagi=TK, kesh=False)  # без аргумента режима
    assert r["rezhim"] == "razrabotka" and r["konec"] == pd.Timestamp("2021-12-30")
    for tk in TK:
        v = r["bary"][tk]["vremya"]
        assert v.max().normalize() == pd.Timestamp("2021-12-30") and (v.dt.normalize() == pd.Timestamp("2021-12-30")).sum() == v_dne
    assert r["dni"].max() == pd.Timestamp("2021-12-30")
    im = C.chitat_imoex(puti["imoex"], C.GRANICA_RAZRABOTKI)
    assert im.index.max() == pd.Timestamp("2021-12-30") and pd.Timestamp("2021-12-31") not in im.index
    st = C.stavka("razrabotka", puti=puti)
    assert st.index.max() == pd.Timestamp("2021-12-30") and st.iloc[-1] == 0.085  # шаг 03.01.2022 (9 %) не применён
    assert C.GRANICA_RAZRABOTKI == pd.Timestamp("2021-12-30") and C.KONEC == pd.Timestamp("2026-02-03")


# ---------------------------------------------------------------- Т1.4 день

def test_t14_den_chasy_10_18_m10(tmp_path):
    """Т1.4: бары 06:50, 09:50, 19:00, 23:40 отбрасываются при чтении; остаются часы 10…18 (по 54 бара в день)."""
    puti = _sozdat(tmp_path / "d", tf="M10", dni=DNI_R[:4])
    r = _zagr(puti, "razrabotka", "M10", kesh=False)
    for tk in TK:
        v = r["bary"][tk]["vremya"]
        assert len(v) == 4 * 54 and v.dt.hour.min() == 10 and v.dt.hour.max() == 18
        assert not ((v.dt.hour == 9) | (v.dt.hour >= 19) | (v.dt.hour == 6)).any()


def test_t14_svertka_dnya_ruchnoj_primer():
    """Т1.4: дневной бар (H, L, C для уровней) — только из баров 10…18: экстремальные 09:50 и 19:00 в P следующего дня не входят."""
    d1, d2 = pd.Timestamp("2024-03-04"), pd.Timestamp("2024-03-05")
    rows = [(d1 + pd.Timedelta(hours=9, minutes=50), 100.0, 1000.0, 100.0, 100.0), (d1 + pd.Timedelta(hours=10), 100.0, 105.0, 95.0, 102.0),
            (d1 + pd.Timedelta(hours=11), 102.0, 110.0, 90.0, 100.0), (d1 + pd.Timedelta(hours=19), 100.0, 100.0, 1.0, 1.0),
            (d2 + pd.Timedelta(hours=10), 100.0, 101.0, 99.0, 100.0)]
    b = pd.DataFrame([{"ticker": "AAA", "vremya": t, "open": o, "high": h, "low": lo, "close": c, "volume": 5} for t, o, h, lo, c in rows])
    bb = b.copy()
    bb["vremya"] = bb["vremya"] - pd.DateOffset(years=3)  # в границы режима разработки
    r = C.sobrat_rynok(bb, pd.Series([1.0], index=pd.DatetimeIndex(["2021-03-01"])), pd.Series(0.07, index=pd.date_range("2021-01-01", "2021-03-30")),
                       "M10", "razrabotka", pd.Timestamp("2021-03-05"))
    x = r["bary"]["AAA"]
    assert len(x) == 3 and x["vremya"].dt.hour.tolist() == [10, 11, 10]
    d2_ = x[x["den"] == pd.Timestamp("2021-03-05")].iloc[0]
    assert (d2_["P"], d2_["R1"], d2_["S1"], d2_["R2"], d2_["S2"]) == pytest.approx((100.0, 110.0, 90.0, 120.0, 80.0))  # H 110, L 90, C 100


# ---------------------------------------------------------------- сборка rynok

def test_sobrat_rynok_struktura_i_setka():
    """Формат `rynok` v1: ключи, порядок столбцов, типы, setka/dni — объединения; i_setki/i_dnya указывают на них; ставка — календарь с первого дня."""
    b = _dlinnaya(TK, DNI_R[:5], seed=3)
    b = b[~((b["ticker"] == "BBB") & (b["vremya"] == pd.Timestamp("2021-12-21 12:00")))]  # у BBB нет одного бара
    st = pd.Series(0.07, index=pd.date_range("2021-12-01", "2022-03-01"))
    r = C.sobrat_rynok(b, _imoex_ryad(DNI_R[:5]), st, "H1", "razrabotka", C.GRANICA_RAZRABOTKI)
    assert r["v"] == 2 and r["tf"] == "H1" and r["bumagi"] == TK and len(r["klyuch"]) == 64
    assert len(r["setka"]) == 45 and len(r["dni"]) == 5 and len(r["bary"]["BBB"]) == 44
    cols = ["vremya", "den", "open", "high", "low", "close", "volume", "i_setki", "i_dnya"] + U.STOLBCY + ["div", "zapret_div"]
    for tk in TK:
        x = r["bary"][tk]
        assert list(x.columns) == cols and x.index.equals(pd.RangeIndex(len(x)))
        assert (r["setka"][x["i_setki"].to_numpy()] == x["vremya"]).all() and (r["dni"][x["i_dnya"].to_numpy()] == x["den"]).all()
        assert x["vremya"].is_monotonic_increasing and x["i_setki"].dtype == np.int64 and x["tr_bum_50"].dtype == np.int8
        assert all(x[c].dtype == np.float64 for c in ("open", "high", "low", "close", "volume", "P", "atr", "vwap_den"))
    assert r["stavka"].index[0] == pd.Timestamp("2021-12-20") and r["stavka"].index[-1] == pd.Timestamp("2021-12-30")
    assert (r["stavka"].index == pd.date_range("2021-12-20", "2021-12-30", freq="D")).all()


def test_sobrat_rynok_otkazy():
    b = _dlinnaya(TK, DNI_R[:3])
    im, st = _imoex_ryad(DNI_R[:3]), pd.Series(0.07, index=pd.date_range("2021-12-01", "2022-03-01"))
    with pytest.raises(C.Otkaz):
        C.sobrat_rynok(pd.concat([b, b.iloc[:1]]), im, st, "H1", "razrabotka", C.GRANICA_RAZRABOTKI)  # повтор бара
    with pytest.raises(C.Otkaz):
        C.sobrat_rynok(b.iloc[0:0], im, st, "H1", "razrabotka", C.GRANICA_RAZRABOTKI)
    with pytest.raises(C.Otkaz):
        C.sobrat_rynok(b, im, st, "H4", "razrabotka", C.GRANICA_RAZRABOTKI)
    with pytest.raises(C.Otkaz):
        C.sobrat_rynok(b, im, st, "H1", "test", C.GRANICA_RAZRABOTKI)


# ---------------------------------------------------------------- Т1.8 порча после T

def _porchenyj(b, im, T, rng):
    """Все бары позже T и закрытия IMOEX дней, не раньше дня T, заменены случайными числами."""
    b2, im2 = b.copy(), im.copy()
    m = (b2["vremya"] > T).to_numpy()
    b2.loc[m, ["open", "high", "low", "close"]] = rng.uniform(1, 500, size=(int(m.sum()), 4))
    b2.loc[m, "volume"] = rng.integers(0, 5000, size=int(m.sum()))
    im2[im2.index >= T.normalize()] = rng.uniform(1, 9000, size=int((im2.index >= T.normalize()).sum()))
    return b2, im2


@pytest.mark.parametrize("tf,chasy,minuty", [("H1", range(10, 19), (0,)), ("M10", range(10, 19), range(0, 60, 10))])
def test_t18_porcha_posle_T_ne_menyaet_ranshe(tf, chasy, minuty):
    """Т1.8: порча всех входов (бары всех бумаг, IMOEX) после момента T — столбцы всех баров с началом ≤ T прежние; случайные T, обе сетки."""
    dni = list(pd.bdate_range("2021-09-01", periods=60 if tf == "H1" else 55))  # до 23.11.2021 — внутри режима разработки
    b, im = _dlinnaya(["AAA", "BBB", "CCC"], dni, chasy=chasy, minuty=minuty, seed=7), _imoex_ryad(dni)
    st = pd.Series(0.07, index=pd.date_range("2021-08-01", "2021-12-31"))
    base = C.sobrat_rynok(b, im, st, tf, "razrabotka", pd.Timestamp("2021-12-30"))
    rng = np.random.default_rng(11)
    vremena = np.sort(b["vremya"].unique())
    for T in rng.choice(vremena, size=6, replace=False):
        T = pd.Timestamp(T)
        b2, im2 = _porchenyj(b, im, T, rng)
        r = C.sobrat_rynok(b2, im2, st, tf, "razrabotka", pd.Timestamp("2021-12-30"))
        for tk in base["bumagi"]:
            k = (base["bary"][tk]["vremya"] <= T).to_numpy()
            pd.testing.assert_frame_equal(base["bary"][tk][k].reset_index(drop=True), r["bary"][tk][k].reset_index(drop=True))
        assert k.any()


# ---------------------------------------------------------------- ставка, кэш, Т1.12

def test_t112_stavka_osnovnoj_ruchnoj_primer(tmp_path):
    """Ставка: до 18.12.2017 — шаги дневного ряда ЦБ, дальше — csv; вперёд тянется; значения cbr после 17.12.2017 не применяются."""
    puti = _sozdat(tmp_path / "d")
    s = C.stavka("razrabotka", puti=puti)
    assert s.index[0] == pd.Timestamp("2017-11-01") and s.index[-1] == pd.Timestamp("2021-12-30") and s.dtype == np.float64
    assert s[pd.Timestamp("2017-11-05")] == 0.0825 and s[pd.Timestamp("2017-11-06")] == 0.08 and s[pd.Timestamp("2017-12-17")] == 0.08
    assert s[pd.Timestamp("2017-12-18")] == 0.0775 and s[pd.Timestamp("2018-01-15")] == 0.0775  # 9,99 из cbr после шага csv не берётся
    assert s[pd.Timestamp("2021-12-26")] == 0.0775 and s[pd.Timestamp("2021-12-27")] == 0.085
    with pytest.raises(C.Otkaz):
        C.stavka("razrabotka", "dissertacii", puti=puti)  # ряд диссертации — только proverka
    with pytest.raises(C.Otkaz):
        C.stavka("razrabotka", "xxx", puti=puti)


def test_t112_stavka_den_ranshe_nachala_ryada_otkaz(tmp_path):
    """Т1.12: день расчёта раньше начала ряда — Otkaz, назад не заполняется."""
    b, im = _dlinnaya(TK, DNI_R[:3]), _imoex_ryad(DNI_R[:3])
    pozdnyaya = pd.Series(0.07, index=pd.date_range("2021-12-22", "2022-02-01"))  # первый бар — 20.12.2021
    with pytest.raises(C.Otkaz):
        C.sobrat_rynok(b, im, pozdnyaya, "H1", "razrabotka", C.GRANICA_RAZRABOTKI)
    tochno = pd.Series(0.07, index=pd.date_range("2021-12-20", "2022-02-01"))
    assert C.sobrat_rynok(b, im, tochno, "H1", "razrabotka", C.GRANICA_RAZRABOTKI)["stavka"].iloc[0] == 0.07
    puti = _sozdat(tmp_path / "d", dni=[pd.Timestamp("2017-10-30"), pd.Timestamp("2017-10-31")] + DNI_R[:2])
    with pytest.raises(C.Otkaz):  # бары раньше первого дня дневного ряда ЦБ (01.11.2017)
        _zagr(puti, kesh=False)


def test_t112_stavka_dissertacii(tmp_path):
    """Ряд диссертации (proverka): rf_daily·365 из msp до 30.12.2025 (только вариант S5_A_inst), дальше основной ряд."""
    puti = _sozdat(tmp_path / "d")
    dat = pd.bdate_range("2022-01-03", "2025-12-30")
    rf = np.where(dat < pd.Timestamp("2023-01-02"), 0.08, 0.12) / 365.0
    m = pd.concat([pd.DataFrame({"date": dat, "rf_daily": rf, "variant": "S5_A_inst"}),
                   pd.DataFrame({"date": dat, "rf_daily": 0.5, "variant": "другой"}),
                   pd.DataFrame({"date": [pd.Timestamp("2026-01-05")], "rf_daily": [0.9 / 365], "variant": "S5_A_inst"})])
    m.to_parquet(puti["msp"])
    s = C.stavka("proverka", "dissertacii", puti=puti)
    assert s.index[0] == dat[0] and s.index[-1] == pd.Timestamp("2026-02-03")
    assert s[pd.Timestamp("2022-06-01")] == pytest.approx(0.08) and s[pd.Timestamp("2024-06-03")] == pytest.approx(0.12)
    assert s[pd.Timestamp("2025-12-30")] == pytest.approx(0.12) and s[pd.Timestamp("2026-01-05")] == 0.09  # основной ряд (шаг 03.01.2022 — 9 %)


def test_t112_kesh_sovpadaet_i_vtoroj_vyzov_iz_kesha(tmp_path, monkeypatch):
    """Кэш: второй вызов идёт из кэша (чтение баров не вызывается) и равен свежему счёту; в `rynok` ключ полный."""
    puti = _sozdat(tmp_path / "d", dni=DNI_R)
    r1 = _zagr(puti, kesh=True)
    assert (puti["kesh"] / ("rynok_H1_" + r1["klyuch"][:16]) / "meta.json").exists()
    monkeypatch.setattr(C, "chitat_bary", lambda *a, **k: (_ for _ in ()).throw(AssertionError("чтение баров при попадании в кэш")))
    r2 = _zagr(puti, kesh=True)
    monkeypatch.undo()
    r3 = _zagr(puti, kesh=False)
    assert r1["klyuch"] == r2["klyuch"] == r3["klyuch"]
    for tk in TK:
        pd.testing.assert_frame_equal(r2["bary"][tk], r3["bary"][tk])
    assert r2["setka"].equals(r3["setka"]) and r2["dni"].equals(r3["dni"]) and (r2["stavka"] == r3["stavka"]).all()
    assert r2["bumagi"] == r3["bumagi"] and r2["konec"] == r3["konec"]


def test_t112_kluch_kesha_podmena_faila_promah(tmp_path):
    """Т1.12: подмена входного файла при том же имени и размере схемы — другой ключ, промах кэша, данные нового файла."""
    puti = _sozdat(tmp_path / "d", dni=DNI_R, seed=1)
    r1 = _zagr(puti, kesh=True)
    _sozdat(tmp_path / "d", dni=DNI_R, seed=2)  # те же пути, другое содержимое баров
    r2 = _zagr(puti, kesh=True)
    assert r2["klyuch"] != r1["klyuch"]
    assert not np.allclose(r1["bary"]["AAA"]["close"].to_numpy(), r2["bary"]["AAA"]["close"].to_numpy())
    pd.testing.assert_frame_equal(r2["bary"]["AAA"], _zagr(puti, kesh=False)["bary"]["AAA"])  # не из старого кэша


def test_t112_kluch_zavisit_ot_vseh_vhodov(tmp_path):
    """Ключ одинаков при тех же входах и меняется от правки ряда ставки (csv)."""
    puti = _sozdat(tmp_path / "d", dni=DNI_R)
    k1 = _zagr(puti, kesh=False)["klyuch"]
    assert _zagr(puti, kesh=False)["klyuch"] == k1
    assert C.zagruzit(puti=puti, bumagi=["AAA"], kesh=False)["klyuch"] != k1  # другой набор бумаг на тех же файлах
    puti["stavka"].write_text(puti["stavka"].read_text(encoding="utf-8").replace("8.5", "8.6"), encoding="utf-8")
    assert _zagr(puti, kesh=False)["klyuch"] != k1


def test_t112_kluch_zavisit_ot_koda_rezhima_tf_konca(tmp_path, monkeypatch):
    """Ключ — хэши входных файлов + хэши c_dannye.py, c_urovni.py + режим, таймфрейм, konec: каждая часть меняет ключ."""
    hashi, konec = {"a": "1"}, C.GRANICA_RAZRABOTKI
    k0 = C._klyuch(hashi, "razrabotka", "H1", konec)
    assert C._klyuch(dict(hashi), "razrabotka", "H1", konec) == k0
    f = tmp_path / "c_urovni.py"
    f.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(U, "__file__", str(f))
    k1 = C._klyuch(hashi, "razrabotka", "H1", konec)
    assert k1 != k0  # код c_urovni.py
    g = tmp_path / "c_dannye.py"
    g.write_text("y = 1\n", encoding="utf-8")
    monkeypatch.setattr(C, "__file__", str(g))
    k2 = C._klyuch(hashi, "razrabotka", "H1", konec)
    assert k2 not in (k0, k1)  # код c_dannye.py
    for izm in (("proverka", "H1", konec, hashi), ("razrabotka", "M10", konec, hashi), ("razrabotka", "H1", pd.Timestamp("2021-12-29"), hashi),
                ("razrabotka", "H1", konec, {"a": "2"})):
        assert C._klyuch(izm[3], izm[0], izm[1], izm[2]) != k2


# ---------------------------------------------------------------- sha_koda

def test_sha_koda_po_faylam_scheta(tmp_path, monkeypatch):
    """sha_koda — от хэшей файлов счёта: правка файла меняет, нет файла — Otkaz."""
    monkeypatch.setattr(C, "__file__", str(tmp_path / "c_dannye.py"))
    monkeypatch.setattr(C, "FAJLY_SCHETA", ["c_a", "c_b"])
    (tmp_path / "c_a.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(C.Otkaz):
        C.sha_koda()
    (tmp_path / "c_b.py").write_text("y = 2\n", encoding="utf-8")
    h1 = C.sha_koda()
    assert len(h1) == 64 and C.sha_koda() == h1
    (tmp_path / "c_b.py").write_text("y = 3\n", encoding="utf-8")
    assert C.sha_koda() != h1


def test_konstanty_kontrakta():
    assert C.N_BUMAG == 17 and len(C.BUMAGI) == 17 and C.BUMAGI == sorted(C.BUMAGI) and C.PREZHNIE_POPYTKI == {"S5": 62, "S6": 74}
    assert C.OKNA["R"] == (pd.Timestamp("2015-01-01"), pd.Timestamp("2021-12-31")) and C.OKNA["V"][1] == C.KONEC
    assert C.OKNA["V25"] == (pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31")) and C.OKNA["V26"][0] == pd.Timestamp("2026-01-01")
