"""Круг 13 (Z23, К16): слой Ср — окно ожидаемой рекомендации по дивидендам. Известные ответы: календарный год Y − 1, окно ±5 суток вокруг a + 1 год, 29 февраля, проверка «рекомендация сезона ещё не объявлена» (45 суток, до d включительно), событие после d не входит,
контроль (флаг строки на 60 торговых дат раньше), множитель «в лоб» (строки g² и выходных сессий не входят); «флаг и множитель на d не меняются при подмене rv со строк tp > d и событий после d»; мутации (д) годовщина из того же года либо не проверено «рекомендация сезона
ещё не объявлена», (е) множитель применён к слагаемому g²."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_ps as PPS, pravila_sr as SR


def sob(*pairs):
    return pd.DataFrame([dict(ticker=t, announce_pit=pd.Timestamp(d)) for t, d in pairs], columns=["ticker", "announce_pit"])


def flag(s, rows, **kw):
    """rows — [(d, tp)] одной бумаги A."""
    d, tp = (pd.to_datetime([r[i] for r in rows]).to_numpy("datetime64[ns]") for i in (0, 1))
    return SR.flag(["A"] * len(rows), d, tp, s, **kw)


# ---- флаг: известные ответы -----------------------------------------------------------------------------------------------------------------
def test_god_y_minus_1_i_okno_pyat_sutok():
    s = sob(("A", "2019-03-16"))
    # a + 1 год = 2020-03-16; |tp − 2020-03-16| ≤ 5 суток; d раньше годовщины на месяц (h22), рекомендации сезона ещё нет
    rows = [("2020-02-10", tp) for tp in ("2020-03-11", "2020-03-10", "2020-03-16", "2020-03-21", "2020-03-22", "2019-03-18", "2021-03-16")]
    np.testing.assert_array_equal(flag(s, rows), [True, False, True, True, False, False, False])  # 2019-03-18 — тот же год; 2021: нужно событие 2020 года


def test_granica_goda_i_vysokosnyj_den():
    s = sob(("A", "2020-02-29"), ("A", "2018-12-30"))
    np.testing.assert_array_equal(flag(s, [("2021-02-01", "2021-02-28"), ("2021-02-01", "2021-03-05"), ("2021-02-01", "2021-03-06")]), [True, True, False])  # 29.02.2020 + 1 год = 28.02.2021 (±5)
    # 30.12.2018 + 1 год = 30.12.2019: tp = 2020-01-02 близко (3 суток), но год события 2018 ≠ 2019 — не годовщина; tp = 2019-12-31 (год 2019, событие 2018) — годовщина
    np.testing.assert_array_equal(flag(s, [("2019-12-01", "2020-01-02"), ("2019-12-01", "2019-12-31")]), [False, True])


def test_rekomendaciya_sezona_uzhe_obyavlena_blokiruet_do_d_vklyuchitelno():
    s = sob(("A", "2019-03-16"), ("A", "2020-03-05"), ("A", "2020-01-30"))
    # A − 45 суток = 2020-01-31: событие 30.01 не входит в (A − 45, d], 05.03 входит, если ≤ d
    rows = [("2020-03-04", "2020-03-16"), ("2020-03-05", "2020-03-16"), ("2020-03-10", "2020-03-16"), ("2020-01-31", "2020-03-16")]
    np.testing.assert_array_equal(flag(s, rows), [True, False, False, True])
    # событие на границе: ровно A − 45 суток не входит (промежуток открыт слева), на сутки позже — входит
    A = pd.Timestamp("2020-03-16")
    s2 = sob(("A", "2019-03-16"), ("A", A - pd.Timedelta(days=45)))
    s3 = sob(("A", "2019-03-16"), ("A", A - pd.Timedelta(days=44)))
    assert flag(s2, [("2020-03-10", "2020-03-16")])[0] and not flag(s3, [("2020-03-10", "2020-03-16")])[0]


def test_sobytie_posle_d_i_drugaya_bumaga_ne_vhodyat():
    s = sob(("A", "2019-03-16"), ("B", "2020-03-05"), ("A", "2020-03-12"))
    np.testing.assert_array_equal(flag(s, [("2020-03-10", "2020-03-16")]), [True])  # событие A 12.03 ещё не объявлено на d = 10.03; событие B — другой бумаги
    np.testing.assert_array_equal(SR.flag(["B"], np.array(["2020-03-10"], "datetime64[ns]"), np.array(["2020-03-16"], "datetime64[ns]"), s), [False])  # у B нет события прошлого года
    # событие-годовщина должно быть известно: a ≤ d (строка с d раньше a не получает флага)
    assert not flag(sob(("A", "2019-03-16")), [("2019-03-01", "2020-03-16")])[0]


def test_bez_sobytij_i_pustoj_nabor():
    assert not flag(sob(), [("2020-03-10", "2020-03-16")]).any()
    assert not SR.flag(["A"], np.array(["2020-03-10"], "datetime64[ns]"), np.array(["2020-03-16"], "datetime64[ns]"), pd.DataFrame(dict(ticker=[], announce_pit=pd.to_datetime([])))).any()


def test_kontrol_flag_strok_na_60_torgovyh_dat_ran_she():
    s = sob(("A", "2019-03-16"), ("A", "2019-09-02"))
    cal = pd.bdate_range("2019-12-01", "2020-12-31")
    d, tp = cal[:-1].to_numpy("datetime64[ns]"), cal[1:].to_numpy("datetime64[ns]")
    base = SR.flag(["A"] * len(d), d, tp, s)
    k = SR.flag(["A"] * len(d), d, tp, s, np.r_[d, tp[-1:]], SR.SDVIG_KONTROL)
    assert SR.SDVIG_KONTROL == 60 and base.sum() > 0
    assert not k[:60].any()  # раньше начала календаря флага нет (без цикла)
    np.testing.assert_array_equal(k[60:], base[:-60])  # флаг строки i — флаг строки i − 60
    assert not np.array_equal(k, base)


# ---- множитель -----------------------------------------------------------------------------------------------------------------------------
def sint(nd=150, seed=0):
    """Две бумаги, будни подряд, h1; Э⁰ = 1, rv = 1 (без флага) и 3 (с флагом, строки tp в январе–феврале); гэп и выходная сессия на отдельных строках с флагом."""
    cal = pd.bdate_range("2020-01-01", periods=nd + 1)
    rows = []
    for t in ("A", "B"):
        for j in range(nd):
            rows.append(dict(ticker=t, date=cal[j], tp=cal[j + 1]))
    d = pd.DataFrame(rows)
    d["fl"] = ((d["tp"] >= "2020-01-10") & (d["tp"] <= "2020-02-14")).to_numpy()
    d["gap"], d["ex"] = 0.0, False
    d.loc[d.index[(d["ticker"] == "A") & (d["date"] == "2020-02-03")][0], "gap"] = 1.0  # строка гэпа внутри окна флага (tp = 04.02)
    d.loc[d.index[(d["ticker"] == "B") & (d["date"] == "2020-02-04")][0], "ex"] = True  # строка выходной сессии внутри окна флага
    d["rv"] = np.where(d["fl"], 3.0, 1.0)
    d["E0"] = 1.0
    d["E"] = d["E0"] + 0.5 * d["gap"]
    return d


def args(d, fl):
    return d["date"].to_numpy("datetime64[ns]"), d["tp"].to_numpy("datetime64[ns]"), d["rv"].to_numpy(float), pd.Categorical(d["ticker"]).codes, d["E"].to_numpy(float), d["E0"].to_numpy(float), fl, d["gap"].to_numpy(), d["ex"].to_numpy()


def test_mnozhitel_v_lob_odin_na_gorizont_stroki_g2_i_vyhodnyh_ne_vhodyat():
    d = sint()
    r = SR.sloj_sr(*args(d, d["fl"].to_numpy()))
    bad = ((d["gap"] == 1) | d["ex"]).to_numpy()
    pr = d["fl"].to_numpy() & ~bad  # строки, где слой оценивается и применяется
    # на первую дату календаря месяца d0 известны строки с tp ≤ d0 и флагом (не гэп, не выходные); февраль: d0 = 03.02, tp ≤ 03.02 — окно с tp от 10.01
    for mes, d0 in (("2020-02", pd.Timestamp("2020-02-03")), ("2020-03", pd.Timestamp("2020-03-02"))):
        k = pr & (d["tp"] <= d0).to_numpy()
        n = int(k.sum())
        rows = ((d["date"] >= pd.Timestamp(mes + "-01")) & (d["date"] < pd.Timestamp(mes + "-01") + pd.offsets.MonthBegin(1))).to_numpy() & pr
        want = 1.0 + n / (n + 30.0) * (3.0 - 1.0)  # rv/Э⁰ = 3 у каждой известной строки, обе бумаги → среднее по бумагам 3
        if rows.any():
            np.testing.assert_allclose(r["m"][rows], want, rtol=1e-12)
            assert (r["n"][rows] == n).all()
    assert (r["m"][~pr] == 1).all()  # без флага, гэп и выходная — множитель 1
    np.testing.assert_allclose(r["E0"], d["E0"].to_numpy() * r["m"], rtol=1e-14)
    gap = (d["gap"] == 1).to_numpy()
    assert gap.any() and (r["E"][gap] == d["E"].to_numpy()[gap]).all()  # слагаемое g² (Э − Э⁰ = 0,5) выходит неизменным
    assert np.abs(r["m"] - 1).max() > 0.01 and (r["m"] != 1).any()


def test_mnozhitel_ne_ispolzuet_stroki_tp_posle_d0_i_postoyanen_v_mesyace():
    d = sint()
    r = SR.sloj_sr(*args(d, d["fl"].to_numpy()))
    pr = d["fl"].to_numpy() & ~((d["gap"] == 1) | d["ex"]).to_numpy()
    g = pd.DataFrame(dict(m=r["m"], mes=d["date"].dt.to_period("M"), y=pr)).query("y").groupby("mes")["m"].nunique()
    assert (g == 1).all() and len(g) == 2
    jan = (d["date"] < "2020-02-01").to_numpy()
    assert (r["n"][jan & d["fl"].to_numpy()] == 0).all()  # в январе известных строк с флагом ещё нет: множитель = 1
    assert (r["m"][jan] == 1).all()


def test_proverka_utechki_flag_i_mnozhitel_na_d_ne_menyayutsya_pri_podmene_rv_tp_posle_d_i_sobytij_posle_d():
    d = sint()
    dd = pd.Timestamp("2020-02-10")  # середина февраля: множитель месяца оценён на 03.02 по строкам tp ≤ 03.02
    a = SR.sloj_sr(*args(d, d["fl"].to_numpy()))
    d2 = d.assign(rv=np.where(d["tp"] > dd, d["rv"] * 3.7 + 1.0, d["rv"]))
    b = SR.sloj_sr(*args(d2, d["fl"].to_numpy()))
    ok = (d["date"] <= dd).to_numpy()
    np.testing.assert_array_equal(a["m"][ok], b["m"][ok])
    pr = d["fl"].to_numpy() & ~((d["gap"] == 1) | d["ex"]).to_numpy()
    assert (a["m"][ok & pr & (d["date"] > "2020-02-03").to_numpy()] != 1).all()  # слой действует на проверяемых строках
    with pytest.MonkeyPatch.context() as mp:  # подмена вхолостую не идёт: оценка по строкам tp > d (мутация «последняя дата месяца») её замечает
        mp.setattr(PPS, "data_ocenki", lambda D: pd.Series(np.asarray(D, "datetime64[ns]")).groupby(np.asarray(D, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]"))
        am, bm = SR.sloj_sr(*args(d, d["fl"].to_numpy())), SR.sloj_sr(*args(d2, d["fl"].to_numpy()))
    assert np.abs(am["m"][ok] - bm["m"][ok]).max() > 0.01
    s = sob(("A", "2019-03-16"))
    rows = [("2020-02-10", "2020-03-16"), ("2020-03-10", "2020-03-16")]
    s2 = pd.concat([s, sob(("A", "2020-03-11"), ("A", "2020-03-12"))], ignore_index=True)  # события после d = 10.03 и дата d = 10.02
    np.testing.assert_array_equal(flag(s, rows), flag(s2, rows))


# ---- мутации -----------------------------------------------------------------------------------------------------------------------------------
def test_mutaciya_d_godovshchina_iz_togo_zhe_goda_lovitsya(monkeypatch):
    """Верный флаг — только у события предыдущего года; мутант (год назад = 0) смотрит в тот же год: известные ответы теста «год Y − 1» с ним не сходятся."""
    s = sob(("A", "2019-03-16"))
    rows = [("2020-02-10", tp) for tp in ("2020-03-11", "2020-03-16", "2020-03-21", "2019-03-18")]
    ozhid = [True, True, True, False]
    np.testing.assert_array_equal(flag(s, rows), ozhid)
    with monkeypatch.context() as mp:
        mp.setattr(SR, "godov_nazad", lambda: 0)
        assert list(flag(s, rows)) != ozhid  # мутант теряет годовщины предыдущего года (флаги исчезают) — тест «год Y − 1» падает
    s2 = sob(("A", "2020-03-14"))  # событие того же года возле tp известно на d = 15.03: верно — флага нет (годовщины нет), мутант не должен его «создавать»
    assert not flag(s2, [("2020-03-15", "2020-03-16")])[0]
    with monkeypatch.context() as mp:
        mp.setattr(SR, "godov_nazad", lambda: 0)
        mp.setattr(SR, "blokirovka", lambda e, A, d: np.zeros((len(d), len(A)), bool))  # без проверки «сезон не объявлен» мутант «год назад = 0» даёт флаг от события самой строки
        assert flag(s2, [("2020-03-15", "2020-03-16")])[0]


def test_mutaciya_d_ne_proveryaetsya_rekomendaciya_sezona_ne_obyavlena_lovitsya(monkeypatch):
    s = sob(("A", "2019-03-16"), ("A", "2020-03-05"))
    rows = [("2020-03-10", "2020-03-16")]
    assert not flag(s, rows)[0]  # верно: рекомендация этого сезона (05.03) уже объявлена
    with monkeypatch.context() as mp:
        mp.setattr(SR, "blokirovka", lambda e, A, d: np.zeros((len(d), len(A)), bool))
        assert flag(s, rows)[0]  # мутант даёт флаг после объявления — тест «блокировка» падает


def test_mutaciya_e_mnozhitel_na_slagaemoe_g2_lovitsya(monkeypatch):
    d = sint()
    gap = (d["gap"] == 1).to_numpy()
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "maska_primeneniya", lambda gap_, ex: np.ones(len(gap_), bool))
        r = SR.sloj_sr(*args(d, d["fl"].to_numpy()))
    ok = SR.sloj_sr(*args(d, d["fl"].to_numpy()))
    assert (ok["E"][gap] == d["E"].to_numpy()[gap]).all() and (r["E"][gap] != d["E"].to_numpy()[gap]).any()  # мутант ложится на строку с g²
