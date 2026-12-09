"""Круг 20, часть Б (Z46, К23): слой Цб (`pravila_cb`) — ячейка «tp — день планового заседания, известный на d» на синтетике с известным ответом и по настоящему файлу фактов.
Календарь — рабочие дни без праздников; события — (индекс дня, вид, индекс публикации или None, индекс снятия или None). Мутации: (а) внеплановые заседания входят в ячейку (крючок `vhodit`); (б) дата публикации календаря не проверяется (крючок `izvestno_publikaciya`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import pravila_cb as PC

CAL = pd.bdate_range("2018-01-01", periods=400).to_numpy("datetime64[ns]")
N64 = lambda i: np.datetime64(CAL[i], "ns")


def tabl(ev) -> pd.DataFrame:
    """Таблица событий Цб из (день, вид, публикация, снятие) — индексы календаря."""
    return pd.DataFrame([(pd.Timestamp(CAL[x]), v, pd.Timestamp(CAL[a]) if a is not None else pd.NaT, pd.Timestamp(CAL[do]) if do is not None else pd.NaT) for x, v, a, do in ev], columns=PC.STOLBCY)


def stroki(gor=25):
    """Все строки (d, tp) с горизонтами 1…gor сессий."""
    r = [(CAL[j], CAL[j + h]) for j in range(len(CAL) - gor) for h in range(1, gor + 1)]
    return np.array([a for a, _ in r], "datetime64[ns]"), np.array([b for _, b in r], "datetime64[ns]")


def proverit_izvestnost():
    """Известный ответ: плановое заседание помечает tp, если d строго позже даты публикации; внеплановое не помечает."""
    d, tp = stroki()
    y = PC.yach_cb(d, tp, tabl([(100, "planovoe", 90, None), (200, "vneplanovoe", None, None), (150, "planovoe", 140, None)]), CAL)
    np.testing.assert_array_equal(y, (((tp == N64(100)) & (d > N64(90))) | ((tp == N64(150)) & (d > N64(140)))).astype(int))
    assert not y[(tp == N64(100)) & (d == N64(90))].any() and y[(tp == N64(100)) & (d == N64(91))].all()  # в день публикации ещё нет, со следующего дня — да
    assert not y[(tp == N64(100)) & (d <= N64(90))].any() and (tp == N64(100)).sum() > y[tp == N64(100)].sum() > 0  # есть и строки до публикации, и после
    assert not y[tp == N64(200)].any()  # внеплановое


def test_yacheika_izvestnyj_otvet_publikaciya_strogo_ranshe_d_vneplanovoe_ne_pomechaet():
    proverit_izvestnost()


def test_zasedanie_s_publikaciej_pozzhe_d_ne_pomechaet_nikogda_do_publikacii():
    d, tp = stroki()
    y = PC.yach_cb(d, tp, tabl([(120, "planovoe", 100, None)]), CAL)  # календарь опубликован на 20 сессий раньше заседания
    m = tp == N64(120)
    assert not y[m & (d <= N64(100))].any() and y[m & (d > N64(100))].all()


def proverit_perenos():
    """Перенос: прежняя дата (100) — после публикации графика (80) и до дня объявления переноса (90) включительно; новая (95) — со следующего дня после объявления."""
    d, tp = stroki()
    y = PC.yach_cb(d, tp, tabl([(100, "planovoe", 80, 90), (95, "planovoe", 90, None)]), CAL)
    star, nov = tp == N64(100), tp == N64(95)
    np.testing.assert_array_equal(y[star] > 0, (d[star] > N64(80)) & (d[star] <= N64(90)))
    np.testing.assert_array_equal(y[nov] > 0, d[nov] > N64(90))
    assert y[star & (d == N64(90))].all() and not y[nov & (d == N64(90))].any()  # в день объявления — ещё прежняя дата
    assert not y[star & (d == N64(91))].any() and y[nov & (d == N64(91))].all()  # со следующего дня — новая
    assert not y[star & (d > N64(90))].any() and not y[nov & (d <= N64(90))].any() and not y[star & (d <= N64(80))].any()  # одновременно известна одна дата; до публикации графика прежней даты нет
    assert y[star].any() and y[nov].any()


def test_perenesennoe_zasedanie_prezhnyaya_data_do_obyavleniya_novaya_posle():
    proverit_perenos()


def test_kontrol_sdvig_5_sessij_vpered_i_konec_kalendarya_ne_prilipaet():
    d, tp = stroki()
    t = tabl([(100, "planovoe", 90, None)])
    y, yk = PC.yach_cb(d, tp, t, CAL), PC.yach_cb(d, tp, t, CAL, PC.SDVIG_KONTROL)
    np.testing.assert_array_equal(yk, ((tp == N64(105)) & (d > N64(90))).astype(int))
    assert (y * yk == 0).all() and y.any() and yk.any()
    d2, tp2 = np.array([CAL[390], CAL[395]], "datetime64[ns]"), np.array([CAL[399], CAL[399]], "datetime64[ns]")
    for x in (395, 397, 399):  # день события + 5 сессий уходит за конец календаря — контроля нет (к последней сессии не прилипает)
        assert not PC.yach_cb(d2, tp2, tabl([(x, "planovoe", 40, None)]), CAL, PC.SDVIG_KONTROL).any()
    assert PC.yach_cb(d2, tp2, tabl([(399, "planovoe", 40, None)]), CAL).tolist() == [1, 1]  # сам день события — в календаре
    assert not PC.yach_cb(d2, tp2, pd.DataFrame([(pd.Timestamp(CAL[-1]) + pd.Timedelta(days=3), "planovoe", pd.Timestamp(CAL[40]), pd.NaT)], columns=PC.STOLBCY), CAL).any()  # день позже конца календаря — строк нет


def test_den_bez_torgov_strok_ne_imeet_i_na_sosednij_den_ne_perenositsya():
    d, tp = stroki()
    subbota = pd.Timestamp(CAL[100]) + pd.Timedelta(days=(5 - pd.Timestamp(CAL[100]).weekday()) % 7)
    assert np.datetime64(subbota, "ns") not in CAL
    t = pd.DataFrame([(subbota, "planovoe", pd.Timestamp(CAL[40]), pd.NaT)], columns=PC.STOLBCY)
    assert not PC.yach_cb(d, tp, t, CAL).any() and not PC.yach_cb(d, tp, t, CAL, PC.SDVIG_KONTROL).any()


def test_mutaciya_a_vneplanovye_vhodyat_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(PC, "vhodit", lambda vid: True)
        with pytest.raises(AssertionError):
            proverit_izvestnost()


def test_mutaciya_b_data_publikacii_ne_proveryaetsya_lovitsya(monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(PC, "izvestno_publikaciya", lambda izv_s, d: True)
        with pytest.raises(AssertionError):
            proverit_izvestnost()
        with pytest.raises(AssertionError):
            proverit_perenos()  # новая дата известна и до объявления переноса


def test_zagruzit_nastoyashchij_fajl_plan_vneplan_i_perenos_20_07_i_23_10_2020():
    e = PC.zagruzit()
    assert len(e) == 94 and e["data"].max() == pd.Timestamp("2025-12-19") and (e["vid"] == "planovoe").sum() == 90  # 88 плановых до 03.02.2026 (13.02.2026 не читается) + 2 прежние даты
    vn = e[e["vid"] != "planovoe"]
    assert list(vn["data"].dt.strftime("%Y-%m-%d")) == ["2022-02-28", "2022-04-08", "2022-05-26", "2023-08-15"] and vn["izv_s"].isna().all()
    g = lambda s: e[e["data"] == s].iloc[0]
    assert g("2020-07-24")["izv_s"] == pd.Timestamp("2019-10-29") and pd.isna(g("2020-07-24")["izv_do"])  # новая дата — с 29.10.2019
    assert g("2020-07-31")["izv_s"] == pd.Timestamp("2019-08-08") and g("2020-07-31")["izv_do"] == pd.Timestamp("2019-10-29")  # прежняя — график 08.08.2019, снята переносом
    assert g("2020-10-23")["izv_s"] == pd.Timestamp("2019-10-29") and g("2020-10-30")["izv_do"] == pd.Timestamp("2019-10-29")
    assert g("2022-02-11")["izv_s"] == pd.Timestamp("2021-09-07")  # верхняя граница по архивной копии — как есть
    assert e[e["data"] == "2026-02-13"].empty  # позже 03.02.2026 не читается


def test_perenos_2020_na_nastoyashchem_fajle_i_kalendare_staraya_data_do_29_10_2019_novaya_posle():
    from models_v2.gl3v.gibrid import krug20_a as K
    cal, e = K.kontekst20()["cal"], PC.zagruzit()
    T = lambda s: np.array([np.datetime64(s, "ns")])
    cb = lambda d, tp: int(PC.yach_cb(T(d), T(tp), e, cal)[0])
    assert (cb("2019-10-29", "2020-07-31"), cb("2019-10-29", "2020-07-24")) == (1, 0)  # в день объявления переноса — прежняя дата
    assert (cb("2019-10-30", "2020-07-31"), cb("2019-10-30", "2020-07-24")) == (0, 1)  # со следующего дня — новая
    assert (cb("2019-10-29", "2020-10-30"), cb("2019-10-29", "2020-10-23"), cb("2019-10-30", "2020-10-30"), cb("2019-10-30", "2020-10-23")) == (1, 0, 0, 1)
    assert cb("2019-08-08", "2020-07-31") == 0 and cb("2019-08-09", "2020-07-31") == 1  # график 2020 года опубликован 08.08.2019
    assert cb("2022-04-07", "2022-04-08") == 0 and cb("2022-05-25", "2022-05-26") == 0  # внеплановые 08.04.2022 и 26.05.2022 (объявление 25.05) не помечают


def test_zagruzit_perenos_bez_daty_obyavleniya_zasedanie_ne_vhodit_i_nepodtverzhdennoe_ne_chitaetsya(tmp_path):
    f = tmp_path / "c.csv"
    sh = "data,vid,vremya_resheniya,kalendar_publ_data,kalendar_ist,prezhnyaya_data,perenos_obyavlen,ist2,podtv,primechanie\n"
    f.write_text(sh + "2020-02-07,planovoe,13:30,2019-08-08,u,,,u,1,\n2020-07-24,planovoe,13:30,2019-10-29,u,2020-07-31,,u,1,перенос без даты объявления\n2020-09-18,planovoe,13:30,2019-08-08,u,,,u,0,не подтверждено\n2020-10-23,planovoe,13:30,2019-10-29,u,2020-10-30,2019-10-29,u,1,\n")
    e = PC.zagruzit(f)
    assert list(e["data"].dt.strftime("%Y-%m-%d")) == ["2020-02-07", "2020-10-23", "2020-10-30"]  # 24.07 и 31.07 не входят, строка без подтверждения не читается
