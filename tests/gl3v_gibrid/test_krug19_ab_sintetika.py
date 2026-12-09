"""Круг 19, части А и Б (Z42, К22): известные ответы на синтетике для слоя Др на расширенном наборе (`pravila_dr2`) и сведения случаев `NEUTV_*` (`div_fakty5`).
Случай AAA: рекомендация 30 на акцию опубликована 26.03.2020 (10:00 — известна с 26.03), реестр вторник 12.05 → день гэпа 11.05, цена 1000; отказ опубликован 05.05 в 20:00 (после 18:00 — известен с 06.05).
Проверяется: отклонённая рекомендация стоит до известности отказа и снимается после; заменённая — старая до замены, новая после (p̂ падает на известном отказе и не меняется до него); `a` — только утверждённое выплаченное событие;
строка второго прохода заменяет первую, «не случай» снимает случай, ключ с двумя строками — самая ранняя подтверждённая дата исхода; ступень `vtoroj` без каталога — отказ, с каталогом (временный, тот же формат) — те же правила."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_fakty as DF, div_fakty5 as F5, pravila_dr as DR, pravila_dr2 as DR2

T = pd.Timestamp
CAL = pd.bdate_range("2020-01-01", "2020-12-31").to_numpy("datetime64[ns]")
CLOSE = pd.DataFrame([dict(ticker=t, date=pd.Timestamp(d), close=1000.0) for t in ("AAA", "BBB") for d in CAL])
GAP = T("2020-05-11")
G2 = {k: float(np.log1p(-k / 1000.0) ** 2) for k in (30.0, 50.0)}
DATY = [T(d) for d in ("2020-03-25", "2020-03-26", "2020-04-09", "2020-04-10", "2020-05-05", "2020-05-06", "2020-05-08")]
S0 = pd.DataFrame({c: pd.Series(dtype=bool if c in ("v_nabore", "rek_podtv", "sobr_podtv", "rek_ok", "sobr_ok", "rek_utv") else object) for c in DF.STOLBCY})
RAW0 = pd.DataFrame(columns=["ticker", "record_date", "dps", "announce_pit"])
XB0 = np.array([], "datetime64[ns]")


def sluchaj(ticker="AAA", publ="2020-03-26", dps=30.0, ishod="otkloneno", ishod_data="2020-05-05", ishod_vremya="20:00", podtv=1, ishod_podtv=1, novyj_dps=np.nan, novyj_reestr=None, primechanie=None):
    return dict(ticker=ticker, rek_publ_data=publ, rek_publ_vremya="10:00", rek_dps=dps, rek_reestr="2020-05-12", rek_ist1="u", rek_ist2="u", rek_podtv=podtv, ishod=ishod, ishod_publ_data=ishod_data, ishod_publ_vremya=ishod_vremya,
                ishod_ist1="u", ishod_ist2="u", ishod_podtv=ishod_podtv, novyj_dps=novyj_dps, novyj_reestr=novyj_reestr, primechanie=primechanie)


def zapisat(papka, *rows, imya="NEUTV_T1.csv"):
    papka.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows), columns=F5.KOLONKI_N).to_csv(papka / imya, index=False)
    return papka


def nabor(tmp_path, *rows, zhestkij=False, papka2=None):
    N, info = F5.svesti_neutv(zapisat(tmp_path / "p1", *rows), papka2)
    return DR2.nabor(S0, pd.DataFrame(), N, RAW0, XB0, CAL, zhestkij), info


def term(e, tickers=("AAA",)):
    df = pd.DataFrame([dict(ticker=t, date=d, tp=GAP) for t in tickers for d in DATY])
    return DR.slagaemoe(df, e, CLOSE, np.ones(len(df)))


def proverka_otklonennaya(tmp_path):
    e, _ = nabor(tmp_path, sluchaj())
    assert len(e) == 1 and e["istochnik"].iloc[0] == "neutv" and not e["utv"].iloc[0] and bool(e["osnovnoj"].iloc[0])
    assert e["R"].iloc[0] == T("2020-03-26") and e["X"].iloc[0] == T("2020-05-06") and e["gap"].iloc[0] == GAP and e["dps"].iloc[0] == 30.0  # отказ после 18:00 — известен со следующего дня
    r = term(e)
    i = {d: k for k, d in enumerate(DATY)}
    assert r["term"][i[T("2020-03-25")]] == 0.0  # рекомендация ещё не известна
    for d in ("2020-03-26", "2020-04-09", "2020-05-05"):
        assert r["term"][i[T(d)]] == pytest.approx(0.5 * G2[30.0], rel=1e-12)  # n = 0 → p̂ = 1/2: стоит до известности отказа, в том числе 05.05 (отказ известен с 06.05)
    assert r["term"][i[T("2020-05-06")]] == 0.0 and r["term"][i[T("2020-05-08")]] == 0.0  # снята после


def test_otklonennaya_rekomendaciya_stoit_do_izvestnosti_otkaza_i_snimaetsya_posle(tmp_path):
    proverka_otklonennaya(tmp_path)


def proverka_zamena(tmp_path):
    e, _ = nabor(tmp_path, sluchaj(ishod="izmeneno", ishod_data="2020-04-10", ishod_vremya="10:00", novyj_dps=50.0, novyj_reestr="2020-05-12"),
                 sluchaj(publ="2020-04-10", dps=50.0, ishod="otkloneno", ishod_data="2020-05-05", ishod_vremya="20:00"))
    assert sorted(e["dps"]) == [30.0, 50.0] and (e["istochnik"] == "neutv").all()
    r = term(e)
    i = {d: k for k, d in enumerate(DATY)}
    assert r["term"][i[T("2020-04-09")]] == pytest.approx(0.5 * G2[30.0]) and r["phat"][i[T("2020-04-09")]] == 0.5 and r["n_ev"][i[T("2020-04-09")]] == 1  # старая до замены, p̂ не менялся
    assert r["term"][i[T("2020-04-10")]] == pytest.approx(G2[50.0] / 3.0) and r["phat"][i[T("2020-04-10")]] == pytest.approx(1 / 3) and r["n_ev"][i[T("2020-04-10")]] == 1  # новая после; p̂ = 1/3 (n = 1, a = 0: изменение — не «утверждено»)
    assert r["term"][i[T("2020-05-06")]] == 0.0  # новую отклонили 06.05


def test_zamenennaya_rekomendaciya_staraya_do_zameny_novaya_posle_phat_padaet(tmp_path):
    proverka_zamena(tmp_path)


def proverka_razmer_rekomendovannyj(tmp_path):
    e, _ = nabor(tmp_path, sluchaj(ishod="izmeneno", ishod_data="2020-04-10", ishod_vremya="10:00", novyj_dps=50.0, novyj_reestr="2020-05-12"))
    assert e["dps"].iloc[0] == 30.0  # размер гэпа — рекомендованный, не утверждённый
    assert term(e)["term"][2] == pytest.approx(0.5 * G2[30.0])


def test_razmer_gepa_rekomendovannyj(tmp_path):
    proverka_razmer_rekomendovannyj(tmp_path)


def test_phat_posle_izvestnogo_otkaza_padaet_do_nego_ne_menyaetsya(tmp_path):
    e, _ = nabor(tmp_path, sluchaj("BBB", publ="2020-01-10", ishod_data="2020-03-01", ishod_vremya="10:00"), sluchaj("AAA", publ="2020-03-26", ishod_data="2020-05-20", ishod_vremya="10:00"))
    p, n, a = DR.phat(e, [T("2020-02-28"), T("2020-03-01"), T("2020-03-31")])
    np.testing.assert_allclose(n, [0, 1, 1])
    np.testing.assert_allclose(a, [0, 0, 0])
    np.testing.assert_allclose(p, [1 / 2, 1 / 3, 1 / 3])  # до 01.03 — 1/2; после известного отказа — 1/3; неутверждённые не входят в `a`


def test_neutverzhdennyj_ishod_ne_podtverzhdyon_dejstvuet_do_dnya_gepa_i_ne_vhodit_v_phat(tmp_path):
    e, _ = nabor(tmp_path, sluchaj(ishod="izmeneno", ishod_data=None, ishod_vremya=None, ishod_podtv=0))
    assert e["X"].iloc[0] == DR2.FAR
    r = term(e)
    assert r["term"][-1] == pytest.approx(0.5 * G2[30.0])  # 08.05: день гэпа ещё впереди
    assert DR.phat(e, [T("2020-12-30")])[1][0] == 0.0  # n = 0: неподтверждённые исходы в p̂ не входят


def test_ne_vhodyat_sluchai_bez_chisla_bez_reestra_i_bez_podtverzhdeniya(tmp_path):
    rows = [sluchaj("AAA", dps=np.nan), sluchaj("BBB", publ="2020-03-27", podtv=0), sluchaj("AAA", publ="2020-03-28")]
    e, _ = nabor(tmp_path, *rows)
    assert list(e["rek_publ"]) == [T("2020-03-28")]  # без числа и с `rek_podtv = 0` — не входят (по полям)
    e, _ = nabor(tmp_path, *rows, zhestkij=True)
    assert sorted(e["ticker"]) == ["AAA", "BBB"] and not e.set_index("ticker").loc["BBB", "osnovnoj"]  # жёсткий набор — плюс случай без подтверждения, не в основном
    e, _ = nabor(tmp_path, sluchaj("BBB", podtv=0, primechanie="условный размер"), zhestkij=True)
    assert len(e) == 0  # «условные» не входят и в жёсткий набор


def test_a_tolko_vyplachennoe_utverzhdennoe_sobytie(tmp_path):
    e, _ = nabor(tmp_path, sluchaj(ishod="utverzhdeno_inache", ishod_data="2020-04-10", ishod_vremya="10:00"))
    assert not e["utv"].any() and DR.phat(e, [T("2020-05-01")])[2][0] == 0.0  # любая строка NEUTV — не `a`


def test_vtoroj_prohod_zamenyaet_pervyj_ne_sluchaj_snimaet_novyj_dobavlyaetsya(tmp_path):
    p2 = zapisat(tmp_path / "p2", sluchaj("AAA", dps=45.0, ishod="izmeneno", ishod_data="2020-04-10"), sluchaj("BBB", publ="2020-03-26", ishod=None, ishod_data=None, ishod_vremya=None, ishod_podtv=0, primechanie="не случай: решения не было"),
                 sluchaj("CCC", publ="2020-03-30"))
    N, info = F5.svesti_neutv(zapisat(tmp_path / "p1", sluchaj("AAA"), sluchaj("BBB"), sluchaj("DDD", publ="2020-03-31")), p2)
    assert info == dict(kluchej_pervyj=3, zameneno=2, ne_sluchaj=1, dobavleno=1)
    assert sorted(N["ticker"]) == ["AAA", "CCC", "DDD"]  # BBB снят («не случай»), AAA заменён, CCC добавлен
    assert N.set_index("ticker").loc["AAA", "rek_dps"] == 45.0 and N.set_index("ticker").loc["AAA", "ishod"] == "izmeneno"


def test_klyuch_s_dvumya_strokami_samaya_rannyaya_podtverzhdyonnaya_data_ishoda(tmp_path):
    N, _ = F5.svesti_neutv(zapisat(tmp_path / "p1", sluchaj(ishod="pereneseno", ishod_data="2020-04-20", ishod_vremya="10:00"), sluchaj(ishod="otozvano", ishod_data="2020-04-10", ishod_vremya="10:00"), sluchaj(ishod="izmeneno", ishod_data=None, ishod_vremya=None, ishod_podtv=0)))
    assert len(N) == 1 and N["ishod"].iloc[0] == "otozvano" and N["ishod_izv"].iloc[0] == T("2020-04-10")


def proverka_phat(tmp_path):
    e, _ = nabor(tmp_path, sluchaj("BBB", publ="2020-01-10", ishod_data="2020-03-01", ishod_vremya="10:00"), sluchaj("AAA", publ="2020-03-26", ishod_data="2020-05-20", ishod_vremya="10:00"))
    np.testing.assert_allclose(DR.phat(e, [T("2020-02-28"), T("2020-03-01")])[0], [1 / 2, 1 / 3])


def mutaciya(tmp_path, monkeypatch, proverka, cel, patch):
    """Проверка обязана проходить на правке и падать на мутации: подмена `patch` на объекте `cel` (модуль, имя, функция)."""
    proverka(tmp_path / "ok")
    with monkeypatch.context() as mp:
        mp.setattr(*cel, patch)
        with pytest.raises(AssertionError):
            proverka(tmp_path / "mut")


def test_mutaciya_a_ishod_izvesten_s_daty_sobytiya_a_ne_publikacii(tmp_path, monkeypatch):
    mutaciya(tmp_path, monkeypatch, proverka_otklonennaya, (DR2, "data_ishoda"), lambda publ, vremya, sobytie=pd.NaT: sobytie if pd.notna(sobytie) else DF.izvestno_s(publ, vremya))


def test_mutaciya_b_phat_schitaet_iskhody_izvestnye_pozzhe_d(tmp_path, monkeypatch):
    mutaciya(tmp_path, monkeypatch, proverka_phat, (DR, "iskhody_izvestny"), lambda X, d: np.ones(np.shape(d), bool))


def test_mutaciya_v_otklonennye_vypadayut_iz_nabora_oshibka_u27(tmp_path, monkeypatch):
    mutaciya(tmp_path, monkeypatch, proverka_otklonennaya, (DR2, "vhodit_v_nabor"), lambda utv, istochnik: bool(utv))
    mutaciya(tmp_path, monkeypatch, proverka_zamena, (DR2, "vhodit_v_nabor"), lambda utv, istochnik: bool(utv))


def test_mutaciya_g_razmer_gepa_utverzhdyonnyj_vmesto_rekomendovannogo(tmp_path, monkeypatch):
    mutaciya(tmp_path, monkeypatch, proverka_razmer_rekomendovannyj, (DR, "razmer_i_reestr"), lambda r: (r.dps, r.record_date))


def test_mutaciya_d_slagaemoe_ne_snimaetsya_posle_izvestnogo_otkaza(tmp_path, monkeypatch):
    mutaciya(tmp_path, monkeypatch, proverka_otklonennaya, (DR, "aktivno"), lambda R, X, d: R <= d)


def test_chitat_neutv_proveryaet_stolbcy_i_ishod(tmp_path):
    zapisat(tmp_path / "a", sluchaj(ishod="nechto"))
    with pytest.raises(ValueError, match="неизвестный ishod"):
        F5.chitat_neutv(tmp_path / "a")
    (tmp_path / "b").mkdir()
    pd.DataFrame({"ticker": ["A"]}).to_csv(tmp_path / "b" / "NEUTV_X.csv", index=False)
    with pytest.raises(ValueError, match="столбцы"):
        F5.chitat_neutv(tmp_path / "b")


def test_stupen_vtoroj_bez_kataloga_otkaz_s_yasnym_soobshcheniem(tmp_path, monkeypatch):
    monkeypatch.setattr(F5, "PAPKA_DOP", tmp_path / "net_takogo")
    with pytest.raises(FileNotFoundError, match="vtoroj.*каталога"):
        F5.papki("vtoroj")
    assert F5.papki("pervyj") == F5.PAPKI5
    with pytest.raises(ValueError):
        F5.papki("tretij")
    (tmp_path / "est").mkdir()
    monkeypatch.setattr(F5, "PAPKA_DOP", tmp_path / "est")
    assert F5.papki("vtoroj") == (*F5.PAPKI5, tmp_path / "est")
