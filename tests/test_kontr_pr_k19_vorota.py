"""K19, G2 и G3: ворота считают оба определения за один прогон; замок сверяет три хэша из `VERIFY_<id>.md` до выдачи токена и до чтения данных.
Всё — на синтетике во временном каталоге (поддельные «ворота», реестр, временный git); настоящие ворота и реестр не читаются."""
import dataclasses
import json
import re
import subprocess

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import dannye_tf, para, pokazateli_schet as ps, signaly, variant, vorota

BAZA = {"vhod": {"okno": 20, "porog": 1.5}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 10, "stop_atr": 1.5, "cel_atr": 3.0}}
VID = "vv1"
KOD, DANNYE = "ab" * 32, "cd" * 32
BAR_TIKER = variant.BUMAGI


def sobytiya():
    """Дивиденд 3 руб. (≈3 % цены) раз в 25 баров в воротах (2022–2025) у каждой бумаги; дата — последний день с дивидендом."""
    daty = pd.bdate_range("2015-01-05", periods=3000)
    i0 = int(np.searchsorted(daty, pd.Timestamp("2022-01-10")))
    return {t: [(np.datetime64(daty[i], "D"), 3.0) for i in range(i0, i0 + 800, 25)] for t in BAR_TIKER}


def _parquet(katalog):
    (katalog / "vorota").mkdir(parents=True, exist_ok=True)
    b = S.bary_1d(3000, 5, start="2015-01-05")
    pd.concat([df[df["datetime"] <= pd.Timestamp("2026-02-03")].assign(ticker=t) for t, df in b.items()], ignore_index=True).to_parquet(
        katalog / "vorota" / "bars_1d.parquet")
    i = S.indeks_1d(3000, start="2015-01-05")
    i[i["datetime"] <= pd.Timestamp("2026-02-03")].assign(ticker="IMOEX").to_parquet(katalog / "vorota" / "indeks_1d.parquet")


def verify(doc, kod=KOD, dannye=DANNYE, json_hash=None, verdikt="ВЕРДИКТ: подтверждено"):
    strok = ["Проверка"] + [f"{k}: {x}" for k, x in (("sha_koda", kod), ("sha_dannyh", dannye), ("sha_varianta_json", json_hash)) if x is not None] + [verdikt]
    (doc / f"VERIFY_{VID}.md").write_text("\n".join(strok) + "\n", encoding="utf-8")


@pytest.fixture
def sreda(tmp_path):
    doc, kat, var = tmp_path / "doc", tmp_path / "kat", tmp_path / "var"
    for d in (doc, kat, var):
        d.mkdir()
    _parquet(kat)
    subprocess.run(["git", "init", "-q"], cwd=doc, check=True)
    (doc / "KARTOCHKA_9.md").write_text(f"Карточка круга 9\nВарианты: {VID}\n", encoding="utf-8")
    subprocess.run(["git", "add", "KARTOCHKA_9.md"], cwd=doc, check=True)
    (var / f"{VID}.json").write_text(json.dumps({"id": VID, "S1": BAZA, "S2": BAZA}), encoding="utf-8")
    verify(doc, json_hash=dannye_tf.hash_fajla(var / f"{VID}.json"))
    reestr = tmp_path / "VOROTA_REESTR.csv"
    ist = vorota.realnyj_istochnik(katalog=kat, reestr=reestr, doc=doc, kod=KOD, dannye_=DANNYE)
    return dict(doc=doc, kat=kat, var=var, reestr=reestr, ist=ist, out=tmp_path / "out")


def zapusk(s):
    return vorota.zapusk(VID, s["out"], istochnik=s["ist"], varianty_dir=s["var"], stavka_fn=S.stavka_const, sobytiya_tablica=sobytiya())


def test_otkrytie_pishet_oba_opredeleniya_momenty_i_sverku(sreda):
    rez = zapusk(sreda)
    out = sreda["out"]
    imena = {f"VOROTA_{VID}{x}.csv" for x in ("", "_gody", "_tikery", "_tikery_gody", "_bezdiv", "_bezdiv_gody", "_bezdiv_tikery", "_bezdiv_tikery_gody",
                                               "_momenty", "_div_sverka")}
    assert {p.name for p in out.iterdir()} == imena
    assert len(pd.read_csv(sreda["reestr"])) == 1                                  # одна строка реестра на оба определения
    v = variant.zagruzit(sreda["var"] / f"{VID}.json")
    ist = signaly.Istochnik(lambda tf: S.bary_1d(3000, 5, start="2015-01-05"), lambda tf: S.indeks_1d(3000, start="2015-01-05"), sobytiya())
    for suf, div in (("", True), ("_bezdiv", False)):
        pryamo = ps.schitat_variant(ist, dataclasses.replace(v, dividendy=div), ps.VOROTA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")   # K20
        t = pd.read_csv(out / f"VOROTA_{VID}{suf}.csv")
        t = t[t["srez"] == "osnovnoj"]
        for e, isp in ((0, "zakrytie_t"), (1, "otkrytie_t1")):
            r = t[t["ispolnenie"] == isp].iloc[0]
            assert r["S1_sharpe_izbytochnyj"] == pytest.approx(pryamo[e].S1.shest["sharpe_izbytochnyj"], rel=1e-8)
            assert r["S2_sharpe_izbytochnyj"] == pytest.approx(pryamo[e].S2.shest["sharpe_izbytochnyj"], rel=1e-8)
        assert len(pd.read_csv(out / f"VOROTA_{VID}{suf}_tikery_gody.csv")) == 2 * 2 * 17 * 5
    osn, bez = pd.read_csv(out / f"VOROTA_{VID}.csv"), pd.read_csv(out / f"VOROTA_{VID}_bezdiv.csv")
    osn, bez = osn[osn["srez"] == "osnovnoj"], bez[bez["srez"] == "osnovnoj"]
    assert (osn["S1_sharpe_izbytochnyj"] != bez["S1_sharpe_izbytochnyj"]).all()      # дивиденды в воротах действительно меняют результат
    assert set(rez) == {0, 1} and rez[0].S1.shest["sharpe_izbytochnyj"] == pytest.approx(osn.iloc[0]["S1_sharpe_izbytochnyj"], rel=1e-8)
    m = pd.read_csv(out / f"VOROTA_{VID}_momenty.csv")
    assert list(m.columns) == para.KOLONKI_MOMENTOV_V and len(m) == 2 * 2 * 2 * 2 and set(m["opredelenie"]) == {"s_dividendami", "bez_dividendov"}
    assert set(m["srez"]) == {"osnovnoj", "2022_2025"}                              # K20: моменты — для двух срезов (январь–февраль 2026 — нет)
    x = rez[0].S1.port["excess_ret"].values
    s = m[(m["ispolnenie"] == "zakrytie_t") & (m["strategiya"] == "S1") & (m["opredelenie"] == "s_dividendami") & (m["srez"] == "osnovnoj")].iloc[0]
    assert s["dnej"] == len(x) and s["std"] == pytest.approx(x.std(ddof=1), rel=1e-9) and s["srednee"] == pytest.approx(x.mean(), rel=1e-9)


def test_div_sverka_tolko_svodka_bez_cen_i_dat(sreda):
    zapusk(sreda)
    tekst = (sreda["out"] / f"VOROTA_{VID}_div_sverka.csv").read_text(encoding="utf-8")
    assert not re.search(r"\d{4}-\d{2}-\d{2}", tekst)                              # дат выплат в файле нет
    sv = pd.read_csv(sreda["out"] / f"VOROTA_{VID}_div_sverka.csv")
    assert list(sv.columns) == para.KOLONKI_SVERKI and list(sv["tiker"]) == list(variant.BUMAGI) + ["ALL"]
    assert sv.iloc[-1]["vyplat"] == sv["vyplat"][:-1].sum() > 0 and (sv["vyplat"][:-1] == 32).all()


def test_div_sverka_znanyj_otvet():
    """Закрытие 100, дивиденд 2; на барах отсечки открытие ниже закрытия на 2; 1; 6; 0,4 → доли 1; 0,5; 3; 0,2: медиана 0,75, в [0,5; 1,5] — 2 из 4.
    Выплата до начала ворот и после конца в сводку не входят."""
    daty = pd.bdate_range("2021-11-01", periods=700)
    c = np.full(len(daty), 100.0)
    o = c.copy()
    sob = []
    for g, drop in ((200, 2.0), (260, 1.0), (320, 6.0), (380, 0.4)):
        o[g] = 100.0 - drop
        sob.append((np.datetime64(daty[g - 1], "D"), 2.0))
    sob.append((np.datetime64(daty[10], "D"), 2.0))                                # отсечка в ноябре 2021 — до ворот
    sob.append((np.datetime64(daty[690], "D"), 2.0))                               # после конца периода — вне ворот
    df = pd.DataFrame({"datetime": daty, "open": o, "high": 101.0, "low": 99.0, "close": c, "volume": 1.0, "sessiya": "den"})
    ist = signaly.Istochnik(lambda tf: {"X": df}, lambda tf: df, {"X": sob})
    sv = para.div_sverka(ist, "fajl", ["X"], pd.Timestamp("2022-01-03"), pd.Timestamp("2024-03-29"))
    assert [r["tiker"] for r in sv] == ["X", "ALL"]
    for r in sv:
        assert r["vyplat"] == 4 and r["mediana_doli"] == pytest.approx(0.75) and r["dolya_v_0_5_1_5"] == pytest.approx(0.5)
    assert para.div_sverka(ist, "fajl", ["X"], pd.Timestamp("2030-01-01"), pd.Timestamp("2031-01-01"))[0]["vyplat"] == 0


# --- замок ------------------------------------------------------------------------------------------------------------------------------

def otkaz_pri_podmene(s, pole):
    """True, если подмена хэша `pole` (или удаление строки) дала отказ до записи реестра и до чтения данных."""
    chitano = []
    for imya in ("zagruzit", "zagruzit_indeks"):
        staraya = getattr(s["ist"], imya)
        setattr(s["ist"], imya, lambda *a, _s=staraya, **k: chitano.append(a) or _s(*a, **k))
    hashi = {"kod": KOD, "dannye": DANNYE, "json_hash": dannye_tf.hash_fajla(s["var"] / f"{VID}.json")}
    if pole.startswith("net_"):
        hashi[pole[4:]] = None                                                     # строки нет в файле
    else:
        hashi[pole] = "ee" * 32                                                    # хэш другой
    verify(s["doc"], **hashi)
    try:
        zapusk(s)
    except PermissionError:
        return not s["reestr"].exists() and not chitano and not s["out"].exists()
    return False


@pytest.mark.parametrize("pole", ["kod", "dannye", "json_hash", "net_kod", "net_dannye", "net_json_hash"])
def test_zamok_podmena_hasha_otkaz_do_tokena_i_dannyh(sreda, pole):
    assert otkaz_pri_podmene(sreda, pole)


def test_zamok_kartochka_izmenena_posle_proverki(sreda):
    (sreda["var"] / f"{VID}.json").write_text(json.dumps({"id": VID, "S1": BAZA, "S2": {**BAZA, "vhod": {"okno": 30, "porog": 1.5}}}), encoding="utf-8")
    with pytest.raises(PermissionError, match="sha_varianta_json"):
        zapusk(sreda)
    assert not sreda["reestr"].exists()


def test_zamok_sovpadenie_otkryvaet_i_verdikt_ne_podtverzhden_vse_ravno_otkaz(sreda):
    verify(sreda["doc"], json_hash=dannye_tf.hash_fajla(sreda["var"] / f"{VID}.json"), verdikt="ВЕРДИКТ: не подтверждено")
    with pytest.raises(PermissionError, match="VERIFY"):
        zapusk(sreda)
    assert not sreda["reestr"].exists()
    verify(sreda["doc"], json_hash=dannye_tf.hash_fajla(sreda["var"] / f"{VID}.json"))
    zapusk(sreda)
    assert len(pd.read_csv(sreda["reestr"])) == 1


def test_zamok_v_registre_ne_menyaetsya_pri_otkaze(sreda):
    zapusk(sreda)
    do = sreda["reestr"].read_bytes()
    verify(sreda["doc"], kod="ee" * 32, json_hash=dannye_tf.hash_fajla(sreda["var"] / f"{VID}.json"))
    with pytest.raises(PermissionError):
        zapusk(sreda)
    assert sreda["reestr"].read_bytes() == do


def test_mutant_hash_ne_sveryaetsya_pojman(sreda, monkeypatch):
    assert otkaz_pri_podmene(sreda, "kod")                                         # настоящий замок отказывает
    monkeypatch.setattr(vorota, "proverit_zamok", lambda *a, **k: None)             # мутант: хэши не сверяются
    assert not otkaz_pri_podmene(sreda, "kod")                                     # тест подмены мутанта ловит: открытия не отказано
