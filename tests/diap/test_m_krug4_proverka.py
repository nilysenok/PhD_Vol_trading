"""M8a, замечания 2–5 аналитика кода круга 3: шаги m_proverka.py на синтетике (кэш в памяти). Печать реестра (изменённая, удалённая,
переставленная, дописанная строка — «НЕ OK»); карточка против реестра (обмен номеров, изменённое описание, лишний круг); шаги без
тестов в прежней цепочке — реестр, реестр из частей, пересборка таблиц, допуск меры, сверка E1; файл подтверждений ключей против
реестра и частей. Мутации — test_m_mutacii_integr.py."""
import csv
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_klyuchi as KL  # noqa: E402
import m_krug as K  # noqa: E402
import m_otbor as M  # noqa: E402
import m_pechat as PE  # noqa: E402
import m_pereschet as P  # noqa: E402
import m_perestroit as PS  # noqa: E402
import m_proverka as PR  # noqa: E402
import m_proverka_dop as D2  # noqa: E402
import test_m_krug2_oblochka as OBL  # noqa: E402
import test_m_proverka as TP  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NASTOYASHCHAYA_KARTOCHKA = K.zagruzit_kartochku  # до подмены в тестах


@pytest.fixture(autouse=True)
def karta_podmena(monkeypatch, tmp_path):
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: OBL.KART)
    (tmp_path / "kartochki").mkdir()
    (tmp_path / "kartochki" / "K1_varianty.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(K, "KARTOCHKI", tmp_path / "kartochki")  # круги карточек — по файлам этой папки (содержимое подменено выше)


def krug1(tmp_path):
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k)
    return k, SimpleNamespace(tabl=tmp_path / "tabl", reestr=tmp_path / "reestr.csv", kesh=tmp_path / "kesh")


def zapisat_stroki(reestr, stroki):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, list(stroki[0]))
    w.writeheader()
    w.writerows(stroki)
    Path(reestr).write_bytes(buf.getvalue().encode("utf-8"))


def shag(imya, f, k):
    return PR.vypolnit(imya, f, k, 120)


# --- замечание 2: печать реестра ---------------------------------------------------------------------------------------------
def test_m_krug4_a2_pechat_dopisyvaetsya_pri_kazhdoj_zapisi_i_reestr_ravna_pechati(tmp_path):
    _, k = krug1(tmp_path)
    stroki, pechat = K.chitat_reestr(k.reestr), PE.chitat(PE.put_pechati(k.reestr))
    assert len(stroki) == len(pechat) == 8 and [p["hash"] for p in pechat] == [r["hash"] for r in stroki]
    assert sorted(p["nomer"] for p in pechat) == ["01", "01", "02", "02", "03", "03", "04", "04"]  # номер варианта в карточке записан
    assert shag("реестр", PR.sh_reestr, k)[0] is True
    pred = ""  # цепочка: хэш(предыдущая + строка + круг + номер), считается независимо
    for p, r in zip(pechat, stroki):
        pred = PE.cepochka(pred, PE.sha_stroki(r), r["krug"], p["nomer"])
        assert p["cepochka"] == pred


@pytest.mark.parametrize("isporchennoe", ["izmenena", "udalena", "pereporyadok", "dopisana_mimo_zapisi", "povtor_hasha"])
def test_m_krug4_a2_reestr_ne_ravna_pechati_ne_ok(tmp_path, isporchennoe):
    _, k = krug1(tmp_path)
    stroki = K.chitat_reestr(k.reestr)
    if isporchennoe == "izmenena":
        stroki[2]["mera"] = f"{float(stroki[2]['mera']) + 0.001:.6f}"
    elif isporchennoe == "udalena":
        del stroki[3]
    elif isporchennoe == "pereporyadok":
        stroki[1], stroki[2] = stroki[2], stroki[1]
    elif isporchennoe == "dopisana_mimo_zapisi":
        stroki.append({**stroki[0], "hash": "0123456789abcdef"})
    else:
        stroki[5]["hash"] = stroki[4]["hash"]
    zapisat_stroki(k.reestr, stroki)
    ok, detal = shag("реестр", PR.sh_reestr, k)
    assert ok is False and ("печат" in detal or "повтор хэша" in detal), detal


def test_m_krug4_a2_ispravlennaya_pechat_ne_skhoditsya_cepochka_i_nomer_ne_ok(tmp_path):
    """Печать исправлена так, что хэш и SHA строки сходятся, а цепочка и номер варианта — нет."""
    _, k = krug1(tmp_path)
    pp = PE.put_pechati(k.reestr)
    ish = pp.read_bytes().decode("utf-8")
    stroki = ish.splitlines(keepends=True)
    cols = stroki[3].rstrip("\r\n").split(",")
    for izmenenie in ("cepochka", "nomer", "nomer_stroki"):
        i = {"cepochka": 6, "nomer": 3, "nomer_stroki": 0}[izmenenie]  # M9a: после cepochka добавлен столбец stolbcy (не последний — 6)
        c = list(cols)
        c[i] = "f" * 64 if i == 6 else ("99" if i == 3 else "77")
        pp.write_bytes("".join(stroki[:3] + [",".join(c) + "\r\n"] + stroki[4:]).encode("utf-8"))
        plohie = PE.nesovpadeniya(K.chitat_reestr(k.reestr), PE.chitat(pp))
        assert any("цепочка" in p for p in plohie), (izmenenie, plohie)
    pp.write_bytes(ish.encode("utf-8"))
    assert PE.nesovpadeniya(K.chitat_reestr(k.reestr), PE.chitat(pp)) == []


def test_m_krug4_a2_dopisat_pri_isporchennoj_prezhnej_stroke_otkaz(tmp_path):
    """PE.dopisat сама проверяет прежние строки (а не только запись в m_reestr): строка добавлена, прежняя изменена — отказ."""
    _, k = krug1(tmp_path)
    stroki = K.chitat_reestr(k.reestr)
    stroki[0]["mera"] = "9.999999"
    zapisat_stroki(k.reestr, stroki + [{**stroki[0], "hash": "0123456789abcdef"}])
    with pytest.raises(PE.PechatNeSoshlas, match="расходится с печатью"):
        PE.dopisat(k.reestr, "05")
    assert len(PE.chitat(PE.put_pechati(k.reestr))) == 8


def test_m_krug4_a2_klyuch_vhodov_v_pechat_ne_vhodit_a_ostalnye_stolbcy_vhodyat(tmp_path):
    _, k = krug1(tmp_path)
    stroki = K.chitat_reestr(k.reestr)
    stroki[0]["klyuch_vhodov"] = "DRUGOJ"  # заполнение / подтверждение ключа — разрешённая правка (держится подтверждениями)
    zapisat_stroki(k.reestr, stroki)
    assert shag("реестр", PR.sh_reestr, k)[0] is True
    for kol in ("data_vremya", "opisanie", "S5_sharpe_ew", "otkl_S5_sharpe_ew", "planka", "chestnyj", "krug", "strategiya"):
        s2 = K.chitat_reestr(k.reestr)
        s2[0][kol] = s2[0][kol] + "1"
        zapisat_stroki(k.reestr, s2)
        assert shag("реестр", PR.sh_reestr, k)[0] is False, kol
        s2[0][kol] = s2[0][kol][:-1]
        zapisat_stroki(k.reestr, s2)


def test_m_krug4_a2_zapis_v_reestr_s_isporchennoj_pechatyu_otkaz_ne_pishet(tmp_path):
    _, k = krug1(tmp_path)
    stroki = K.chitat_reestr(k.reestr)
    stroki[0]["mera"] = "9.999999"
    zapisat_stroki(k.reestr, stroki)
    do = k.reestr.read_bytes()
    with pytest.raises(PE.PechatNeSoshlas, match="расходится с печатью"):
        M.zapisat_reestr(M.normirovat({"strategiya": "S5", "ansambl": 20}), {"S5": [0.1] * 6}, [0.1] * 6, 0.1, "П10", 1, k.reestr, "k")
    assert k.reestr.read_bytes() == do


def test_m_krug4_a2_postroit_pechat_odin_raz_sverka_s_head(tmp_path, monkeypatch):
    _, k = krug1(tmp_path)
    PE.put_pechati(k.reestr).unlink()
    monkeypatch.setattr(PE.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=k.reestr.read_text(encoding="utf-8")[:-2]
                                                                                .rsplit("\r\n", 1)[0] + "\r\n", stderr=""))
    assert PE.postroit(k.reestr) == 8 and PE.nesovpadeniya(K.chitat_reestr(k.reestr), PE.chitat(PE.put_pechati(k.reestr))) == []
    with pytest.raises(PE.PechatNeSoshlas, match="уже есть"):
        PE.postroit(k.reestr)
    PE.put_pechati(k.reestr).unlink()
    stroki = K.chitat_reestr(k.reestr)
    stroki[1]["mera"] = "7.000000"  # реестр изменён против HEAD (HEAD — прежний текст реестра)
    prezhnij = k.reestr.read_text(encoding="utf-8")
    zapisat_stroki(k.reestr, stroki)
    monkeypatch.setattr(PE.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=prezhnij, stderr=""))
    with pytest.raises(PE.PechatNeSoshlas, match="расходится с HEAD"):
        PE.postroit(k.reestr)


# --- замечание 3: карточка против реестра -------------------------------------------------------------------------------------
def test_m_krug4_a3_kartochka_ravna_reestru_pechati_i_tablice_ok(tmp_path):
    _, k = krug1(tmp_path)
    ok, detal = shag("карточки", D2.sh_kartochki, k)
    assert ok is True and "кругов 1" in detal, detal


def test_m_krug4_a3_obmen_nomerov_v_kartochke_posle_scheta_ne_ok(tmp_path, monkeypatch):
    _, k = krug1(tmp_path)
    kart = {"varianty": {**OBL.KART["varianty"], "01": OBL.KART["varianty"]["02"], "02": OBL.KART["varianty"]["01"]}}
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: kart)
    ok, detal = shag("карточки", D2.sh_kartochki, k)
    assert ok is False and "обмен номеров" in detal, detal


def test_m_krug4_a3_izmenyonnoe_opisanie_posle_scheta_ne_ok(tmp_path, monkeypatch):
    _, k = krug1(tmp_path)
    var = {**OBL.KART["varianty"], "04": {**OBL.KART["varianty"]["04"], "pole": {"okno": "poslednie_2_let", "ansambl": 10}}}
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: {"varianty": var})
    ok, detal = shag("карточки", D2.sh_kartochki, k)
    assert ok is False and "изменено после счёта" in detal, detal


def test_m_krug4_a3_lishnij_krug_bez_kartochki_ili_reestra_ne_ok(tmp_path):
    _, k = krug1(tmp_path)
    (tmp_path / "tabl" / "m_krug2_varianty.csv").write_bytes((tmp_path / "tabl" / "m_krug1_varianty.csv").read_bytes())  # круг без реестра
    ok, detal = shag("карточки", D2.sh_kartochki, k)
    assert ok is False and "круги не совпадают" in detal, detal
    (tmp_path / "tabl" / "m_krug2_varianty.csv").unlink()
    (tmp_path / "kartochki" / "K2_varianty.json").write_text("{}", encoding="utf-8")  # карточка без реестра
    ok, detal = shag("карточки", D2.sh_kartochki, k)
    assert ok is False and "круги не совпадают" in detal, detal


def test_m_krug4_a3_tablica_kruga_s_drugim_hashem_nomera_ne_ok(tmp_path):
    _, k = krug1(tmp_path)
    f = tmp_path / "tabl" / "m_krug1_varianty.csv"
    stroki = list(csv.DictReader(f.open(encoding="utf-8", newline="")))
    stroki[0]["hash"], stroki[2]["hash"] = stroki[2]["hash"], stroki[0]["hash"]
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, list(stroki[0]))
    w.writeheader()
    w.writerows(stroki)
    f.write_bytes(buf.getvalue().encode("utf-8"))
    ok, detal = shag("карточки", D2.sh_kartochki, k)
    assert ok is False and "в карточке — другой вариант" in detal, detal


# --- замечание 4: шаги без тестов ---------------------------------------------------------------------------------------------
def test_m_krug4_a4_sverka_e1_na_kopii_reestra_isporchena_ne_ok(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "zagruzit_kartochku", NASTOYASHCHAYA_KARTOCHKA)  # здесь нужна настоящая карточка K1
    monkeypatch.setattr(K, "KARTOCHKI", ROOT / "docs/plany/diap/kartochki")
    reestr = tmp_path / "reestr_popytok.csv"
    reestr.write_bytes((ROOT / "docs/plany/diap/reestr_popytok.csv").read_bytes())
    k = SimpleNamespace(reestr=reestr)
    assert shag("E1", PR.sh_e1, k)[0] is True
    stroki = K.chitat_reestr(reestr)
    kart1 = json.loads((ROOT / "docs/plany/diap/kartochki/K1_varianty.json").read_text(encoding="utf-8"))
    h = M.hash_opisaniya(K.opisanie(kart1, "01", "S5"))
    i = next(i for i, r in enumerate(stroki) if r["hash"] == h)
    stroki[i]["S5_sharpe_ew"] = f"{float(stroki[i]['S5_sharpe_ew']) + 0.001:.6f}"  # Шарп варианта 01 — на 0,001 от эталона E1
    zapisat_stroki(reestr, stroki)
    ok, detal = shag("E1", PR.sh_e1, k)
    assert ok is False and "E1: расхождение" in detal, detal


def test_m_krug4_a4_reestr_iz_chastej_zelyonyj_i_krasnyj(tmp_path, monkeypatch):
    kesh, k = krug1(tmp_path)
    import m_chtenie
    monkeypatch.setattr(m_chtenie, "Kesh", lambda papka: kesh)
    ok, detal = shag("части", PR.sh_iz_chastej, k)
    assert ok is True and "8 строк воспроизведены" in detal, detal
    stroki = K.chitat_reestr(k.reestr)
    stroki[3]["S5_sharpe_ew" if stroki[3]["strategiya"] == "S5" else "S6_sharpe_ew"] = "0.123456"  # показатель не из частей
    zapisat_stroki(k.reestr, stroki)
    ok, detal = shag("части", PR.sh_iz_chastej, k)
    assert ok is False and "из частей" in detal, detal


def test_m_krug4_a4_reestr_iz_chastej_pozicii_chasti_izmeneny_krasnyj(tmp_path, monkeypatch):
    kesh, k = krug1(tmp_path)
    import m_chtenie
    monkeypatch.setattr(m_chtenie, "Kesh", lambda papka: kesh)
    r = K.chitat_reestr(k.reestr)[0]
    f = K._put_chasti(tmp_path / "kesh" / "krug1", r["hash"], "AAA")
    z = dict(np.load(f))
    z["pos"] = (-z["pos"]).astype(np.int8)
    np.savez(f, **z)
    ok, detal = shag("части", PR.sh_iz_chastej, k)
    assert ok is False and r["hash"] in detal, detal


def test_m_krug4_a4_tablicy_pereborka_raskhozhdenie_i_net_fajla_krasnye(tmp_path, monkeypatch):
    k = SimpleNamespace(kesh=tmp_path, reestr=tmp_path / "r.csv", tabl=tmp_path / "t")
    k.tabl.mkdir()
    (k.tabl / "m_a.csv").write_text("x\n1\n", encoding="utf-8")
    monkeypatch.setattr(PS, "sobrat_vse", lambda *a, **kw: {"m_a.csv": "x\n1\n"})
    assert shag("таблицы", PR.sh_tablicy, k)[0] is True
    (k.tabl / "m_a.csv").write_text("x\n2\n", encoding="utf-8")  # байты не те
    ok, detal = shag("таблицы", PR.sh_tablicy, k)
    assert ok is False and "m_a.csv" in detal
    (k.tabl / "m_a.csv").unlink()  # файла нет
    monkeypatch.setattr(PS, "sobrat_vse", lambda *a, **kw: {"m_a.csv": "x\n1\n"})
    assert shag("таблицы", PR.sh_tablicy, k)[0] is False
    assert PS.raskhozhdeniya({"m_a.csv": "x\n1\n", "m_b.csv": "y\n"}, k.tabl) == ["m_a.csv", "m_b.csv"]


def test_m_krug4_a4_dopusk_mery_5e_6_a_ne_5e_1(tmp_path):
    k = TP.kontekst(tmp_path)
    z = [0.5, 1.0, 0.9, 0.7, -2.0, 50.0]
    otkl, m, planka = M.mera_strategii(z, TP.CELI["S5"])
    M.zapisat_reestr(M.normirovat({"strategiya": "S5"}), {"S5": z}, otkl, m, planka, 1, k.reestr, "kl")
    for kol, d in (("otkl_sharpe_ew", 1e-4), ("mera_strategii", 1e-4), ("otkl_prosadka_pct", -3e-5)):
        TP.zapisat_tablicu(k.tabl, [TP.stroka_tablicy()])
        ok = shag("мера", PR.sh_mera, k)[0]
        TP.zapisat_tablicu(k.tabl, [TP.stroka_tablicy(isporcheno={kol: float(TP.stroka_tablicy()[kol]) + d})])
        assert ok is True and shag("мера", PR.sh_mera, k)[0] is False, kol
    TP.zapisat_tablicu(k.tabl, [TP.stroka_tablicy(isporcheno={"mera_strategii": float(TP.stroka_tablicy()["mera_strategii"]) + 2e-6})])
    assert shag("мера", PR.sh_mera, k)[0] is True  # в пределах округления файлов (6 знаков) — не красное


# --- замечание 5: файл подтверждений ключей -----------------------------------------------------------------------------------
def podtverzhdeniya(tmp_path, monkeypatch):
    """Синтетический круг, ключ строк «STAROJ», подтверждения пересчётом записаны в папку кэша; k.tek — текущий ключ."""
    kesh, k = krug1(tmp_path)
    stroki = K.chitat_reestr(k.reestr)
    zapisat_stroki(k.reestr, [{**r, "klyuch_vhodov": "STAROJ"} for r in stroki])
    podtv = P.pereschitat_krug("KX", 1, "test", kesh, tmp_path / "kesh", tmp_path / "tmp", 0, put_reestr=k.reestr)
    KL.zapisat_podtverzhdeniya(podtv, tmp_path / "kesh" / "pereschet_klyuchej.csv")
    import m_chtenie
    monkeypatch.setattr(D2, "Kesh", lambda papka: kesh)
    monkeypatch.setattr(KL, "tekushchie_klyuchi", lambda papka=None, stavka=None: {"test": podtv[0]["tekushchij_klyuch"], "validaciya": "V"})
    return kesh, k, podtv, m_chtenie


def perezapisat(k, tmp_path, podtv, **izmenenie):
    KL.zapisat_podtverzhdeniya([{**p, **izmenenie} if i == 0 else p for i, p in enumerate(podtv)], tmp_path / "kesh" / "pereschet_klyuchej.csv")


def test_m_krug4_a5_podtverzhdeniya_sootvetstvuyut_reestru_i_chastyam_ok(tmp_path, monkeypatch):
    _, k, podtv, _ = podtverzhdeniya(tmp_path, monkeypatch)
    ok, detal = shag("подтверждения", D2.sh_podtverzhdeniya, k)
    assert ok is True and "строк подтверждений 8" in detal, detal
    assert all(p["hash_pokazatelej"] and p["hash_pozicij"] for p in podtv)


def test_m_krug4_a5_dopisannaya_rukami_stroka_ne_ok(tmp_path, monkeypatch):
    _, k, podtv, _ = podtverzhdeniya(tmp_path, monkeypatch)
    ruki = {**podtv[0], "hash": "0123456789abcdef", "nomer": "99"}  # варианта нет в реестре
    KL.zapisat_podtverzhdeniya(podtv + [ruki], tmp_path / "kesh" / "pereschet_klyuchej.csv")
    ok, detal = shag("подтверждения", D2.sh_podtverzhdeniya, k)
    assert ok is False and "нет строки с ключом" in detal, detal
    # строка вариантa из реестра, ключ «подтверждён» руками: хэш показателей придуман
    perezapisat(k, tmp_path, podtv, hash_pokazatelej="0" * 16)
    ok, detal = shag("подтверждения", D2.sh_podtverzhdeniya, k)
    assert ok is False and "хэш показателей" in detal, detal


def test_m_krug4_a5_pokazateli_ili_pozicii_izmeneny_posle_podtverzhdeniya_ne_ok(tmp_path, monkeypatch):
    kesh, k, podtv, _ = podtverzhdeniya(tmp_path, monkeypatch)
    stroki = K.chitat_reestr(k.reestr)
    r0 = stroki[0]
    kol = r0["strategiya"] + "_dohodnost_pct"
    staroe = r0[kol]
    r0[kol] = f"{float(staroe) + 0.01:.6f}"
    zapisat_stroki(k.reestr, stroki)
    ok, detal = shag("подтверждения", D2.sh_podtverzhdeniya, k)
    assert ok is False and "хэш показателей" in detal, detal
    r0[kol] = staroe
    zapisat_stroki(k.reestr, stroki)
    assert shag("подтверждения", D2.sh_podtverzhdeniya, k)[0] is True  # реестр возвращён — снова зелёный
    f = K._put_chasti(tmp_path / "kesh" / "krug1", r0["hash"], "BBB")
    z = dict(np.load(f))
    z["pos"] = (-z["pos"]).astype(np.int8)
    np.savez(f, **z)
    ok, detal = shag("подтверждения", D2.sh_podtverzhdeniya, k)
    assert ok is False and "хэш позиций" in detal, detal


@pytest.mark.parametrize("kol,znach,chast", [("maks_raznost", "5.000e-01", "не совпало"), ("pozicii_sovpali", "нет", "не совпало"),
                                              ("tekushchij_klyuch", "DRUGOJ", "не текущий"), ("staryj_klyuch", "NET", "нет строки с ключом")])
def test_m_krug4_a5_podtverzhdenie_ne_sovpalo_ili_klyuch_ne_tekushchij_ne_ok(tmp_path, monkeypatch, kol, znach, chast):
    _, k, podtv, _ = podtverzhdeniya(tmp_path, monkeypatch)
    perezapisat(k, tmp_path, podtv, **{kol: znach})
    ok, detal = shag("подтверждения", D2.sh_podtverzhdeniya, k)
    assert ok is False and chast in detal, detal


def test_m_krug4_a5_staryj_format_bez_hashej_ne_ok(tmp_path, monkeypatch):
    _, k, podtv, _ = podtverzhdeniya(tmp_path, monkeypatch)
    f = tmp_path / "kesh" / "pereschet_klyuchej.csv"
    kol = [c for c in KL.KOLONKI if not c.startswith("hash_poz")]
    with open(f, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, kol, extrasaction="ignore")
        w.writeheader()
        w.writerows(podtv)
    ok, detal = shag("подтверждения", D2.sh_podtverzhdeniya, k)
    assert ok is False and "нет хэшей" in detal, detal
