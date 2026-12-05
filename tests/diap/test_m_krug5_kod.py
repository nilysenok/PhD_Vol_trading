"""M9a, замечания аналитика кода круга 4 (`krugi/ch4_kod.md`), п. 1–5 и 7: (1) восстановленная часть побайтно равна удалённой и у частей
без поля ключа (круг 1: 884 части до правила Д5), и у частей с ним; (2) `--pereschitat` не дописывает вторую строку с тем же хэшем —
отказ с понятным сообщением; (3) быстрая проверка честно пишет «подтверждения пересчётом не проверялись», полная пересчитывает
выборку (зерно — дата запуска); (4) мера, планка и «честный» у строк круга 0 — независимо, «честный» выводится из описания;
(5) печать реестра закреплена вне себя (HEAD), карточка круга без круга — НЕ OK, печать не ломается от нового столбца реестра;
(7) мёртвый код удалён, чтение формата части и реестра — по одной функции. Синтетика, кэш в памяти. Мутации — test_m_mutacii_integr.py."""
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
import m_proverka as PR  # noqa: E402
import m_proverka_dop as D2  # noqa: E402
import m_reestr as RE  # noqa: E402
import m_validaciya as VD  # noqa: E402
import m_vhody as V  # noqa: E402
import m_vosstanov as VO  # noqa: E402
import test_m_krug2_oblochka as OBL  # noqa: E402
import test_m_krug2_rezhim as RZ  # noqa: E402
import test_m_krug4_proverka as P4  # noqa: E402
import test_m_proverka as TP  # noqa: E402


@pytest.fixture(autouse=True)
def karta_podmena(monkeypatch, tmp_path):
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: OBL.KART)
    (tmp_path / "kartochki").mkdir()
    (tmp_path / "kartochki" / "K1_varianty.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(K, "KARTOCHKI", tmp_path / "kartochki")


def krug1(tmp_path):
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k)
    return k, SimpleNamespace(tabl=tmp_path / "tabl", reestr=tmp_path / "reestr.csv", kesh=tmp_path / "kesh")


# --- замечание 1: восстановленная часть побайтно равна удалённой --------------------------------------------------------------
def v_staryj_vid(pk, krome=None):
    """Все части папки круга (кроме варианта krome) — без поля ключа (как 884 части круга 1, записанные до правила Д5)."""
    for p in sorted((pk / "chast").glob("*.npz")):
        h, t = p.stem.split("_", 1)
        if h != krome:
            c = K.chitat_chast(pk, h, t)
            K.zapisat_chast(pk, h, t, c["i0"], c["pos"], c["karta"], None)


def test_m_krug5_a1_chast_bez_polya_klyucha_vosstanavlivaetsya_pobajtno_bez_polya(tmp_path):
    """Причина прежних «0 из 17»: восстановление всегда писало поле `klyuch`, которого у старых частей нет. Теперь форма берётся у
    уцелевших частей варианта."""
    k, _ = krug1(tmp_path)
    pk = tmp_path / "kesh" / "krug1"
    v_staryj_vid(pk)
    h = K.chitat_reestr(tmp_path / "reestr.csv")[0]["hash"]
    chast = K._put_chasti(pk, h, "AAA")
    bylo = chast.read_bytes()
    assert "klyuch" not in np.load(chast).files
    chast.unlink()
    OBL.progon(tmp_path, 1, kesh=k)  # одна команда повтора: восстановление, без второй строки реестра
    assert chast.read_bytes() == bylo and "klyuch" not in np.load(chast).files
    assert len(K.chitat_reestr(tmp_path / "reestr.csv")) == 8


def test_m_krug5_a1_vse_chasti_varianta_udaleny_forma_po_sosednim_chastyam_kruga(tmp_path):
    k, _ = krug1(tmp_path)
    pk = tmp_path / "kesh" / "krug1"
    v_staryj_vid(pk)
    h = K.chitat_reestr(tmp_path / "reestr.csv")[0]["hash"]
    bylo = {t: K._put_chasti(pk, h, t).read_bytes() for t in k.tikery}
    for t in k.tikery:
        K._put_chasti(pk, h, t).unlink()
    OBL.progon(tmp_path, 1, kesh=k)
    assert {t: K._put_chasti(pk, h, t).read_bytes() for t in k.tikery} == bylo  # 3 из 3, а не 0 из 3


def test_m_krug5_a1_chast_s_polem_klyucha_vosstanavlivaetsya_pobajtno_s_polem(tmp_path):
    k, _ = krug1(tmp_path)
    pk = tmp_path / "kesh" / "krug1"
    h = K.chitat_reestr(tmp_path / "reestr.csv")[0]["hash"]
    chast = K._put_chasti(pk, h, "BBB")
    bylo, kl = chast.read_bytes(), K.klyuch_chasti(pk, h, "BBB")
    assert kl and K.chitat_chast(pk, h, "BBB")["klyuch"] == kl
    chast.unlink()
    OBL.progon(tmp_path, 1, kesh=k)
    assert chast.read_bytes() == bylo and K.klyuch_chasti(pk, h, "BBB") == kl


def test_m_krug5_a1_ucelevshie_chasti_varianta_s_polem_sredi_sosednih_bez_polya_forma_varianta(tmp_path):
    """Форма берётся у уцелевших частей САМОГО варианта, а не у соседей: в круге все варианты старого вида, у этого — с полем ключа."""
    k, _ = krug1(tmp_path)
    pk = tmp_path / "kesh" / "krug1"
    h = K.chitat_reestr(tmp_path / "reestr.csv")[0]["hash"]
    v_staryj_vid(pk, krome=h)
    chast = K._put_chasti(pk, h, "BBB")
    bylo, kl = chast.read_bytes(), K.klyuch_chasti(pk, h, "BBB")
    assert kl  # у этого варианта поле ключа есть
    chast.unlink()
    OBL.progon(tmp_path, 1, kesh=k)
    assert chast.read_bytes() == bylo and K.klyuch_chasti(pk, h, "BBB") == kl
    # ключ восстановленной части — ключ уцелевших частей варианта (а не ключ строки реестра и не форма соседей)
    row = K.chitat_reestr(tmp_path / "reestr.csv")[0]
    for t in k.tikery:
        c = K.chitat_chast(pk, h, t)
        K.zapisat_chast(pk, h, t, c["i0"], c["pos"], c["karta"], "STARYJ")
    assert VO.klyuch_chastej(pk, h, k.tikery, row) == "STARYJ" and row["klyuch_vhodov"] != "STARYJ"
    K._put_chasti(pk, h, "BBB").unlink()
    assert VO.klyuch_chastej(pk, h, k.tikery, row) == "STARYJ"  # уцелели две части из трёх
    for t in k.tikery:  # у уцелевших частей разные ключи (так не бывает) — форма соседей / ключ строки
        K._put_chasti(pk, h, t).unlink(missing_ok=True)
    assert VO.klyuch_chastej(pk, h, k.tikery, row) is None  # частей варианта нет, у соседей поля ключа нет — часть без поля


def test_m_krug5_a1_chitat_chast_edinstvennoe_mesto_formata(tmp_path):
    """None — поля ключа нет; строка — есть (в том числе пустая): различие нужно восстановлению; остальные чтения идут через неё."""
    pk = tmp_path / "krug1"
    (pk / "chast").mkdir(parents=True)
    pos, karta = np.array([1, 0, -1], dtype=np.int8), [("S5", "AAA", "2022-01-03", [3])]
    K.zapisat_chast(pk, "h", "AAA", 4, pos, karta, None)
    K.zapisat_chast(pk, "h", "BBB", 4, pos, karta, "")
    a, b = K.chitat_chast(pk, "h", "AAA"), K.chitat_chast(pk, "h", "BBB")
    assert a["klyuch"] is None and b["klyuch"] == "" and a["i0"] == 4 and a["karta"] == [tuple(karta[0])]
    assert K.klyuch_chasti(pk, "h", "AAA") == K.klyuch_chasti(pk, "h", "BBB") == ""
    pk2 = tmp_path / "krug2"  # та же бумага, но с полем ключа: хэш позиций от поля ключа не зависит
    (pk2 / "chast").mkdir(parents=True)
    K.zapisat_chast(pk2, "h", "AAA", 4, pos, karta, "KL")
    assert KL.hash_pozicij(pk, "h", ["AAA"]) == KL.hash_pozicij(pk2, "h", ["AAA"])


# --- замечание 2: --pereschitat не дописывает вторую строку --------------------------------------------------------------------
def test_m_krug5_a2_zapis_togo_zhe_hasha_s_drugim_klyuchom_otkaz(tmp_path):
    krug1(tmp_path)
    reestr = tmp_path / "reestr.csv"
    r0 = K.chitat_reestr(reestr)[0]
    do, pechat = reestr.read_bytes(), PE.put_pechati(reestr).read_bytes()
    v, z = M.normirovat(json.loads(r0["opisanie"])), [float(r0[f"{r0['strategiya']}_{k}"]) for k in M.POKAZ]
    with pytest.raises(RE.PovtorKhesha, match="второй строки с тем же хэшем не бывает"):
        RE.zapisat_reestr(v, {r0["strategiya"]: z}, [0.1] * 6, 0.1, "П10", 1, reestr, "DRUGOJ")
    assert reestr.read_bytes() == do and PE.put_pechati(reestr).read_bytes() == pechat
    assert RE.zapisat_reestr(v, {r0["strategiya"]: z}, [0.1] * 6, 0.1, "П10", 1, reestr, r0["klyuch_vhodov"]) == (False, 8)  # тот же ключ — не дубль


def test_m_krug5_a2_validaciya_pereschitat_otkaz_tablica_ne_menyaetsya(tmp_path):
    kv, put = RZ.kesh_iz(False), tmp_path / "m_validaciya.csv"
    VD.zapustit_validaciyu("KX", 1, 0, tmp_path / "kesh", strategii=("S5",), kesh=kv, put=put)
    kl = KL.tekushchie_klyuchi(None)["validaciya"]
    put.write_bytes(put.read_bytes().replace(kl.encode(), b"STAROJ"))  # строки посчитаны «при прежних входах», подтверждения нет
    do = put.read_bytes()
    with pytest.raises(V.OtkazVhodov, match="--pereschitat отказан"):
        VD.zapustit_validaciyu("KX", 1, 0, tmp_path / "kesh", strategii=("S5",), kesh=kv, put=put, pereschitat=True)
    assert put.read_bytes() == do
    with pytest.raises(V.OtkazVhodov, match="подтверждения пересчётом нет"):  # без флага — прежний отказ
        VD.zapustit_validaciyu("KX", 1, 0, tmp_path / "kesh", strategii=("S5",), kesh=kv, put=put)


# --- замечание 3: быстрая проверка честна, полная пересчитывает выборку ---------------------------------------------------------
def test_m_krug5_a3_bystraya_proverka_pishet_chto_podtverzhdeniya_ne_pereschityvalis(tmp_path, monkeypatch):
    _, k, _, _ = P4.podtverzhdeniya(tmp_path, monkeypatch)
    k.bystraya = True
    ok, detal = PR.vypolnit("подтверждения", D2.sh_podtverzhdeniya, k, 120)
    assert ok is True and "НЕ проверялись" in detal, detal
    k.bystraya = False
    ok, detal = PR.vypolnit("подтверждения", D2.sh_podtverzhdeniya, k, 120)
    assert ok is True and "НЕ проверялись" not in detal, detal


def test_m_krug5_a3_vyborka_zerno_iz_daty_ne_menshe_treh_i_zapisano_v_vyvode(tmp_path, monkeypatch):
    _, k, podtv, _ = P4.podtverzhdeniya(tmp_path, monkeypatch)
    k.zerno, k.processy = 20261205, 0
    ok, detal = PR.vypolnit("выборочно", D2.sh_podtv_vyborochno, k, 300)
    assert ok is True and "зерно 20261205 (дата запуска)" in detal and "пересчитано движком 3 из 8" in detal, detal
    a, b = D2.vybrat_podtverzhdeniya(podtv, 20261205), D2.vybrat_podtverzhdeniya(podtv, 20261206)
    assert len(a) == 3 and a == D2.vybrat_podtverzhdeniya(podtv, 20261205) and a != b  # зерно определяет выборку
    assert len(D2.vybrat_podtverzhdeniya(podtv[:2], 1)) == 2 and D2.zerno_zapuska(SimpleNamespace()) > 20260101  # дата запуска как зерно


def test_m_krug5_a3_pravka_pozicij_s_verno_poschitannymi_hashami_lovitsya_tolko_vyborochnym_pereschetom(tmp_path, monkeypatch):
    """Дыра ch4_kod п. 4: в части позиций правка, хэши подтверждений посчитаны заново. Статическая проверка зелёная, пересчёт — красный."""
    kesh, k, podtv, _ = P4.podtverzhdeniya(tmp_path, monkeypatch)
    pk, h0 = tmp_path / "kesh" / "krug1", podtv[0]["hash"]
    c = K.chitat_chast(pk, h0, "AAA")
    pos = np.array(c["pos"]).copy()
    pos[len(pos) // 2] = 1 - pos[len(pos) // 2] if pos[len(pos) // 2] in (0, 1) else 0
    K.zapisat_chast(pk, h0, "AAA", c["i0"], pos, c["karta"], K.klyuch_chasti(pk, h0, "AAA"))
    novye = [{**p, "hash_pozicij": KL.hash_pozicij(pk, p["hash"], kesh.tikery)} if p["hash"] == h0 else p for p in podtv]
    KL.zapisat_podtverzhdeniya(novye, tmp_path / "kesh" / "pereschet_klyuchej.csv")
    assert PR.vypolnit("подтверждения", D2.sh_podtverzhdeniya, k, 120)[0] is True  # хэши сходятся: статическая проверка слепа
    k.zerno, k.processy = 1, 0
    monkeypatch.setattr(D2, "vybrat_podtverzhdeniya", lambda podtv_, zerno, chislo=3: podtv_[:3])  # выборка из трёх, среди них — строка с правкой позиций
    ok, detal = PR.vypolnit("выборочно", D2.sh_podtv_vyborochno, k, 300)
    assert ok is False and "пересчёт не совпал" in detal and h0 in detal, detal


# --- замечание 4: мера, планка и «честный» у строк круга 0 ---------------------------------------------------------------------
def dobavit_krug0(k, chestnyj_opisanie=False):
    """Строка круга 0 (пара S5 + S6 без strategiya): потолок (описание с номерами конфигураций) или эталон (описание из полей)."""
    z = {"S5": [0.5, 1.0, 0.9, 0.7, -2.0, 50.0], "S6": [1.5, 2.0, 2.5, 1.0, -3.0, 55.0]}
    otkl, m, planka = M.mera(z, TP.CELI)
    v = ({"ansambl": 10, "chestnyj": True, "nechestnoe_okno": False} if chestnyj_opisanie
         else {"potolok": "а", "chestnyj": False, "konfiguracii": {"S5": {}, "S6": {}}})
    RE.zapisat_reestr(v, z, otkl, m, planka, 0, k.reestr, "kl")
    return K.chitat_reestr(k.reestr)[-1]


def test_m_krug5_a4_mera_planka_kruga_0_nezavisimo_i_podmena_krasnaya(tmp_path):
    _, k = krug1(tmp_path)
    dobavit_krug0(k)
    assert PR.vypolnit("мера", PR.sh_mera, k, 60)[0] is True
    ishodnoe = k.reestr.read_bytes()
    for kol, znach in (("mera", "0.001"), ("planka", "П5"), ("otkl_S6_sharpe_ew", "0.5"), ("S5_prosadka_pct", "-5.0")):
        k.reestr.write_bytes(ishodnoe)  # каждая подмена — отдельно от прежних
        stroki = K.chitat_reestr(k.reestr)
        stroki[-1][kol] = znach
        P4.zapisat_stroki(k.reestr, stroki)
        ok, detal = PR.vypolnit("мера", PR.sh_mera, k, 60)
        assert ok is False and "круг 0" in detal, (kol, detal)


def test_m_krug5_a4_chestnyj_vyvoditsya_iz_opisaniya_podmena_ne_ok(tmp_path):
    _, k = krug1(tmp_path)
    dobavit_krug0(k)  # потолок: параметры подобраны задним числом — «нет»
    dobavit_krug0(k, chestnyj_opisanie=True)  # эталон: окно не включает год — «да»
    assert PR.vypolnit("мера", PR.sh_mera, k, 60)[0] is True
    for i, podmena in ((-2, "да"), (-1, "нет")):
        stroki = K.chitat_reestr(k.reestr)
        stroki[i]["chestnyj"] = podmena
        P4.zapisat_stroki(k.reestr, stroki)
        ok, detal = PR.vypolnit("мера", PR.sh_mera, k, 60)
        assert ok is False and "«честный»" in detal, (i, detal)
        stroki[i]["chestnyj"] = {"да": "нет", "нет": "да"}[podmena]
        P4.zapisat_stroki(k.reestr, stroki)
    assert PR.chestnyj_po_opisaniyu({"nechestnoe_okno": True}) is False and PR.chestnyj_po_opisaniyu({"potolok": "б"}) is False
    assert PR.chestnyj_po_opisaniyu({"konfiguracii": {}}) is False and PR.chestnyj_po_opisaniyu({"nechestnoe_okno": False}) is True


# --- замечание 5: печать закреплена вне себя -------------------------------------------------------------------------------------
def test_m_krug5_a5_pechat_na_head_prefiks_nyneshnej_pereschitannaya_pechat_ne_ok(tmp_path, monkeypatch):
    _, k = krug1(tmp_path)
    pp = PE.put_pechati(k.reestr)
    head = PE.chitat(pp)[:6]  # «коммит HEAD»: первые 6 строк печати
    monkeypatch.setattr(PE, "pechat_v_head", lambda put: (head, ""))
    ok, detal = PR.vypolnit("реестр", PR.sh_reestr, k, 60)
    assert ok is True and "печать на HEAD — начало нынешней (6 строк)" in detal, detal
    stroki = K.chitat_reestr(k.reestr)  # описание изменено, печать пересчитана после правки (цепочка сходится сама с собой)
    stroki[2]["mera"] = "9.999999"
    P4.zapisat_stroki(k.reestr, stroki)
    pred, novye = "", []
    for i, r in enumerate(stroki, 1):
        p = PE.stroka_pechati(i, r, PE.chitat(pp)[i - 1]["nomer"], pred)
        novye.append(p)
        pred = p["cepochka"]
    with open(pp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, PE.KOLONKI)
        w.writeheader()
        w.writerows(novye)
    assert PE.nesovpadeniya(K.chitat_reestr(k.reestr), PE.chitat(pp)) == []  # сама с собой печать сходится — прежние проверки слепы
    ok, detal = PR.vypolnit("реестр", PR.sh_reestr, k, 60)
    assert ok is False and "расходится с коммитом HEAD" in detal, detal


def test_m_krug5_a5_net_git_chestnaya_stroka_ne_sverono_s_kommitom(tmp_path, monkeypatch):
    _, k = krug1(tmp_path)
    ok, detal = PR.vypolnit("реестр", PR.sh_reestr, k, 60)  # реестр вне копии: git не сверит
    assert ok is True and "не сверено с коммитом" in detal and "печать на HEAD" not in detal, detal
    monkeypatch.setattr(PE.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("git")))
    assert PE.pechat_v_head(k.reestr)[0] is None
    chislo, plohie, prichina = PE.sverit_s_head(k.reestr, PE.chitat(PE.put_pechati(k.reestr)))
    assert chislo is None and plohie == [] and prichina
    head = PE.chitat(PE.put_pechati(k.reestr))
    monkeypatch.setattr(PE, "pechat_v_head", lambda put: (head, ""))
    assert PE.sverit_s_head(k.reestr, head[:-2])[1] and "удалены" in PE.sverit_s_head(k.reestr, head[:-2])[1][-1]  # строки печати удалены


def test_m_krug5_a5_krug_s_kartochkoj_md_bez_kruga_ne_ok(tmp_path):
    """Удаление круга целиком (json карточки, строки реестра, таблица) при оставшейся карточке K<N>.md — НЕ OK."""
    _, k = krug1(tmp_path)
    assert PR.vypolnit("карточки", D2.sh_kartochki, k, 60)[0] is True
    (tmp_path / "kartochki" / "K2.md").write_text("# карточка круга 2", encoding="utf-8")  # объявлена, круга нет
    ok, detal = PR.vypolnit("карточки", D2.sh_kartochki, k, 60)
    assert ok is False and "объявлена" in detal and "['2']" in detal, detal


def test_m_krug5_a5_novyj_stolbec_reestra_pechat_ne_lomaet(tmp_path, monkeypatch):
    """Печать считается по перечню столбцов, записанному в ней (stolbcy): добавление столбца реестра прежние строки не красит и новые
    пишутся с новым перечнем."""
    _, k = krug1(tmp_path)
    pechat = PE.chitat(PE.put_pechati(k.reestr))
    assert PE.stolbcy_stroki(pechat[0]) == [c for c in RE.KOLONKI_REESTRA if c != "klyuch_vhodov"]
    monkeypatch.setattr(RE, "KOLONKI_REESTRA", RE.KOLONKI_REESTRA + ["novyj_stolbec"])
    stroki = [{**r, "novyj_stolbec": "x"} for r in K.chitat_reestr(k.reestr)]
    assert PE.nesovpadeniya(stroki, pechat) == [], "новый столбец реестра сломал печать прежних строк"
    assert PE.nesovpadeniya(stroki, [{**p, "stolbcy": ""} for p in pechat]) == []  # строки до M9a: перечень по умолчанию (STOLBCY_M8A)
    stroki[0]["mera"] = "9"
    assert PE.nesovpadeniya(stroki, pechat)  # изменение прежнего столбца по-прежнему красное
    assert PE.sha_stroki(stroki[1], PE.STOLBCY_M8A) == pechat[1]["sha_stroki"]  # перечень M8a — явный, от реестра не зависит
    assert "novyj_stolbec" in PE.tekushchie_stolbcy()  # а новые строки пишутся с перечнем, включающим новый столбец


def test_m_krug5_a5_pechat_prezhnego_formata_bez_stolbcy_dopisyvaetsya_v_svoyom_formate(tmp_path):
    """Файл печати без столбца stolbcy (реестр до M9a) продолжается строками того же формата — шапка и строки не расходятся."""
    _, k = krug1(tmp_path)
    pp = PE.put_pechati(k.reestr)
    star = "".join(l.rsplit(",", 1)[0] + "\r\n" for l in pp.read_bytes().decode("utf-8").splitlines())  # без последнего столбца
    pp.write_bytes(star.encode("utf-8"))
    assert PE.nesovpadeniya(K.chitat_reestr(k.reestr), PE.chitat(pp)) == []
    v = M.normirovat({"strategiya": "S5", "ansambl": 20})
    RE.zapisat_reestr(v, {"S5": [0.1] * 6}, [0.1] * 6, 0.1, "П10", 1, k.reestr, "k", nomer="09")
    assert pp.read_text(encoding="utf-8").splitlines()[0].endswith("cepochka") and "stolbcy" not in pp.read_text(encoding="utf-8")
    assert PE.nesovpadeniya(K.chitat_reestr(k.reestr), PE.chitat(pp)) == []


# --- замечание 7: мёртвый код и одно чтение ---------------------------------------------------------------------------------------
def test_m_krug5_a7_mertvyj_kod_udalyon():
    import m_pereschet as P
    assert not any(hasattr(K, x) for x in ("zapolnit_klyuch_e1",)) and not hasattr(P, "zapolnit_klyuchi")
    assert not hasattr(RE, "migrirovat_reestr") and not hasattr(M, "migrirovat_reestr") and not hasattr(VD, "migrirovat_tablicu")
    assert not hasattr(RE, "DOBAVLENNYE") and not hasattr(M, "DOBAVLENNYE")
    import m_krug as KK
    assert "--zapolnit-klyuch-e1" not in Path(KK.__file__).read_text(encoding="utf-8")


def test_m_krug5_a7_chtenie_reestra_odna_funkciya(tmp_path):
    """m_krug, m_pechat и m_ustojch_varianty читают реестр функцией m_reestr.chitat_reestr: подмена даёт ту же подмену везде."""
    import m_ustojch_varianty as UV
    _, k = krug1(tmp_path)
    r0 = K.chitat_reestr(k.reestr)[0]
    assert K.chitat_reestr(k.reestr) == RE.chitat_reestr(k.reestr) == PE.chitat_reestr(k.reestr) == PE.chitat(k.reestr)
    assert UV.stroka_reestra(r0["strategiya"], r0["hash"], k.reestr) == r0
    with pytest.raises(UV.OtkazVarianta, match="не найден"):
        UV.stroka_reestra("S5", "0000000000000000", k.reestr)
    buf = io.StringIO()  # чтение формата части одно (chitat_chast): хэш позиций и чтение частей совпадают с ним
    c = K.chitat_chast(tmp_path / "kesh" / "krug1", r0["hash"], "AAA")
    itog, karta = K.prochitat_chasti(tmp_path / "kesh" / "krug1", r0["hash"], ["AAA"])
    assert itog["AAA"][0] == c["i0"] and np.array_equal(itog["AAA"][1], c["pos"]) and karta == c["karta"] and buf.getvalue() == ""
