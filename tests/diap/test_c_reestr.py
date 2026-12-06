"""Ц3, Т3.1 и Т3.7: реестр только на дополнение и его печать; `--check` краснеет от правки, удаления, перестановки строки."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_reestr as RE  # noqa: E402
import test_c_progon as P  # noqa: E402


def _stroka(h="aaaaaaaaaaaaaaaa", strategiya="S5", **kw):
    return {"krug": 7, "kartochka": "C7", "nomer_v_kartochke": 1, "strategiya": strategiya, "hash": h, "opisanie": '{"strategiya":"S5"}',
            "R_sharpe_ew": 0.5, "R_n_dnej": 1000, "R_vhodov": 12, "R_mera": 0.3, "pustoj": 0, "dopushchen": 1, "sha_koda": "sha-1",
            "klyuch_vhodov": "kl", **kw}


def _perepisat(papka, izmenit):
    """Правка файла реестра мимо `dopisat` (то, чего печать обязана не пропустить): `izmenit(заголовок, строки) → строки`."""
    put = RE.put_reestra(papka)
    with open(put, encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        zag, stroki = next(rd), list(rd)
    stroki = izmenit(zag, stroki)
    with open(put, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(zag)
        w.writerows(stroki)


def _tri(papka):
    for h in ("a" * 16, "b" * 16, "c" * 16):
        RE.dopisat(_stroka(h), papka)


def test_kolonki_po_kontraktu():
    k = RE.KOLONKI
    assert k[:9] == ["v", "nomer", "vremya", "krug", "kartochka", "nomer_v_kartochke", "strategiya", "hash", "opisanie"]
    assert k[9:18] == [f"R_{x}" for x in ("sharpe_ew", "sharpe_ew_252", "dohodnost_pct", "prosadka_pct", "dolya_pribylnyh_dnej_pct",
                                          "ekspoziciya_pct", "sdelok_vhodov_v_god", "n_dnej", "vhodov")]
    assert k[18:27][0] == "R1_sharpe_ew" and k[27:36][0] == "R2_sharpe_ew" and k[36:42] == [
        "R_mera", "pustoj", "dopushchen", "povtor_stroki", "sha_koda", "klyuch_vhodov"]
    assert len(k) == len(set(k)) == 44 and RE.KOLONKI_PECHATI == ["v", "nomer", "hash", "sha_stroki", "cepochka"]


def test_dopisat_nomera_i_formaty(tmp_path):
    assert [RE.dopisat(_stroka(h), tmp_path) for h in ("a" * 16, "b" * 16)] == [1, 2]
    r = RE.chitat(tmp_path)
    assert [x["nomer"] for x in r] == ["1", "2"] and r[0]["v"] == "1" and r[0]["R_sharpe_ew"] == "0.500000" and r[0]["R_n_dnej"] == "1000"
    assert r[0]["R1_sharpe_ew"] == "" and r[0]["vremya"] != ""      # не заданное — пусто (NaN), время — по часам
    assert RE.fmt("x", float("nan")) == "" and RE.fmt("x", 0.1234567) == "0.123457" and RE.fmt("x", -1e-9) == "0.000000"
    assert RE.fmt("R_n_dnej", 5.0) == "5" and RE.fmt("x", True) == "1" and RE.fmt("x", None) == ""


def test_pechat_cepochka_po_formule(tmp_path):
    _tri(tmp_path)
    r, p = RE.chitat(tmp_path), RE.chitat_csv(RE.put_pechati(tmp_path))
    assert [x["nomer"] for x in p] == ["1", "2", "3"] and [x["hash"] for x in p] == [x["hash"] for x in r]
    pred = ""
    for i, (a, b) in enumerate(zip(r, p), 1):
        sha = hashlib.sha256(json.dumps([a[k] for k in RE.KOLONKI], ensure_ascii=False).encode()).hexdigest()
        assert b["sha_stroki"] == sha                                # известный ответ: sha по значениям столбцов в порядке KOLONKI
        assert b["cepochka"] == hashlib.sha256(f"{pred}|{sha}|{i}".encode()).hexdigest()
        pred = b["cepochka"]
    assert RE.proverit_pechat(tmp_path) == []


def test_pustoj_reestr_pechat_cela(tmp_path):
    assert RE.proverit_pechat(tmp_path) == [] and RE.chitat(tmp_path) == []


def test_povtor_haha_popytka_odna(tmp_path):
    RE.dopisat(_stroka("a" * 16), tmp_path)
    RE.dopisat(_stroka("a" * 16, sha_koda="sha-2"), tmp_path)       # тот же вариант на другом коде
    RE.dopisat(_stroka("a" * 16, strategiya="S6"), tmp_path)        # тот же хэш у другой стратегии — другая пара
    RE.dopisat(_stroka("b" * 16), tmp_path)
    r = RE.chitat(tmp_path)
    assert [x["povtor_stroki"] for x in r] == ["", "1", "", ""]
    assert RE.popytki(r, "S5") == 2 and RE.popytki(r, "S6") == 1 and RE.popytki(r, "S7") == 0


def test_pravka_staroj_stroki_lovitsya(tmp_path):
    _tri(tmp_path)
    _perepisat(tmp_path, lambda z, s: [s[0], [x if i != z.index("R_sharpe_ew") else "9.000000" for i, x in enumerate(s[1])], s[2]])
    plohie = RE.proverit_pechat(tmp_path)
    assert len(plohie) == 1 and "строка 2" in plohie[0] and "изменены" in plohie[0]
    with pytest.raises(RE.PechatNeSoshlas):                          # дописывать в испорченный реестр нельзя
        RE.dopisat(_stroka("d" * 16), tmp_path)
    assert len(RE.chitat(tmp_path)) == 3 and len(RE.chitat_csv(RE.put_pechati(tmp_path))) == 3


def test_pravka_s_peresborkoj_sha_bez_cepochki_lovitsya(tmp_path):
    """Правка строки вместе с её sha в печати: sha сходится, цепочка — нет."""
    _tri(tmp_path)
    _perepisat(tmp_path, lambda z, s: [s[0], [x if i != z.index("R_sharpe_ew") else "9.000000" for i, x in enumerate(s[1])], s[2]])
    p = RE.chitat_csv(RE.put_pechati(tmp_path))
    p[1]["sha_stroki"] = RE.sha_stroki(RE.chitat(tmp_path)[1])
    with open(RE.put_pechati(tmp_path), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, RE.KOLONKI_PECHATI, lineterminator="\n")
        w.writeheader()
        w.writerows(p)
    plohie = RE.proverit_pechat(tmp_path)
    assert len(plohie) >= 1 and "строка 2: цепочка печати не сходится" in plohie[0]


def test_udalenie_i_perestanovka_lovyatsya(tmp_path):
    _tri(tmp_path)
    _perepisat(tmp_path, lambda z, s: [s[0], s[2]])                   # удалена строка 2
    assert RE.proverit_pechat(tmp_path)
    _perepisat(tmp_path, lambda z, s: [s[1], s[0]])                   # осталась перестановка
    plohie = RE.proverit_pechat(tmp_path)
    assert plohie and any("номер" in p or "хэш" in p for p in plohie)


def test_perestanovka_s_ischeznoveniem_nomerov(tmp_path):
    _tri(tmp_path)
    _perepisat(tmp_path, lambda z, s: [s[0], s[2], s[1]])             # строки 2 и 3 поменялись местами, номера внутри строк прежние
    assert RE.proverit_pechat(tmp_path)


def test_stroka_bez_pechati_lovitsya(tmp_path):
    _tri(tmp_path)
    with open(RE.put_reestra(tmp_path), "a", encoding="utf-8", newline="") as f:   # строка дописана мимо `dopisat`
        csv.DictWriter(f, RE.KOLONKI, lineterminator="\n").writerow({"v": 1, "nomer": 4, "hash": "d" * 16, "strategiya": "S5"})
    assert RE.proverit_pechat(tmp_path) == ["строк в реестре 4, в печати 3"]
    with pytest.raises(RE.PechatNeSoshlas):
        RE.dopisat(_stroka("e" * 16), tmp_path)


def test_dopisat_pishet_pechat_vmeste_so_strokoj(tmp_path):
    RE.dopisat(_stroka(), tmp_path)
    assert len(RE.chitat_csv(RE.put_pechati(tmp_path))) == 1 == len(RE.chitat(tmp_path))      # M: запись без печати — строк печати 0


def test_pechat_est_reestra_net(tmp_path):
    _tri(tmp_path)
    RE.put_reestra(tmp_path).unlink()
    assert RE.proverit_pechat(tmp_path) == ["строк в реестре 0, в печати 3"]


def test_dopisat_otkazy(tmp_path):
    with pytest.raises(ValueError, match="strategiya"):
        RE.dopisat({"hash": "x"}, tmp_path)
    with pytest.raises(ValueError, match="столбцов нет"):
        RE.dopisat({**_stroka(), "lishnee": 1}, tmp_path)
    assert not RE.put_reestra(tmp_path).exists()


def test_zagolovok_chuzhogo_formata_otkaz(tmp_path):
    _tri(tmp_path)
    strok = RE.put_reestra(tmp_path).read_text(encoding="utf-8").splitlines()
    RE.put_reestra(tmp_path).write_text("\n".join([strok[0] + ",lishnij"] + [s + "," for s in strok[1:]]) + "\n", encoding="utf-8")
    assert RE.proverit_pechat(tmp_path) == []                       # значения прежние, печать цела; но формат файла другой
    with pytest.raises(ValueError, match="заголовок"):
        RE.dopisat(_stroka("f" * 16), tmp_path)


def test_klyuch_vhodov_po_formule(tmp_path):
    f = tmp_path / "celi.csv"
    f.write_text("a,b\n1,2\n", encoding="utf-8")
    ozhid = hashlib.sha256(("RYNOK" + "SHA" + hashlib.sha256(f.read_bytes()).hexdigest()).encode()).hexdigest()
    assert RE.klyuch_vhodov("RYNOK", "SHA", f) == ozhid != RE.klyuch_vhodov("RYNOK", "SHB", f) != RE.klyuch_vhodov("RYNOKb", "SHA", f)
    assert len(RE.klyuch_vhodov("a", "b")) == 64                    # настоящий celi_chestnyj.csv


def test_ravny_dopusk_i_pustota():
    assert RE.ravny("1.0000004", "1.000000") and not RE.ravny("1.0000030", "1.000000")
    assert RE.ravny("", "") and not RE.ravny("", "0.000000") and not RE.ravny("0", "")


# ---------- Т3.7: --check ----------

def test_check_krasnyj_ot_pravki_staroj_stroki(tmp_path):
    P.zapolnit(tmp_path)
    kod, vyv = C.check(tmp_path, papka_kart=tmp_path / "net", **P.mody())
    assert kod == 0 and "цела" in vyv[0] and "сверено 3" in vyv[1]
    _perepisat(tmp_path, lambda z, s: [[x if i != z.index("R_mera") else "0.000001" for i, x in enumerate(s[0])], s[1], s[2]])
    kod, vyv = C.check(tmp_path, papka_kart=tmp_path / "net", **P.mody())
    assert kod == 1 and "НЕ ЦЕЛА" in vyv[0]


def test_check_krasnyj_ot_pravki_s_peresborkoj_pechati(tmp_path):
    """Число изменено вместе с печатью (печать цела): красным делает пересчёт."""
    P.zapolnit(tmp_path)
    ch = dict(RE.chitat(tmp_path)[1])
    ch["R_dohodnost_pct"] = float(ch["R_dohodnost_pct"]) + 0.01
    RE.dopisat(ch, tmp_path)
    kod, vyv = C.check(tmp_path, papka_kart=tmp_path / "net", **P.mody())
    assert kod == 1 and "печать реестра: цела" in vyv[0] and "РАСХОЖДЕНИЯ" in vyv[1] and "R_dohodnost_pct" in vyv[1]


# ---------- Ц5а: печать против последнего коммита, пересчёт при смене кода ----------

def _v_proekte(monkeypatch, tmp_path):
    """Каталог cel внутри «проекта» (ROOT подменён): путь печати относительно ROOT — `cel/reestr_pechat.csv`."""
    monkeypatch.setattr(RE, "ROOT", tmp_path)
    return tmp_path / "cel"


def test_pechat_protiv_git_srezan_hvost_pravka_perestanovka(tmp_path, monkeypatch):
    cel = _v_proekte(monkeypatch, tmp_path)
    _tri(cel)
    nov = RE.put_pechati(cel).read_text(encoding="utf-8")
    head = nov.splitlines()
    zapros = []

    def git(imya):
        zapros.append(imya)
        return "\n".join(head) + "\n"
    assert RE.sverit_s_git(cel, git)[0] == [] and zapros == ["cel/reestr_pechat.csv"]
    RE.dopisat(_stroka("d" * 16), cel)                                              # новые строки в конце — норма
    ok, soob = RE.sverit_s_git(cel, git)
    assert ok == [] and "новых: 1" in soob
    RE.put_pechati(cel).write_text("\n".join(head[:-1]) + "\n", encoding="utf-8")   # срезан хвост (последняя строка печати)
    assert any("короче" in p for p in RE.sverit_s_git(cel, git)[0])
    izm = head[:1] + [head[1][:-3] + "000"] + head[2:]                              # изменена строка в середине
    RE.put_pechati(cel).write_text("\n".join(izm) + "\n", encoding="utf-8")
    assert any("строка 1" in p for p in RE.sverit_s_git(cel, git)[0])
    RE.put_pechati(cel).write_text("\n".join([head[0], head[2], head[1]] + head[3:]) + "\n", encoding="utf-8")   # переставлены строки
    assert RE.sverit_s_git(cel, git)[0] != []


def test_pechat_protiv_git_net_faila_v_head_ne_oshibka(tmp_path, monkeypatch):
    cel = _v_proekte(monkeypatch, tmp_path)
    _tri(cel)
    ok, soob = RE.sverit_s_git(cel, lambda imya: None)
    assert ok == [] and "печати нет" in soob
    ok, soob = RE.sverit_s_git(tmp_path.parent / "chuzhoj", lambda imya: "x")       # каталог вне проекта
    assert ok == [] and "вне проекта" in soob


def test_check_krasnyj_esli_hvost_pechati_srezan_otnositelno_git(tmp_path, monkeypatch):
    """`--check` красный, когда реестр и печать целы (хвост срезан у обоих файлов и пересчитан), а в последнем коммите строк больше."""
    cel = _v_proekte(monkeypatch, tmp_path)
    P.zapolnit(cel)
    head = RE.put_pechati(cel).read_text(encoding="utf-8")
    for f in (RE.put_reestra(cel), RE.put_pechati(cel)):
        f.write_text("".join(f.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]), encoding="utf-8")
    kod, vyv = C.check(cel, papka_kart=tmp_path / "net", git_show=lambda imya: head, **P.mody())
    assert kod == 1 and "печать реестра: цела" in vyv[0] and any("НЕ СОВПАДАЕТ" in s and "короче" in s for s in vyv)
    kod, vyv = C.check(cel, papka_kart=tmp_path / "net", git_show=lambda imya: None, **P.mody())
    assert kod == 0 and any("печати нет" in s for s in vyv)


def test_check_krasnyj_esli_ni_odna_stroka_ne_peresschitana(tmp_path):
    """Код поменялся (другой sha_koda), реестр непуст — пересчитана 0 строк: код 1; пустой реестр — 0; смешанный (есть строки с текущим sha) — 0."""
    P.zapolnit(tmp_path)
    kod, vyv = C.check(tmp_path, papka_kart=tmp_path / "net", **P.mody("sha-2"))
    assert kod == 1 and "сверено 0, только печать (прежний sha_koda) 3" in vyv[1] and any("НЕ ПЕРЕСЧИТАН" in s for s in vyv)
    kod, vyv = C.check(tmp_path / "pusto", papka_kart=tmp_path / "net", **P.mody())
    assert kod == 0 and "сверено 0, только печать (прежний sha_koda) 0" in vyv[1] and not any("НЕ ПЕРЕСЧИТАН" in s for s in vyv)
    P.zapolnit(tmp_path, m=P.mody("sha-2"))                                         # пересчёт под новым кодом: строки-повторы
    kod, vyv = C.check(tmp_path, papka_kart=tmp_path / "net", **P.mody("sha-2"))
    assert kod == 0 and "сверено 3, только печать (прежний sha_koda) 3" in vyv[1]


def test_chitat_prosmotry_po_imeni_fajla(tmp_path):
    (tmp_path / "prosmotry_c8_S5.csv").write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    (tmp_path / "prosmotry_c9_S6.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "prosmotry_obshchie.csv").write_text("a\n1\n2\n3\n", encoding="utf-8")
    (tmp_path / "reestr.csv").write_text("a\n1\n", encoding="utf-8")                # не просмотры
    assert RE.chitat_prosmotry(tmp_path) == {"S5": 2, "S6": 1, "prochie": 3} and RE.chitat_prosmotry(tmp_path / "net") == {"S5": 0, "S6": 0, "prochie": 0}
