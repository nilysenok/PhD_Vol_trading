"""M8a, замечание 1 аналитика кода круга 3: повтор круга и восстановление частей. (а) часть позиций пишется без времени в архиве —
пересчёт даёт побайтно тот же файл (np.savez кладёт в zip текущее время); (б) повтор круга читает ключ входов так же, как m_proverka
(m_klyuchi.gotov_po_klyuchu): строка со старым ключом и подтверждением пересчётом — «к счёту 0», а не отказ; (в) удалённая часть
восстанавливается тем же повтором без второй строки реестра и без второй строки таблицы валидации; пересчёт, не совпавший со строкой, —
отказ без записи. Мутации (test_m_mutacii_integr.py): np.savez вместо детерминированной записи; ключ без подтверждений; восстановление
без сверки. Синтетика: кэш в памяти."""
import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_klyuchi as KL  # noqa: E402
import m_krug as K  # noqa: E402
import m_pechat as PE  # noqa: E402
import m_pereschet as P  # noqa: E402
import m_validaciya as VD  # noqa: E402
import m_vosstanov as VO  # noqa: E402
import test_m_krug2_oblochka as OBL  # noqa: E402
import test_m_krug2_rezhim as RZ  # noqa: E402


@pytest.fixture(autouse=True)
def karta_podmena(monkeypatch):
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: OBL.KART)


def perepisat_klyuchi(reestr, klyuch):
    """Ключ входов всех строк реестра — klyuch (строки «посчитаны при прежних входах»); остальные байты строк те же."""
    with open(reestr, encoding="utf-8", newline="") as f:
        stroki = list(csv.DictReader(f))
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, list(stroki[0]))
    w.writeheader()
    w.writerows([{**r, "klyuch_vhodov": klyuch} for r in stroki])
    Path(reestr).write_bytes(buf.getvalue().encode("utf-8"))


def kolichestvo_k_schetu(out):
    return int(next(s for s in out.splitlines() if "к счёту" in s).rsplit("к счёту", 1)[1].split()[0])


# --- (а) детерминизм части ----------------------------------------------------------------------------------------------------
def test_m_krug4_a1_chast_determinirovana_vremya_i_porjadok_ne_vhodyat_v_fajl(tmp_path, monkeypatch):
    """Что недетерминировано в файле части, проверено: время — нет (zipfile.ZipFile.open пишет членам архива дату 1980-01-01, numpy
    времени не добавляет), порядок членов фиксирован; единственное, что зависит от запуска, — ключ входов (поле klyuch). Тест
    ловит появление времени или другого поля, зависящего от запуска."""
    pk = tmp_path / "krug1"
    (pk / "chast").mkdir(parents=True)
    pos, karta = np.array([1, 0, -1, 0], dtype=np.int8), [("S5", "AAA", "2022-01-03", [3, 5])]
    fajly = []
    for t in (1.7e9, 1.7e9 + 5, 1.7e9 + 99999):  # три «пересчёта» в разное время
        monkeypatch.setattr(zipfile.time, "time", lambda t=t: t)
        K.zapisat_chast(pk, "h", "AAA", 7, pos, karta, "KLYUCH")
        fajly.append(K._put_chasti(pk, "h", "AAA").read_bytes())
    assert fajly[0] == fajly[1] == fajly[2], "часть позиций недетерминирована: в файле время или другое поле запуска"
    with zipfile.ZipFile(K._put_chasti(pk, "h", "AAA")) as z:
        assert [i.filename for i in z.infolist()] == ["i0.npy", "pos.npy", "karta.npy", "klyuch.npy"]
        assert {i.date_time for i in z.infolist()} == {(1980, 1, 1, 0, 0, 0)}
    itog, k = K.prochitat_chasti(pk, "h", ["AAA"])
    assert itog["AAA"][0] == 7 and np.array_equal(itog["AAA"][1], pos) and k == [tuple(karta[0])]
    assert K.klyuch_chasti(pk, "h", "AAA") == "KLYUCH"


def test_m_krug4_a1_vosstanovlennaya_chast_nesyot_klyuch_ucelevshih_chastej_i_ravna_udalyonnoj(tmp_path):
    """Части и строка посчитаны при прежнем ключе OLD (код с тех пор менялся, ключ подтверждён пересчётом): восстановленная часть
    записывается с ключом уцелевших частей (OLD), а не текущим — побайтно равна удалённой."""
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k)
    pk = tmp_path / "kesh" / "krug1"
    for f in (pk / "chast").glob("*.npz"):
        z = dict(np.load(f))
        z["klyuch"] = np.array("OLD")
        np.savez(f, **z)
    reestr = podtverdit_staryj_klyuch(tmp_path, k)
    perepisat_klyuchi(reestr, "OLD")
    podtv = P.pereschitat_krug("KX", 1, "test", k, tmp_path / "kesh", tmp_path / "tmp2", 0, put_reestr=reestr)
    KL.zapisat_podtverzhdeniya(podtv, tmp_path / "kesh" / "pereschet_klyuchej.csv")
    h = K.chitat_reestr(reestr)[0]["hash"]
    chast = K._put_chasti(pk, h, "AAA")
    bylo = chast.read_bytes()
    chast.unlink()
    OBL.progon(tmp_path, 1, kesh=k)
    assert K.klyuch_chasti(pk, h, "AAA") == "OLD" and chast.read_bytes() == bylo


# --- (б) повтор круга: один код чтения ключа ----------------------------------------------------------------------------------
def podtverdit_staryj_klyuch(tmp_path, k):
    """Реестр с ключом «STAROJ» + подтверждения пересчётом (как после m_pereschet.py --zapisat)."""
    reestr = tmp_path / "reestr.csv"
    perepisat_klyuchi(reestr, "STAROJ")
    podtv = P.pereschitat_krug("KX", 1, "test", k, tmp_path / "kesh", tmp_path / "tmp", 0, put_reestr=reestr)
    assert len(podtv) == 8 and all(P.sovpalo(p) and p["staryj_klyuch"] == "STAROJ" for p in podtv)
    KL.zapisat_podtverzhdeniya(podtv, tmp_path / "kesh" / "pereschet_klyuchej.csv")
    return reestr


def test_m_krug4_a1_povtor_so_starym_podtverzhdyonnym_klyuchom_k_schetu_0(tmp_path, capsys):
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k)
    reestr = podtverdit_staryj_klyuch(tmp_path, k)
    do, pechat = reestr.read_bytes(), PE.put_pechati(reestr).read_bytes()
    capsys.readouterr()
    OBL.progon(tmp_path, 1, kesh=k)  # без отказа OtkazVhodov и без пересчёта
    assert kolichestvo_k_schetu(capsys.readouterr().out) == 0
    assert reestr.read_bytes() == do and PE.put_pechati(reestr).read_bytes() == pechat  # строк не прибавилось


def test_m_krug4_a1_pustoj_klyuch_ne_dejstvuet_dazhe_s_podtverzhdeniem_dlya_pustogo():
    """Подтверждение «пусто → текущий» (дописанное руками) пустой ключ не делает действующим: строка без ключа не готова."""
    tek = {"test": "T", "validaciya": "V"}
    podtv = [{"rezhim": "test", "hash": "h", "staryj_klyuch": "", "tekushchij_klyuch": "T", "pozicii_sovpali": "да", "krug": "1",
              "maks_raznost": "0"}]
    assert KL.klyuch_dejstvuet("test", "h", "", tek, podtv) is False
    assert KL.gotov_po_klyuchu("test", "h", ["", ""], tek, podtv) is False
    podtv[0]["staryj_klyuch"] = "S"  # то же подтверждение для непустого старого ключа — действует
    assert KL.klyuch_dejstvuet("test", "h", "S", tek, podtv) and KL.gotov_po_klyuchu("test", "h", ["", "S"], tek, podtv)
    assert not KL.klyuch_dejstvuet("test", "h", "S", tek, [{**podtv[0], "maks_raznost": "1e-3"}])  # показатели разошлись


def test_m_krug4_a1_povtor_so_starym_klyuchom_bez_podtverzhdeniya_otkaz(tmp_path):
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k)
    perepisat_klyuchi(tmp_path / "reestr.csv", "STAROJ")
    with pytest.raises(K.V.OtkazVhodov, match="не действует"):
        OBL.progon(tmp_path, 1, kesh=k)


def test_m_krug4_a1_validaciya_povtor_so_starym_podtverzhdyonnym_klyuchom_k_schetu_0(tmp_path, capsys):
    kv, put = RZ.kesh_iz(False), tmp_path / "m_validaciya.csv"
    VD.zapustit_validaciyu("KX", 1, 0, tmp_path / "kesh", strategii=("S5",), kesh=kv, put=put)
    kl = KL.tekushchie_klyuchi(None)["validaciya"]
    put.write_bytes(put.read_bytes().replace(kl.encode(), b"STAROJ"))
    podtv = P.pereschitat_krug("KX", 1, "validaciya", kv, tmp_path / "kesh", tmp_path / "tmp", 0, put_val=put)
    assert len(podtv) == 4 and all(P.sovpalo(p) for p in podtv)
    KL.zapisat_podtverzhdeniya(podtv, tmp_path / "kesh" / "pereschet_klyuchej.csv")
    do = put.read_bytes()
    capsys.readouterr()
    VD.zapustit_validaciyu("KX", 1, 0, tmp_path / "kesh", strategii=("S5",), kesh=kv, put=put)
    assert "к счёту 0" in capsys.readouterr().out and put.read_bytes() == do


# --- (в) восстановление удалённых частей --------------------------------------------------------------------------------------
def test_m_krug4_a1_udalyonnaya_chast_i_dop_vosstanavlivayutsya_bez_vtoroj_stroki(tmp_path, capsys):
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k)
    reestr = tmp_path / "reestr.csv"
    h = K.chitat_reestr(reestr)[0]["hash"]
    pk = tmp_path / "kesh" / "krug1"
    chast, dop = K._put_chasti(pk, h, "BBB"), K._put_dop(pk, h)
    bylo, bylo_dop, do, pechat = chast.read_bytes(), dop.read_bytes(), reestr.read_bytes(), PE.put_pechati(reestr).read_bytes()
    chast.unlink()
    dop.unlink()
    capsys.readouterr()
    OBL.progon(tmp_path, 1, kesh=k)  # одна команда, без --pereschitat
    assert "восстановлено частей 1" in capsys.readouterr().out
    assert chast.read_bytes() == bylo, "восстановленная часть не побайтно равна удалённой"
    assert reestr.read_bytes() == do and PE.put_pechati(reestr).read_bytes() == pechat  # второй строки реестра нет
    assert dop.exists() and K.chitat_dop(pk, h)["vhodov_vsego"] == __import__("json").loads(bylo_dop)["vhodov_vsego"]


def test_m_krug4_a1_vosstanovlenie_ne_sovpalo_so_strokoj_reestra_otkaz_bez_zapisi(tmp_path):
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k)
    reestr = tmp_path / "reestr.csv"
    stroki = K.chitat_reestr(reestr)
    h, s = stroki[0]["hash"], stroki[0]["strategiya"]
    b = reestr.read_bytes().replace(f"{float(stroki[0][f'{s}_sharpe_ew']):g}".encode(), b"9.5", 1)
    assert b != reestr.read_bytes()
    reestr.write_bytes(b)
    chast = K._put_chasti(tmp_path / "kesh" / "krug1", h, "AAA")
    chast.unlink()
    with pytest.raises(VO.VosstanovlenieRashoditsya, match="восстановление отказано"):
        OBL.progon(tmp_path, 1, kesh=k)
    assert not chast.exists() and reestr.read_bytes() == b  # ничего не записано


def test_m_krug4_a1_validaciya_udalyonnaya_chast_vosstanavlivaetsya_bez_vtoroj_stroki(tmp_path, capsys):
    kv, put = RZ.kesh_iz(False), tmp_path / "m_validaciya.csv"
    VD.zapustit_validaciyu("KX", 1, 0, tmp_path / "kesh", strategii=("S5",), kesh=kv, put=put)
    h = VD.chitat_tablicu(put)[0]["hash"]
    pk = tmp_path / "kesh" / "validaciya" / "krug1"
    chast = K._put_chasti(pk, h, "CCC")
    bylo, do = chast.read_bytes(), put.read_bytes()
    chast.unlink()
    capsys.readouterr()
    VD.zapustit_validaciyu("KX", 1, 0, tmp_path / "kesh", strategii=("S5",), kesh=kv, put=put)
    assert "восстановлено частей 1" in capsys.readouterr().out and chast.read_bytes() == bylo and put.read_bytes() == do
