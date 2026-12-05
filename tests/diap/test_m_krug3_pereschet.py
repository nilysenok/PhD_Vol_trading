"""M6a, замечание 2 аналитика кода круга 2: строки реестра без ключа входов пересчитываются текущим кодом во временный каталог;
ключ заполняется только при совпадении показателей (1e-6) и позиций частей побайтно; несовпавшие остаются пустыми; строка с
прежним ключом при совпадении получает подтверждение. Мутации (test_m_mutacii_integr.py): «ключ заполняется без сверки»,
«сверка только позиций», «сверка только показателей». Синтетика: кэш в памяти."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_klyuchi as KL  # noqa: E402
import m_krug as K  # noqa: E402
import m_otbor as M  # noqa: E402
import m_pereschet as P  # noqa: E402
import m_validaciya as VD  # noqa: E402
import m_vhody as V  # noqa: E402
import test_m_krug2_oblochka as OBL  # noqa: E402
import test_m_krug2_rezhim as RZ  # noqa: E402


@pytest.fixture(autouse=True)
def karta_podmena(monkeypatch):
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: OBL.KART)


def stroki_bez_klyucha(put):
    """Реестр как у старых строк: последний столбец (ключ входов) пуст; возвращает прежние байты."""
    b = Path(put).read_bytes()
    zagolovok, *stroki = b.split(b"\r\n")
    novye = [zagolovok] + [r.rsplit(b",", 1)[0] + b"," if r else r for r in stroki]
    Path(put).write_bytes(b"\r\n".join(novye))
    return b"\r\n".join(novye)


def podgotovit(tmp_path):
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k, strategii=("S5",))
    reestr = tmp_path / "reestr.csv"
    return k, reestr, stroki_bez_klyucha(reestr)


def pereschitat(k, tmp_path, reestr):
    return P.pereschitat_krug("KX", 1, "test", k, tmp_path / "kesh", tmp_path / "tmp", 0, put_reestr=reestr)


def klyuchi_reestra(reestr):
    return {r["hash"]: r["klyuch_vhodov"] for r in K.chitat_reestr(reestr)}


def test_m_krug3_pereschet_sovpalo_klyuch_zapolnen_prezhnie_bajty_te_zhe(tmp_path):
    k, reestr, do = podgotovit(tmp_path)
    podtv = pereschitat(k, tmp_path, reestr)
    assert len(podtv) == 4 and all(P.sovpalo(p) and p["staryj_klyuch"] == "" for p in podtv)
    n, plohie = P.zapisat_rezultat(podtv, [], {"test": "-"}, reestr, tmp_path / "podtv.csv")
    assert n == 0 and plohie == []  # M9a: заполнение пустых ключей удалено (мёртвый код) — реестр не правится вовсе
    assert reestr.read_bytes() == do and not hasattr(P, "zapolnit_klyuchi")
    assert len(KL.chitat_podtverzhdeniya(tmp_path / "podtv.csv")) == 4  # подтверждения записаны


def test_m_krug3_pereschet_pokazateli_ne_sovpali_klyuch_ostaetsya_pustym(tmp_path):
    k, reestr, _ = podgotovit(tmp_path)
    b = reestr.read_bytes().split(b"\r\n")
    pola = next(csv.reader([b[1].decode()]))
    isporchennaya = list(pola)
    isporchennaya[3] = f"{float(pola[3]) + 0.01:.6f}"  # S5_sharpe_ew первой строки +0,01
    b[1] = ",".join(isporchennaya).encode()  # без кавычек: описание варианта содержит запятые — собираем через csv
    import io
    buf = io.StringIO(newline="")
    csv.writer(buf).writerow(isporchennaya)
    b[1] = buf.getvalue().rstrip("\r\n").encode()
    reestr.write_bytes(b"\r\n".join(b))
    podtv = pereschitat(k, tmp_path, reestr)
    plohie = [p for p in podtv if not P.sovpalo(p)]
    assert len(plohie) == 1 and plohie[0]["hash"] == pola[1] and 0.0099 < float(plohie[0]["maks_raznost"]) < 0.0101
    n, spisok = P.zapisat_rezultat(podtv, [], {"test": "-"}, reestr, tmp_path / "podtv.csv")
    assert n == 0 and len(spisok) == 1  # M9a: реестр не правится; несовпавшая строка названа в списке
    kl = klyuchi_reestra(reestr)
    assert kl[pola[1]] == "" and sum(1 for x in kl.values() if x) == 0
    zapisano = KL.chitat_podtverzhdeniya(tmp_path / "podtv.csv")
    assert len(zapisano) == 4 and sum(1 for p in zapisano if not P.sovpalo(p)) == 1  # несовпавшая подтверждением не действует


def test_m_krug3_pereschet_pozicii_chasti_ne_sovpali_klyuch_ne_zapolnyaetsya(tmp_path):
    k, reestr, _ = podgotovit(tmp_path)
    pk = tmp_path / "kesh" / "krug1"
    h = K.chitat_reestr(reestr)[0]["hash"]
    f = pk / "chast" / f"{h}_AAA.npz"
    z = dict(np.load(f))
    z["pos"] = (-z["pos"]).astype(np.int8)  # позиции другие, показатели в реестре — прежние
    np.savez(f, **z)
    podtv = pereschitat(k, tmp_path, reestr)
    ploh = [p for p in podtv if not P.sovpalo(p)]
    assert [p["hash"] for p in ploh] == [h] and ploh[0]["pozicii_sovpali"] == "нет" and float(ploh[0]["maks_raznost"]) <= 1e-6


def test_m_krug3_pereschet_staryj_klyuch_podtverzhdaetsya_a_nesovpavshij_net(tmp_path):
    k, reestr, _ = podgotovit(tmp_path)  # ключи пустые: подставим «старый» ключ — как у строк прежних кругов
    b = reestr.read_bytes()
    reestr.write_bytes(b.replace(b",\r\n", b",STAROJ\r\n"))
    podtv = pereschitat(k, tmp_path, reestr)
    assert all(p["staryj_klyuch"] == "STAROJ" and P.sovpalo(p) for p in podtv)
    tek = {"test": podtv[0]["tekushchij_klyuch"], "validaciya": "V"}
    for p in podtv:
        assert not KL.klyuch_dejstvuet("test", p["hash"], "STAROJ", tek, [])  # без подтверждения старый ключ не действует
        assert KL.klyuch_dejstvuet("test", p["hash"], "STAROJ", tek, podtv)
    n, _ = P.zapisat_rezultat(podtv, [], tek, reestr, tmp_path / "podtv.csv")
    assert n == 0 and len(KL.chitat_podtverzhdeniya(tmp_path / "podtv.csv")) == 4  # ключи не перезаписаны, подтверждения лежат
    plohoe = [{**p, "maks_raznost": "0.5"} for p in podtv]
    assert not any(KL.klyuch_dejstvuet("test", p["hash"], "STAROJ", tek, plohoe) for p in podtv)


def test_m_krug3_pereschet_validaciya_tablica_staryj_klyuch(tmp_path):
    kv = RZ.kesh_iz(False)
    put = tmp_path / "m_validaciya.csv"
    VD.zapustit_validaciyu("KX", 1, 0, tmp_path / "kesh", strategii=("S5",), kesh=kv, put=put)
    kl = V.klyuch(V.vhody(None, None, rezhim="validaciya"))
    put.write_bytes(put.read_bytes().replace(kl.encode(), b"STAROJ"))
    podtv = P.pereschitat_krug("KX", 1, "validaciya", kv, tmp_path / "kesh", tmp_path / "tmp", 0, put_val=put)
    assert len(podtv) == 4 and all(p["staryj_klyuch"] == "STAROJ" and p["tekushchij_klyuch"] == kl and P.sovpalo(p) for p in podtv)
    stroki = VD.chitat_tablicu(put)  # испорченное число — подтверждения нет
    stroki[0]["sharpe_ew"] = str(float(stroki[0]["sharpe_ew"]) + 0.01)
    import csv as _c
    with open(put, "w", encoding="utf-8", newline="") as f:
        w = _c.DictWriter(f, VD.KOLONKI)
        w.writeheader()
        w.writerows(stroki)
    ploh = [p for p in P.pereschitat_krug("KX", 1, "validaciya", kv, tmp_path / "kesh", tmp_path / "tmp2", 0, put_val=put) if not P.sovpalo(p)]
    assert len(ploh) == 1 and ploh[0]["hash"] == stroki[0]["hash"]


def test_m_krug3_pereschet_krug0_etalon_po_logike_diagnostiki(tmp_path):
    k, rf, celi = OBL.kesh_dve(), M.stavka_klyuchevaya(), M.prochitat_celi()
    reestr = tmp_path / "reestr.csv"
    M.schitat(k, {"ansambl": 5}, rf, celi, 0, put_reestr=reestr)
    stroka = K.chitat_reestr(reestr)[0]
    assert stroka["krug"] == "0" and stroka["strategiya"] == ""
    itog = P.pereschitat_krug0(k, rf, celi, "kl", 0, put_reestr=reestr)
    assert [x[:2] for x in itog] == [(stroka["hash"], "эталон E1/E2")] and itog[0][2] <= KL.DOPUSK  # в реестре — округление до 6 знаков
    b = reestr.read_bytes().split(b"\r\n")
    pola = next(csv.reader([b[1].decode()]))
    pola[3] = f"{float(pola[3]) + 0.01:.6f}"
    import io
    buf = io.StringIO(newline="")
    csv.writer(buf).writerow(pola)
    reestr.write_bytes(b"\r\n".join([b[0], buf.getvalue().rstrip("\r\n").encode(), b""]))
    assert P.pereschitat_krug0(k, rf, celi, "kl", 0, put_reestr=reestr)[0][2] == pytest.approx(0.01, abs=1e-6)
    n, ploh = P.zapisat_rezultat([], P.pereschitat_krug0(k, rf, celi, "kl", 0, put_reestr=reestr), {"test": "KL"}, reestr,
                                 tmp_path / "p.csv")
    assert n == 0 and len(ploh) == 1  # несовпавшая строка круга 0 — без ключа


def test_m_krug3_pereschet_maks_raznost_pustoe_pole_nelzya_sravnit_s_chislom():
    assert P.maks_raznost(["1.0", "2.0"], [1.0, 2.0000004]) == pytest.approx(4e-7, abs=1e-9)
    assert P.maks_raznost(["", "2"], [None, 2.0]) == 0.0
    assert P.maks_raznost(["", "2"], [1.0, 2.0]) == float("inf") and P.maks_raznost(["1", "2"], [None, 2.0]) == float("inf")
