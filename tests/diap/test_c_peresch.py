"""Ц11ж: пересчёт-просмотр открытого варианта (`luchshij_c_peresch.py`, ДОП3 раздел 7) — на подменах `test_c_progon`, период проверки не читается.

Известный ответ: подмена-движок не зависит от `sha_koda`, поэтому показатели V пересчёта равны показателям открытия базы; окно V — будни по календарю."""
import contextlib
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_vorota as VO  # noqa: E402
import c_vorota_sverka as SV  # noqa: E402
import luchshij_c_peresch as PE  # noqa: E402
import test_c_progon as P  # noqa: E402
import test_c_vorota as TV  # noqa: E402


def razreshenie(papka, nomer=1, sha="sha-2", **izm):
    """Строка дирижёра `propuska_peresch.csv`."""
    kol = ["v", "data", "nomer", "sha_koda", "razreshil"]
    p = {"v": 1, "data": "2026-12-08", "nomer": nomer, "sha_koda": sha, "razreshil": "dirizhyor", **izm}
    put = PE.put_propuskov(papka)
    novyj = not put.exists()
    with open(put, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, kol, lineterminator="\n")
        if novyj:
            w.writeheader()
        w.writerow(p)


def gotov(tmp_path, razresheno=True, sha="sha-2"):
    """Реестр на sha-1, открытие строки 1, пересчёт карточки на sha-2 (строки 4–6), разрешение дирижёра."""
    PR.progon(P.kartochka(), papka=tmp_path, processov=1, **P.mody("sha-1"))
    TV.propusk(tmp_path)
    VO.otkryt(1, papka=tmp_path, **P.mody("sha-1"))
    PR.progon(P.kartochka(), papka=tmp_path, processov=1, **P.mody("sha-2"))
    if razresheno:
        razreshenie(tmp_path, sha=sha)
    m = P.mody(sha)
    log = []
    m["kommit"] = lambda fajly, tekst: (log.append((tekst, len(m["dannye"].zagruzki))) or (True, ""))
    return m, log


def otkaz(tmp_path, m, nomer=1, tekst="отказ:"):
    with pytest.raises(SystemExit) as e:
        PE.peresch(nomer, papka=tmp_path, **m)
    assert e.value.code == 2 and str(e.value).startswith("отказ:") and tekst in str(e.value)
    return str(e.value)


def zamkov(tmp_path):
    return len(RE.chitat_csv(VO.put_zamka(tmp_path)))


def nichego_ne_chitano(tmp_path, m, log, zamkov_do=1):
    assert m["dannye"].zagruzki == [] and m["dvizhok"].vyzovy == [] and log == []
    assert zamkov(tmp_path) == zamkov_do and not SV.put_peresch(tmp_path).exists()


# ---------- порядок отказов: до замка данные не читаются ----------

def proverka_bez_razresheniya(tmp_path):
    m, log = gotov(tmp_path, razresheno=False)
    otkaz(tmp_path, m, tekst="propuska_peresch.csv")
    nichego_ne_chitano(tmp_path, m, log)


def test_bez_razresheniya_otkaz_zagruzchik_ne_vyzvan(tmp_path):
    proverka_bez_razresheniya(tmp_path)


@pytest.mark.parametrize("izm", [{"razreshil": ""}, {"razreshil": "  "}, {"data": ""}, {"nomer": 2}, {"sha_koda": "sha-1"}])
def test_razreshenie_nepolnoe_ili_chuzhoe_otkaz(tmp_path, izm):
    m, log = gotov(tmp_path, razresheno=False)
    razreshenie(tmp_path, **izm)
    otkaz(tmp_path, m, tekst="нет разрешения")
    nichego_ne_chitano(tmp_path, m, log)


def test_net_stroki_reestra(tmp_path):
    m, log = gotov(tmp_path, razresheno=False)
    razreshenie(tmp_path, nomer=99)
    otkaz(tmp_path, m, nomer=99, tekst="нет строки 99")
    nichego_ne_chitano(tmp_path, m, log)


def test_variant_ne_otkryt_otkaz(tmp_path):
    m, log = gotov(tmp_path, razresheno=False)
    razreshenie(tmp_path, nomer=2)                                  # строка 2 (S5, top_n=2) на проверке не открывалась
    otkaz(tmp_path, m, nomer=2, tekst="не открывался")
    nichego_ne_chitano(tmp_path, m, log)


def test_net_stroki_pary_s_tekushchim_sha_otkaz(tmp_path):
    m, log = gotov(tmp_path, razresheno=False, sha="sha-3")        # на sha-3 прогона разработки не было
    razreshenie(tmp_path, sha="sha-3")
    otkaz(tmp_path, m, tekst="с текущим sha_koda")
    nichego_ne_chitano(tmp_path, m, log)


def test_hash_opisaniya_ne_ravnen_zapisannomu(tmp_path):
    m, log = gotov(tmp_path, razresheno=False)
    r = dict(RE.chitat(tmp_path)[0])
    r["hash"] = "f" * 16
    RE.dopisat(r, tmp_path)
    razreshenie(tmp_path, nomer=7)
    otkaz(tmp_path, m, nomer=7, tekst="хэш описания")
    nichego_ne_chitano(tmp_path, m, log)


def test_chuzhoj_katalog_cel_pri_nastoyashchih_putyah_otkaz(tmp_path):
    with pytest.raises(SystemExit) as e:
        PE.peresch(1, papka=tmp_path)
    assert e.value.code == 2 and "чужой каталог cel" in str(e.value) and not VO.put_zamka(tmp_path).exists()


def test_kommit_zamka_ne_udalsya_otkaz_dannye_ne_chitany(tmp_path):
    m, log = gotov(tmp_path)
    m["kommit"] = lambda fajly, tekst: (False, "нет git")
    otkaz(tmp_path, m, tekst="не закоммичен")
    assert m["dannye"].zagruzki == [] and m["dvizhok"].vyzovy == []


# ---------- успех: замок до чтения, результат, сверка ----------

def proverka_uspeha(tmp_path, m, log):
    z = PE.peresch(1, papka=tmp_path, **m)
    h = RE.chitat(tmp_path)[0]["hash"]
    assert [t for t, _ in log][0].startswith("lock: peresch 1 ") and log[0][1] == 0       # замок закоммичен до первого чтения
    assert m["dannye"].zagruzki == [("proverka", "H1", False)]
    lock = m["dannye"].zamok_pri_zagruzke
    assert len(lock) == 1 and [(x["nomer"], x["hash"]) for x in lock[0]][-1] == ("4", f"{h}@sha-2")  # замок записан до чтения
    return z, h


def test_peresch_uspeh_stroka_papka_sverka(tmp_path):
    m, log = gotov(tmp_path)
    z, h = proverka_uspeha(tmp_path, m, log)
    assert log[1][0].startswith("peresch 1 result") and log[1][1] == 1
    (s,) = RE.chitat_csv(SV.put_peresch(tmp_path))
    assert list(s) == VO.KOLONKI_PERESCH and s == z
    assert s["hash"] == f"{h}@sha-2" and s["nomer"] == "4" and s["nomer_otkrytiya_bazy"] == "1" and s["nomer_otkrytiya"] == "1"
    assert s["sha_koda"] == "sha-2" and int(s["V_n_dnej"]) == P.dnej_v_okne("V") and int(s["V25_n_dnej"]) == P.dnej_v_okne("V25")
    assert s["sverka_R"] == "1" and int(s["V26_n_dnej"]) == P.dnej_v_okne("V26")   # было "" (V26 не считался); `pokaz_vorot` — как у открытия: срез ряда V
    (baza,) = RE.chitat_csv(VO.put_vorot(tmp_path))                  # открытие базы не тронуто, числа те же (подмена-движок не зависит от sha)
    assert baza["nomer_otkrytiya"] == "1" and baza["V_sharpe_ew"] == s["V_sharpe_ew"]
    assert sorted(x.name for x in (tmp_path / "peresch" / "1_sha-2").iterdir()) == ["dni.parquet", "opisanie.json", "pozicii.parquet", "sdelki.csv"]
    assert SV.zamki_peresch(tmp_path)[0] == [] and VO.sverit_vorota(tmp_path) == []   # строка peresch.csv закрыла замок с «@»


def test_povtor_otkaz_i_zagruzchik_ne_vyzvan(tmp_path):
    m, log = gotov(tmp_path)
    PE.peresch(1, papka=tmp_path, **m)
    m2, log2 = gotov_povtor(tmp_path)
    assert "уже пересчитана" in otkaz(tmp_path, m2)
    assert m2["dannye"].zagruzki == [] and log2 == [] and len(RE.chitat_csv(SV.put_peresch(tmp_path))) == 1


def gotov_povtor(tmp_path):
    m = P.mody("sha-2")
    log = []
    m["kommit"] = lambda fajly, tekst: (log.append(tekst) or (True, ""))
    return m, log


def test_padenie_posle_zamka_povtor_otkazan_sverka_krasnaya(tmp_path):
    m, log = gotov(tmp_path)
    m["dvizhok"].padat = True
    with pytest.raises(RuntimeError, match="счёт упал"):
        PE.peresch(1, papka=tmp_path, **m)
    assert zamkov(tmp_path) == 2 and not SV.put_peresch(tmp_path).exists()
    m2, _ = gotov_povtor(tmp_path)
    assert "замок" in otkaz(tmp_path, m2) and m2["dannye"].zagruzki == []
    assert any("пересчёт упал после замка" in p for p in VO.sverit_vorota(tmp_path))


def test_komanda_kod_vozvrata(tmp_path, capsys):
    m, log = gotov(tmp_path, razresheno=False)
    assert PE.main(["1"], papka=tmp_path, **m) == 2
    assert "отказ:" in capsys.readouterr().err and zamkov(tmp_path) == 1
    razreshenie(tmp_path)
    assert PE.main(["1"], papka=tmp_path, **m) == 0
    assert "пересчёт-просмотр: S5" in capsys.readouterr().out
    assert PE.main([], papka=tmp_path, **m) == 2 and PE.main(["1", "2"], papka=tmp_path, **m) == 2


# ---------- мутации: тест обязан падать на подложенной ошибке ----------

def test_mutaciya_zamok_posle_chteniya_lovitsya(tmp_path, monkeypatch):
    zapisat, chitat = PE._zapisat_zamok, PE._chitat_i_poschitat
    monkeypatch.setattr(PE, "_zapisat_zamok", lambda *a, **k: None)

    def pozdno(papka, r, zh, op, dannye, dvizhok, pokaz, puti):
        @contextlib.contextmanager
        def bez_zamka(strategiya, hash_, put_zamka=None, put_vorot=None):   # ворота, не требующие замка (иначе подмена не пустила бы)
            dannye.gate, dannye.put_zamka = dannye.gate + 1, put_zamka
            yield
            dannye.gate -= 1

        monkeypatch.setattr(dannye, "vorota", bez_zamka)
        itog = chitat(papka, r, zh, op, dannye, dvizhok, pokaz, puti)
        zapisat(papka, r, zh, None)                                  # замок — после чтения
        return itog

    monkeypatch.setattr(PE, "_chitat_i_poschitat", pozdno)
    m, log = gotov(tmp_path)
    with pytest.raises(AssertionError):
        proverka_uspeha(tmp_path, m, log)


def test_mutaciya_razreshenie_ne_proveryaetsya_lovitsya(tmp_path, monkeypatch):
    monkeypatch.setattr(PE, "_propusk", lambda *a, **k: {})
    with pytest.raises(Failed_or_assert()):
        proverka_bez_razresheniya(tmp_path)


def test_mutaciya_razreshenie_ne_po_sha_lovitsya(tmp_path, monkeypatch):
    orig = PE._propusk
    monkeypatch.setattr(PE, "_propusk", lambda nomer, sha, papka: orig(nomer, "sha-1", papka))   # разрешение на старый код принимается
    m, log = gotov(tmp_path, razresheno=False)
    razreshenie(tmp_path, sha="sha-1", nomer=1)
    with pytest.raises(Failed_or_assert()):
        otkaz(tmp_path, m, tekst="нет разрешения")


def Failed_or_assert():
    """Мутант отказ не даёт: `pytest.raises(SystemExit)` в `otkaz` падает исключением `Failed`, а не AssertionError."""
    return (AssertionError, pytest.fail.Exception)


# ---------- Ц11м: печать файлов папки peresch/<№>_<sha8>/ ----------

def sverka_pechati(tmp_path):
    """Сверка `--check` (`SV.sverit_peresch`) на подменах: расхождения печати папок пересчёта."""
    return [p for p in SV.sverit_peresch(tmp_path, dannye=P.Dannye(), pokaz=P.Pokaz()) if p.startswith(("peresch/", "печать peresch"))]


def test_pechat_peresch_pishetsya_i_sverka_zelenaya(tmp_path):
    m, log = gotov(tmp_path)
    PE.peresch(1, papka=tmp_path, **m)
    pech = RE.chitat_csv(PE.put_pechati(tmp_path))
    assert list(pech[0]) == ["v", "nomer", "sha8", "fajl", "sha256"] and "peresch_pechat.csv" in SV.FAJLY_GIT
    assert [(r["nomer"], r["sha8"], r["fajl"]) for r in pech] == [("1", "sha-2", f) for f in ("dni.parquet", "opisanie.json", "pozicii.parquet", "sdelki.csv")]
    assert all(len(r["sha256"]) == 64 for r in pech)
    assert sverka_pechati(tmp_path) == [] and SV.sverit_peresch(tmp_path, dannye=P.Dannye(), pokaz=P.Pokaz()) == []


def test_pravka_fajla_papki_peresch_sverka_krasnaya(tmp_path):
    m, _ = gotov(tmp_path)
    PE.peresch(1, papka=tmp_path, **m)
    f = tmp_path / "peresch" / "1_sha-2" / "sdelki.csv"
    f.write_text(f.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert any("sdelki.csv изменён после печати" in p for p in sverka_pechati(tmp_path))


def test_udalenie_fajla_papki_peresch_sverka_krasnaya(tmp_path):
    m, _ = gotov(tmp_path)
    PE.peresch(1, papka=tmp_path, **m)
    (tmp_path / "peresch" / "1_sha-2" / "opisanie.json").unlink()
    assert any("opisanie.json удалён" in p for p in sverka_pechati(tmp_path))


def test_dobavlennyj_fajl_i_papka_bez_pechati_krasnye(tmp_path):
    m, _ = gotov(tmp_path)
    PE.peresch(1, papka=tmp_path, **m)
    (tmp_path / "peresch" / "1_sha-2" / "lishnij.txt").write_text("x", encoding="utf-8")
    (tmp_path / "peresch" / "2_sha-2").mkdir()
    (tmp_path / "peresch" / "2_sha-2" / "dni.parquet").write_text("x", encoding="utf-8")
    plohie = sverka_pechati(tmp_path)
    assert any("lishnij.txt добавлен" in p for p in plohie) and any("2_sha-2: печати файлов нет" in p for p in plohie)
