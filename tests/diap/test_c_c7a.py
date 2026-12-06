"""Ц7а, К3 и п. 4 листа: замок коммитится ДО чтения данных (`c.py --vorota`, `--ustoj`), коммит только своих файлов; замок соседей закрыт строкой
`ustoj_prosmotry.csv` и `--check` на нём не краснеет; шаг `vhod_s` ± 30 минут. Настоящих данных и настоящего git-репозитория проекта тест не
касается: коммит — подмена либо временный репозиторий."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_reestr as RE  # noqa: E402
import c_vorota as VO  # noqa: E402
import luchshij_c_ustoj as US  # noqa: E402
import test_c_luchshij_ustoj as TU  # noqa: E402
import test_c_vorota as TV  # noqa: E402


class Zapis:
    """Подмена коммита: запоминает, что было на диске и в загрузчике В МОМЕНТ коммита."""
    def __init__(self, papka, dannye, uspeh=(True, True)):
        self.papka, self.dannye, self.uspeh, self.sobytiya = Path(papka), dannye, list(uspeh), []

    def __call__(self, fajly, tekst):
        self.sobytiya.append({"tekst": tekst, "fajly": [Path(f).name for f in fajly], "zamok": len(RE.chitat_csv(VO.put_zamka(self.papka))),
                              "vorota": len(RE.chitat_csv(VO.put_vorot(self.papka))), "zagruzki": list(self.dannye.zagruzki)})
        return (True, "") if self.uspeh[len(self.sobytiya) - 1] else (False, "git: нет места")


# ---------- К3: открытие ----------

def test_zamok_kommitsya_do_chteniya_a_rezultat_posle(tmp_path):
    m = TV.gotov(tmp_path)
    zapis = Zapis(tmp_path, m["dannye"])
    z = VO.otkryt(1, papka=tmp_path, kommit=zapis, **m)
    pervyj, vtoroj = zapis.sobytiya
    assert pervyj["tekst"] == f"lock: opening 1 S5 {z['hash']}" and pervyj["fajly"] == ["vorota_zamok.csv"]
    assert pervyj["zamok"] == 1 and pervyj["vorota"] == 0 and pervyj["zagruzki"] == []                  # замок записан, данные ещё не читались
    assert vtoroj["fajly"] == ["vorota.csv", "1", "vorota_pechat.csv"] and vtoroj["tekst"] == f"opening 1 result: S5 {z['hash']}"
    assert vtoroj["vorota"] == 1 and vtoroj["zagruzki"] == [("proverka", "H1", False)]


def test_kommit_zamka_ne_udalsya_otkaz_do_chteniya(tmp_path):
    m = TV.gotov(tmp_path)
    zapis = Zapis(tmp_path, m["dannye"], uspeh=(False,))
    with pytest.raises(SystemExit) as e:
        VO.otkryt(1, papka=tmp_path, kommit=zapis, **m)
    assert e.value.code == 2 and "не закоммичен" in str(e.value) and "нет места" in str(e.value)
    assert m["dannye"].zagruzki == [] and m["dvizhok"].vyzovy == [] and len(zapis.sobytiya) == 1
    assert not VO.put_vorot(tmp_path).exists() and len(RE.chitat_csv(VO.put_zamka(tmp_path))) == 1      # замок остался: след, решает дирижёр
    assert any("замок без результата" in p for p in VO.sverit_vorota(tmp_path))


def test_kommit_rezultata_ne_udalsya_rezultat_ostaetsya_preduprezhdenie(tmp_path, capsys):
    m = TV.gotov(tmp_path)
    z = VO.otkryt(1, papka=tmp_path, kommit=Zapis(tmp_path, m["dannye"], uspeh=(True, False)), **m)
    assert z["nomer_otkrytiya"] == "1" and len(RE.chitat_csv(VO.put_vorot(tmp_path))) == 1
    assert "не закоммичен" in capsys.readouterr().err


def test_po_umolchaniyu_podmenennyj_cel_bez_git(tmp_path, monkeypatch):
    """Каталог cel вне проекта (тесты) git не вызывает; настоящий `cel` — `_kommit_git`."""
    def net(*a, **k):
        raise AssertionError("git вызван для подменённого каталога")
    monkeypatch.setattr(VO.subprocess, "run", net)
    assert VO.kommit_po_umolchaniyu(tmp_path)([tmp_path / "x"], "m") == (True, "")
    assert VO.kommit_po_umolchaniyu(VO.CEL) is VO._kommit_git
    m = TV.gotov(tmp_path)
    assert VO.otkryt(1, papka=tmp_path, **m)["nomer_otkrytiya"] == "1"


def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout


def test_kommit_git_kommitit_tolko_svoi_fajly(tmp_path, monkeypatch):
    """Настоящая обёртка во временном репозитории: коммит содержит только названные файлы и папки; чужое в индексе не попадает."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / "cel" / "vorota" / "1").mkdir(parents=True)
    (repo / "cel" / "vorota_zamok.csv").write_text("v,vremya,nomer,strategiya,hash\n1,t,1,S5,abc\n", encoding="utf-8")
    (repo / "cel" / "vorota" / "1" / "dni.txt").write_text("d", encoding="utf-8")
    (repo / "chuzhoj.txt").write_text("c", encoding="utf-8")
    _git(repo, "add", "chuzhoj.txt")                                                                # чужое — в индексе, но не наше
    monkeypatch.setattr(RE, "ROOT", repo)
    ok, tekst = VO._kommit_git([repo / "cel" / "vorota_zamok.csv", repo / "cel" / "vorota" / "1"], "lock: opening 1 S5 abc")
    assert (ok, tekst) == (True, "")
    assert _git(repo, "log", "-1", "--format=%s").strip() == "lock: opening 1 S5 abc"
    assert sorted(_git(repo, "show", "--name-only", "--format=").split()) == ["cel/vorota/1/dni.txt", "cel/vorota_zamok.csv"]
    assert _git(repo, "diff", "--cached", "--name-only").split() == ["chuzhoj.txt"]
    ok, tekst = VO._kommit_git([repo / "cel" / "vorota_zamok.csv"], "ещё раз")                       # менять нечего — git отказывает
    assert ok is False and "git commit" in tekst
    assert VO._kommit_git([tmp_path / "vne.txt"], "m") == (False, "файл вне проекта")


# ---------- п. 4: ustoj ----------

def test_ustoj_zamok_sosedej_kommitsya_do_chteniya(tmp_path):
    m = TU.gotov(tmp_path)
    zapis = Zapis(tmp_path, m["dannye"])
    stroki = US.ustoj(1, papka=tmp_path, kommit=zapis, **m)
    pervyj, vtoroj = zapis.sobytiya
    assert pervyj["fajly"] == ["vorota_zamok.csv"] and pervyj["tekst"].startswith("lock: ustoj 1 S6") and pervyj["zamok"] == len(stroki)
    assert pervyj["zagruzki"] == [] and vtoroj["fajly"] == ["ustoj_prosmotry.csv"] and vtoroj["zagruzki"] == [("proverka", "M10", False)]


def test_ustoj_kommit_ne_udalsya_dannye_ne_chitany(tmp_path):
    m = TU.gotov(tmp_path)
    with pytest.raises(SystemExit) as e:
        US.ustoj(1, papka=tmp_path, kommit=Zapis(tmp_path, m["dannye"], uspeh=(False,)), **m)
    assert e.value.code == 2 and "не закоммичены" in str(e.value) and m["dannye"].zagruzki == [] and not US.put_prosmotrov(tmp_path).exists()


def _zamok_sosedej_problemy(papka):
    return [p for p in VO.sverit_vorota(papka) if "замок без результата" in p or "без строки замка" in p]


def test_zamok_soseda_zakryt_strokoj_prosmotra_check_ne_krasneet(tmp_path):
    m = TU.gotov(tmp_path)
    US.ustoj(1, papka=tmp_path, **m)
    zamok = RE.chitat_csv(VO.put_zamka(tmp_path))
    assert len(zamok) >= 10 and len(RE.chitat_csv(US.put_prosmotrov(tmp_path))) == len(zamok)
    assert _zamok_sosedej_problemy(tmp_path) == []                                                 # каждый замок соседа закрыт строкой просмотра
    ustoj = US.put_prosmotrov(tmp_path)
    stroki = ustoj.read_text(encoding="utf-8").splitlines(True)
    ustoj.write_text("".join(stroki[:-1]), encoding="utf-8")                                       # убрана последняя строка просмотра
    p = _zamok_sosedej_problemy(tmp_path)
    assert len(p) == 1 and "замок без результата" in p[0] and zamok[-1]["hash"] in p[0]            # замок без результата и без просмотра — по-прежнему красный


def test_prosmotr_soseda_bez_zamka_krasnyj(tmp_path):
    m = TU.gotov(tmp_path)
    US.ustoj(1, papka=tmp_path, **m)
    VO.put_zamka(tmp_path).write_text(",".join(VO.KOLONKI_ZAMKA) + "\n", encoding="utf-8")        # замки стёрты, строки просмотров остались
    p = _zamok_sosedej_problemy(tmp_path)
    assert p and all("без строки замка" in x for x in p)


# ---------- vhod_s ± 30 минут ----------

class VariantPodmena:
    """Описание «как есть» (без проверок), хэш — по тексту: тест шага не зависит от листа Ц7б."""
    @staticmethod
    def normalizovat(op):
        return dict(op)

    @staticmethod
    def hash_opisaniya(op):
        import hashlib
        import json
        return hashlib.sha256(json.dumps(op, sort_keys=True).encode()).hexdigest()[:16]


OP_VHOD_S = {"strategiya": "S6", "tf": "M10", "okno_vhoda": ["11:00", "17:00"], "perenos": True, "derzhat_dnej": 1, "vhod_s": "18:00"}


def test_sosedi_vhod_s_plyus_minus_30_minut():
    ss = [s for s in US.sosedi(OP_VHOD_S, variant=VariantPodmena) if s["parametr"] == "vhod_s"]
    assert sorted((s["kuda"], s["opisanie"]["vhod_s"]) for s in ss) == [("18:00→17:30", "17:30"), ("18:00→18:30", "18:30")]
    assert all({k: v for k, v in s["opisanie"].items() if k != "vhod_s"} == {k: v for k, v in OP_VHOD_S.items() if k != "vhod_s"} for s in ss)
    assert "vhod_s" in US.SHAGI and US.SHAG_VHOD_S == 30


def test_sosedi_bez_vhod_s_ne_dobavlyayut_shag_i_granica_sutok():
    assert not [s for s in US.sosedi({k: v for k, v in OP_VHOD_S.items() if k != "vhod_s"}, variant=VariantPodmena) if s["parametr"] == "vhod_s"]
    ss = US.sosedi({**OP_VHOD_S, "vhod_s": "23:50"}, variant=VariantPodmena)
    assert [s["opisanie"]["vhod_s"] for s in ss if s["parametr"] == "vhod_s"] == ["23:20"]        # +30 минут выходит за сутки — сдвига нет
