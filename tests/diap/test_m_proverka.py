"""M6a, раздел Б: m_proverka.py — одна команда проверки цепочки честного отбора. Шаги на синтетике: каждый красный случай (подмена
ячейки, мера не по показателям, планка не по мере, дата после 30.12.2025, чужой ключ, шаг без времени) даёт «НЕ OK» и код 1;
зелёный случай — «OK»; шаги ничего не пишут. На настоящих таблицах: подмена одной ячейки таблицы круга на копии → «НЕ OK», код 1."""
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_krug as K  # noqa: E402
import m_otbor as M  # noqa: E402
import m_proverka as PR  # noqa: E402

CELI = PR.celi_nezavisimo()
ROOT = Path(__file__).resolve().parents[2]
KOLONKI = (["krug", "nomer", "strategiya"] + M.POKAZ + [f"otkl_{k}" for k in M.POKAZ] + ["mera_strategii", "sharpe_vyshe_nulya"])


def stroka_tablicy(s="S5", z=(0.5, 1.0, 0.9, 0.7, -2.0, 50.0), isporcheno=None):
    otkl = [abs(a - c) / abs(c) for a, c in zip(z, CELI[s])]
    r = dict(zip(KOLONKI, [1, 1, s, *z, *otkl, max(otkl), "да" if z[0] > 0 else "нет"]))
    return {**r, **(isporcheno or {})}


def zapisat_tablicu(papka, stroki, imya="m_krug1_varianty.csv"):
    papka.mkdir(parents=True, exist_ok=True)
    with open(papka / imya, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, KOLONKI)
        w.writeheader()
        w.writerows(stroki)


def kontekst(tmp_path, reestr=None):
    return SimpleNamespace(tabl=tmp_path / "t", reestr=reestr or tmp_path / "reestr.csv", kesh=tmp_path / "kesh")


def test_m_proverka_nezavisimye_celi_i_planka_sovpadayut_s_dvizhkom():
    assert CELI == M.prochitat_celi()
    for m, sh, ozh in ((0.05, 1, "П5"), (0.0500001, 1, "П10"), (0.10, -1, "П10"), (0.2, 1, "П20"), (0.5, 0, "П50"), (0.5000001, 1, "П0"),
                       (3.0, 0.0, "нет"), (3.0, -0.1, "нет")):
        assert PR.planka_nezavisimo(m, sh) == ozh == M.planka_po_mere(m, sh > 0)


def test_m_proverka_mera_zelyonyj_i_podmena_yachejki_krasnyj(tmp_path):
    k = kontekst(tmp_path)
    z = [0.5, 1.0, 0.9, 0.7, -2.0, 50.0]
    otkl, m, planka = M.mera_strategii(z, CELI["S5"])
    M.zapisat_reestr(M.normirovat({"strategiya": "S5"}), {"S5": z}, otkl, m, planka, 1, k.reestr, "kl")
    zapisat_tablicu(k.tabl, [stroka_tablicy(), stroka_tablicy("S6", (1.5, 2.0, 2.5, 1.0, -3.0, 55.0))])
    assert PR.vypolnit("мера", PR.sh_mera, k, 60)[0] is True
    for kol, znach in (("otkl_sharpe_ew", "0.123"), ("mera_strategii", "0.001"), ("sharpe_vyshe_nulya", "нет"), ("sharpe_ew", "-0.5")):
        zapisat_tablicu(k.tabl, [stroka_tablicy(isporcheno={kol: znach})])
        ok, detal = PR.vypolnit("мера", PR.sh_mera, k, 60)
        assert ok is False and "m_krug1_varianty.csv" in detal, (kol, detal)


def test_m_proverka_mera_planka_reestra_ne_po_mere_krasnaya(tmp_path):
    k = kontekst(tmp_path)
    z = [0.5, 1.0, 0.9, 0.7, -2.0, 50.0]
    otkl = [abs(a - c) / abs(c) for a, c in zip(z, CELI["S5"])]
    zapisat_tablicu(k.tabl, [stroka_tablicy()])
    M.zapisat_reestr(M.normirovat({"strategiya": "S5"}), {"S5": z}, otkl, max(otkl), "П5", 1, k.reestr, "kl")  # планка не по мере
    ok, detal = PR.vypolnit("мера", PR.sh_mera, k, 60)
    assert not ok and "планка" in detal


@pytest.mark.parametrize("tekst,ozhidanie", [("2025-12-30", True), ("30.12.2025", True), ("2026-01-01", True), ("2026-01-05", False),
                                               ("05.01.2026", False), ("2026-02-03", False)])
def test_m_proverka_daty_posle_30_12_2025(tmp_path, tekst, ozhidanie):
    k = kontekst(tmp_path)
    k.tabl.mkdir(parents=True)
    (k.tabl / "m_luchshij_parametry.csv").write_text(f"strategiya,data\nS5,{tekst}\n", encoding="utf-8")
    assert PR.vypolnit("даты", PR.sh_daty, k, 60)[0] is ozhidanie


def test_m_proverka_zapustit_odin_krasnyj_kod_1_vse_shagi_idut_i_limit_vremeni(tmp_path, capsys):
    vyzvano = []

    def ok(k):
        vyzvano.append("ok")
        return "хорошо"

    def plohoj(k):
        vyzvano.append("plohoj")
        raise PR.Net("причина")

    def zavis(k):
        vyzvano.append("zavis")
        time.sleep(30)

    assert PR.zapustit([("а", ok), ("б", plohoj), ("в", zavis), ("г", ok)], None, limit=1) == 1
    out = capsys.readouterr().out.splitlines()
    assert vyzvano == ["ok", "plohoj", "zavis", "ok"]  # после красного шага идут остальные
    assert out[0].startswith("OK: а") and out[1].startswith("НЕ OK: б") and "причина" in out[1]
    assert out[2].startswith("НЕ OK: в") and "превышено время: больше 1 с" in out[2] and out[-1] == "НЕ OK: б, в"
    assert PR.zapustit([("а", ok)], None) == 0 and capsys.readouterr().out.splitlines()[-1] == "OK"


def test_m_proverka_shagi_ne_pishut_fajlov(tmp_path):
    k = kontekst(tmp_path)
    zapisat_tablicu(k.tabl, [stroka_tablicy()])
    do = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in tmp_path.rglob("*"))
    PR.vypolnit("даты", PR.sh_daty, k, 60), PR.vypolnit("мера", PR.sh_mera, k, 60)
    assert sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in tmp_path.rglob("*")) == do


def test_m_proverka_klyuchi_chuzhoj_klyuch_krasnyj(tmp_path):
    k = kontekst(tmp_path)
    M.zapisat_reestr(M.normirovat({"strategiya": "S5"}), {"S5": [0.5] * 6}, [0.1] * 6, 0.1, "П10", 1, k.reestr, "CHUZHOJ")
    k.tabl.mkdir(parents=True)
    (k.tabl / "m_validaciya.csv").write_text("krug,nomer,strategiya,hash,klyuch_vhodov,rezhim\r\n", encoding="utf-8")
    k.kesh.mkdir()
    ok, detal = PR.vypolnit("ключи", PR.sh_klyuchi, k, 60)
    assert ok is False and "ключ входов не действует" in detal


def test_m_proverka_prezhnie_tablicy_izmenena_prezhnyaya_yachejka_krasnyj(tmp_path):
    """Таблица круга из HEAD: новые столбцы справа допустимы, изменённый прежний байт — «НЕ OK»; новой таблицы (нет в HEAD) шаг не касается."""
    k = kontekst(tmp_path)
    shutil.copytree(ROOT / "docs/plany/diap/tables", k.tabl)
    ok, detal = PR.vypolnit("прежние", PR.sh_prezhnie_tablicy, k, 60)
    assert ok is True, detal
    f = k.tabl / "m_krug1_varianty.csv"
    f.write_bytes(f.read_bytes().replace(b",-0.301444,", b",-0.301445,", 1))  # sharpe_ew первой строки круга 1 (S5 № 01)
    ok, detal = PR.vypolnit("прежние", PR.sh_prezhnie_tablicy, k, 60)
    assert ok is False and "m_krug1_varianty.csv" in detal and "прежние байты изменены" in detal
    f.write_bytes(f.read_bytes().replace(b",-0.301445,", b",-0.301444,", 1))
    assert PR.vypolnit("прежние", PR.sh_prezhnie_tablicy, k, 60)[0] is True


def test_m_proverka_podmena_yachejki_tablicy_kruga_na_kopii_krasnaya_kod_1(tmp_path):
    """Настоящие таблицы: на копии подменена ячейка m_krug1_varianty.csv (мера) — шаг «мера и планка» красный, код 1; на оригинале — 0."""
    komanda = [sys.executable, str(ROOT / "scripts/diap/m_proverka.py"), "--shagi", "мера,даты"]
    ish = subprocess.run(komanda, cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert ish.returncode == 0 and "OK: мера и планка" in ish.stdout, ish.stdout
    kopiya = tmp_path / "tabl"
    shutil.copytree(ROOT / "docs/plany/diap/tables", kopiya)
    f = kopiya / "m_krug1_varianty.csv"
    f.write_bytes(f.read_bytes().replace(b",1.235503,", b",1.335503,", 1))  # mera_strategii первой строки (S5 № 01)
    r = subprocess.run(komanda + ["--tabl", str(kopiya)], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 1 and "НЕ OK: мера и планка" in r.stdout and "m_krug1_varianty.csv" in r.stdout, r.stdout
    assert K.KARTOCHKI.exists()
