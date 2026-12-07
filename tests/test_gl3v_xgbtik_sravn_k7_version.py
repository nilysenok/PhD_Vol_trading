"""sravn круга 7: версия h1 — из svodka/VYBOR.csv (картина А), h5 и h22 — из krug_7/VYBOR.csv; в коде версий нет. Известный ответ на временных файлах, мутант (h5 из картины А),
боевая проверка в свежем процессе: материалы главы 3 (`st23_gl3 --check`) и числа круга совпадают с файлами (без записи; реестр процесса pytest не трогается).
"""
from __future__ import annotations

import subprocess
import sys

import pytest
import test_gl3v_xgbtik_helpers as HH

from models_v2.gl3v.xgbtik import consts, sravn_core as C, sravn_data as D

A = "kartina;h;stupen;forma;M17_dev;M17_full;M17_2019\nA;1;S1;F1;0,1;0,2;0,3\nA;5;S5A;F5A;0,1;0,2;0,3\nA;22;S22A;F22A;0,1;0,2;0,3\nB;1;SB;FB;0;0;0\n"
K7 = "h;otkryto_par;dopushcheno_ne_spravok;status;stupen;forma;M17_dev;M17_full;M17_2019\n5;9;3;vybrana;S5;F5;0,4;0,5;0,6\n22;9;3;vybrana;S22;F22;0,7;0,8;0,9\n"


@pytest.fixture
def files(tmp_path, monkeypatch):
    a, k = tmp_path / "VYBOR_A.csv", tmp_path / "VYBOR_K7.csv"
    a.write_text(A, encoding="utf-8")
    k.write_text(K7, encoding="utf-8")
    monkeypatch.setattr(D, "VYBOR", a)
    monkeypatch.setattr(D, "VYBOR7", k)


def test_h1_from_picture_a_h5_h22_from_krug_7(files):
    assert D.version(1) == ("S1", "F1") and D.version(5) == ("S5", "F5") and D.version(22) == ("S22", "F22")
    assert D.version_row(5)["M17_full"] == "0,5"  # числа версии (для самопроверки) — из той же строки


def test_krug_7_without_chosen_row_refuses(files, tmp_path, monkeypatch):
    k = tmp_path / "VYBOR_K7.csv"
    k.write_text(K7.replace("vybrana", "net_dopushchennyh", 1), encoding="utf-8")
    with pytest.raises(C.Refusal):
        D.version(5)
    k.write_text(K7 + K7.splitlines()[1] + "\n", encoding="utf-8")  # две строки одного горизонта — отказ, не «первая»
    with pytest.raises(C.Refusal):
        D.version(5)


def test_mutant_h5_from_picture_a_is_caught(files, tmp_path):
    pkg = HH.mutant(tmp_path, "sravn_data.py", "KRUG7_H = (5, 22)", "KRUG7_H = ()")
    m = HH.mod(pkg, "sravn_data")
    m.VYBOR = D.VYBOR
    assert m.version(5) == ("S5A", "F5A") != D.version(5)  # мутант берёт h5 из картины А; тест выше его ловит


def fresh(args: list):
    env = {"OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin", "PYTHONPATH": str(consts.ROOT)}
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.xgbtik.st23_gl3", *args], cwd=consts.ROOT, env=env, capture_output=True, text=True)


needs = pytest.mark.skipif(not (D.VYBOR7.exists() and consts.CELLS.exists() and (consts.DOC / "gl3/RYADY.md").exists()), reason="нет боевых файлов")


@needs
def test_real_versions_are_those_of_the_round():
    # X-025, 06.12.2026: h22 — решение владельца (`T12_20v100 · T2a`); прежнее имя `T19u25` осталось строкой сравнения со статусом po_pravilu (правило X-021)
    assert [D.version(h) for h in (1, 5, 22)] == [("T12_18gp12", "T2c30"), ("T12_20v100", "T2c30"), ("T12_20v100", "T2a")]
    rule = [r for r in D._table(D.VYBOR7) if int(r["h"]) == 22 and r["status"] == "po_pravilu"]
    assert [(r["stupen"], r["forma"]) for r in rule] == [("T19u25", "T2a")]


@needs
def test_chapter_3_files_match_a_fresh_build():
    r = fresh(["--check"])
    assert r.returncode == 0 and "файлы совпали" in r.stdout, (r.stdout + r.stderr)[-1500:]


@needs
def test_sravnenie_matches_otchet_krug_7():
    r = fresh(["--check-otchet"])
    assert r.returncode == 0 and r.stdout.count("совпало") == 2, (r.stdout + r.stderr)[-1500:]
