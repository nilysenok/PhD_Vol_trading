"""K52: инструменты дирижёра в docs/plany/kontr/instrumenty (kand.py, regress.sh, sverka_heshej.py). Без сети, данные только разработки."""
import csv
import hashlib
import importlib.util
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INSTR = ROOT / "docs/plany/kontr/instrumenty"
PRAVILA = ROOT / "docs/plany/kontr/pravila"

KAND35 = "AM01/S1, AM01/S2, AM02/S1, AM02/S2, AM03/S1, AM03/S2, AM04/S1, AM04/S2, AM05/S1, AM05/S2, AM06/S1, AM06/S2, AM09/S1"
KAND34 = ("AL01/S1, AL01/S2, AL02/S1, AL02/S2, AL03/S1, AL03/S2, AL04/S1, AL05/S1, AL05/S2, AL06/S1, AL06/S2, "
          "AL09/S1, AL09/S2, AL10/S1, AL11/S1")


def _kand():
    spec = importlib.util.spec_from_file_location("kand_k52", INSTR / "kand.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _krug(papka, osn, bez):
    """Синтетический круг Z: osn/bez — списки (v, z, n, z_bez, n_bez, sd) только для S1; S2 копирует S1."""
    hd = ["variant", "ispolnenie", "S1_sharpe_izbytochnyj", "S1_dohodnost_pct", "S1_prosadka_pct", "S1_pribylnyh_pct",
          "S1_ekspoziciya_pct", "S2_sharpe_izbytochnyj", "S2_dohodnost_pct", "S2_prosadka_pct", "S2_pribylnyh_pct",
          "S2_ekspoziciya_pct", "korrelyaciya", "sdelok_vsego_S1", "sdelok_vsego_S2"]
    with open(papka / "KRUG_9.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hd)
        for v, z, n, _zb, _nb, sd in osn:
            for e, sh in (("zakrytie_t", z), ("otkrytie_t1", n)):
                w.writerow([v, e, sh, 1, 2, 3, 4, sh, 1, 2, 3, 4, 0.9, sd, sd])
    with open(papka / "KRUG_9_bez_luchshih.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "ispolnenie", "opredelenie", "strategiya", "sharpe_bez"])
        for v, _z, _n, zb, nb, _sd in bez:
            for e, sh in (("zakrytie_t", zb), ("otkrytie_t1", nb)):
                for s in ("S1", "S2"):
                    w.writerow([v, e, "s_dividendami", s, sh])
                    w.writerow([v, e, "bez_dividendov", s, -9])  # чужое определение не должно влиять


def test_kand_krug35_i_34():
    k = _kand()
    assert k.vyvod(35).splitlines()[-1] == "kandidaty: " + KAND35
    assert k.vyvod(34).splitlines()[-1] == "kandidaty: " + KAND34
    assert k.vyvod(35).splitlines()[0] == "v s z z_bez n n_bez sd doh pros prib eks kor a b e KAND"


def test_kand_usloviya_granicy(tmp_path):
    k = _kand()
    #       v     z    n    z_bez n_bez sd
    ryad = [("A", 1.0, 0.51, 0.9, 0.51, 50),   # всё на границе внутри: кандидат
            ("B", 1.0, 0.5, 0.9, 0.9, 50),     # n ровно 0,5 — строго, нет
            ("C", 1.0, 0.9, 0.9, 0.5, 50),     # n_bez ровно 0,5 — нет
            ("D", 1.0, 0.9, 0.9, 0.9, 49),     # сделок 49 — нет
            ("E", 0.4, 0.9, 0.9, 0.9, 80)]     # z < 0,5: кандидат, если E не дневной
    _krug(tmp_path, ryad, ryad)
    r = {(x["v"], x["s"]): x for x in k.stroki(9, papka=tmp_path)}
    assert [v for (v, s) in r if r[(v, s)]["KAND"] and s == "S1"] == ["A", "E"]
    # чужое определение (-9) не подменяет s_dividendami
    assert r[("A", "S1")]["n_bez"] == 0.51
    # дневной вариант: условие (б) при обоих исполнениях
    r = {(x["v"], x["s"]): x for x in k.stroki(9, ("E",), papka=tmp_path)}
    assert not r[("E", "S1")]["KAND"] and r[("A", "S1")]["KAND"]


def test_kand_perepytannyj_znak(tmp_path):
    k = _kand()
    ryad = [("A", -0.9, -0.9, -0.9, -0.9, 80)]
    _krug(tmp_path, ryad, ryad)
    assert not k.stroki(9, papka=tmp_path)[0]["KAND"]
    assert k.vyvod(9, papka=tmp_path).splitlines()[-1] == "kandidaty: "


def _regress(*args):
    return subprocess.run(["sh", str(INSTR / "regress.sh"), *map(str, args)], capture_output=True, text=True, cwd=ROOT)


def test_regress_odin_krug_i_pustoj(tmp_path):
    r = _regress(35, 35, tmp_path / "ok")
    assert r.stdout.strip().splitlines()[-1] == "sravneno fajlov: 10; plohih priznak: 0", r.stdout + r.stderr
    # круг без карточки: ничего не создано -> X = 0, Y = 1
    r = _regress(99999, 99999, tmp_path / "pusto")
    assert r.stdout.strip().splitlines()[-1] == "sravneno fajlov: 0; plohih priznak: 1"


def test_regress_lovit_lishnij_fajl(tmp_path):
    # файл круга, которого нет в pravila/, — плохой признак (расхождение состава)
    out = tmp_path / "o"
    out.mkdir()
    (out / "KRUG_35_lishnij.csv").write_text("x\n")
    r = _regress(35, 35, out)
    assert "net v pravila: KRUG_35_lishnij.csv" in r.stdout
    assert r.stdout.strip().splitlines()[-1] == "sravneno fajlov: 11; plohih priznak: 1"


def _prognat_sverku(tmp_path, monkeypatch, ispravit):
    from moex_volatility.kontr.pravila import dannye_tf
    doc = tmp_path / "docs/plany/kontr/pravila"
    (doc / "varianty").mkdir(parents=True)
    js = doc / "varianty/Z1.json"
    js.write_text("{}")
    h = hashlib.sha256(b"{}").hexdigest()
    kod, dan = "a" * 64, "b" * 64
    sj = h if ispravit else "c" * 64
    (doc / "VERIFY_Z1.md").write_text(f"sha_koda: {kod}\nsha_dannyh: {dan}\nsha_varianta_json: {sj}\n\nВЕРДИКТ: подтверждено\n",
                                      encoding="utf-8")
    monkeypatch.setattr(dannye_tf, "sha_koda", lambda *a, **k: kod)
    monkeypatch.setattr(dannye_tf, "sha_dannyh", lambda *a, **k: dan)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["sverka_heshej.py", "Z1"])
    runpy.run_path(str(INSTR / "sverka_heshej.py"), run_name="__main__")


def test_sverka_ok_i_isporchennyj_hesh(tmp_path, monkeypatch, capsys):
    (tmp_path / "ok").mkdir()
    _prognat_sverku(tmp_path / "ok", monkeypatch, True)
    assert capsys.readouterr().out.strip().splitlines()[-1] == "VSE_OK"
    (tmp_path / "bad").mkdir()
    _prognat_sverku(tmp_path / "bad", monkeypatch, False)
    assert capsys.readouterr().out.strip().splitlines()[-1] == "NE_OK"


def test_sverka_ne_podtverzhdeno_ne_ok(tmp_path, monkeypatch, capsys):
    (tmp_path / "x").mkdir()
    _prognat_sverku(tmp_path / "x", monkeypatch, True)
    capsys.readouterr()
    v = tmp_path / "x/docs/plany/kontr/pravila/VERIFY_Z1.md"
    v.write_text(v.read_text(encoding="utf-8").replace("подтверждено", "ждёт проверки"), encoding="utf-8")
    monkeypatch.chdir(tmp_path / "x")
    runpy.run_path(str(INSTR / "sverka_heshej.py"), run_name="__main__")
    assert capsys.readouterr().out.strip().splitlines()[-1] == "NE_OK"
