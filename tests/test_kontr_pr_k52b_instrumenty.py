"""K52b (K15-45): починка двух инструментов дирижёра — kand.py (дробное число сделок сборки) и sverka_heshej.py (замок сборки).
Синтетика во временных файлах, данные разработки не читаются. Мутанты: прежний `int(...)` падает на `114.25`; сравнение с хэшем одного файла
сборки (прежнее поведение) даёт NE_OK; правка файла члена после проверки ловится."""
import csv
import hashlib
import importlib.util
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTR = ROOT / "docs/plany/kontr/instrumenty"


def _kand():
    spec = importlib.util.spec_from_file_location("kand_k52b", INSTR / "kand.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _krug(papka, ryad):
    """KRUG_9 для S1 и S2 (S2 копирует S1); ряд — (variant, sharpe, sharpe_bez, sdelok-строкой); оба исполнения равны, как у сборки."""
    hd = ["variant", "ispolnenie", "S1_sharpe_izbytochnyj", "S1_dohodnost_pct", "S1_prosadka_pct", "S1_pribylnyh_pct", "S1_ekspoziciya_pct",
          "S2_sharpe_izbytochnyj", "S2_dohodnost_pct", "S2_prosadka_pct", "S2_pribylnyh_pct", "S2_ekspoziciya_pct", "korrelyaciya",
          "sdelok_vsego_S1", "sdelok_vsego_S2"]
    with open(papka / "KRUG_9.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hd)
        for v, sh, _b, sd in ryad:
            for e in ("zakrytie_t", "otkrytie_t1"):
                w.writerow([v, e, sh, 1, 2, 3, 4, sh, 1, 2, 3, 4, 0.9, sd, sd])
    with open(papka / "KRUG_9_bez_luchshih.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "ispolnenie", "opredelenie", "strategiya", "sharpe_bez"])
        for v, _sh, b, _sd in ryad:
            for e in ("zakrytie_t", "otkrytie_t1"):
                for s in ("S1", "S2"):
                    w.writerow([v, e, "s_dividendami", s, b])


def test_kand_drobnoe_chislo_sdelok(tmp_path):
    k = _kand()
    _krug(tmp_path, [("A", 1.0, 0.9, "114.25"), ("B", 1.0, 0.9, "49.75"), ("C", 1.0, 0.9, "50.0"), ("D", 1.0, 0.9, "60")])
    r = {x["v"]: x for x in k.stroki(9, papka=tmp_path) if x["s"] == "S1"}
    assert r["A"]["sd"] == 114.25 and r["A"]["a"] is True
    assert r["B"]["a"] is False and r["B"]["KAND"] is False      # 49,75 < 50 — условие (а) не выполнено
    assert r["C"]["a"] is True and r["D"]["a"] is True            # ровно 50 — выполнено
    строки = k.vyvod(9, papka=tmp_path).splitlines()
    assert строки[1].split()[6] == "114.25"                        # печатается как есть
    assert строки[7].split()[6] == "60" and строки[5].split()[6] == "50"                          # целое — без «.0», как прежде
    assert строки[-1] == "kandidaty: A/S1, A/S2, C/S1, C/S2, D/S1, D/S2"


def test_kand_sborka_stroka_po_sledujushchemu_baru(tmp_path):
    k = _kand()
    _krug(tmp_path, [("A", 0.8, 0.7, "114.25")])
    a = k.stroki(9, papka=tmp_path)[0]
    assert (a["z"], a["n"], a["z_bez"], a["n_bez"]) == (0.8, 0.8, 0.7, 0.7) and a["KAND"]


def test_kand_krug_bez_sborok_prezhnij_vyvod():
    k = _kand()
    assert k.vyvod(35).splitlines()[-1].startswith("kandidaty: AM01/S1")
    for строка in k.vyvod(40).splitlines()[1:-1]:
        assert строка.split()[6].isdigit()                         # у обычных кругов число сделок целое


def _sverka(tmp_path, monkeypatch, sjson, ispravit_chlen=False):
    """Каталог с Z1.json — сборкой из M1, M2; VERIFY_Z1.md с sha_varianta_json = sjson(путь сборки)."""
    from moex_volatility.kontr.pravila import dannye_tf, sborka_zagruzka
    doc = tmp_path / "docs/plany/kontr/pravila"
    (doc / "varianty").mkdir(parents=True)
    v = doc / "varianty"
    (v / "M1.json").write_text('{"a": 1}')
    (v / "M2.json").write_text('{"b": 2}')
    ch = lambda n: [{"variant": f"M{n}", "strategiya": s, "ves": 1.0} for s in ("S1",)]
    (v / "Z1.json").write_text(json.dumps({"id": "Z1", "sborka": {"S1": ch(1) + ch(2), "S2": ch(1)}}))
    kod, dan = "a" * 64, "b" * 64
    sj = {"zamok": sborka_zagruzka.hesh_json, "fajl": dannye_tf.hash_fajla}[sjson](v / "Z1.json")
    (doc / "VERIFY_Z1.md").write_text(f"sha_koda: {kod}\nsha_dannyh: {dan}\nsha_varianta_json: {sj}\n\nВЕРДИКТ: подтверждено\n", encoding="utf-8")
    if ispravit_chlen:
        (v / "M2.json").write_text('{"b": 3}')
    monkeypatch.setattr(dannye_tf, "sha_koda", lambda *a, **k: kod)
    monkeypatch.setattr(dannye_tf, "sha_dannyh", lambda *a, **k: dan)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["sverka_heshej.py", "Z1"])
    runpy.run_path(str(INSTR / "sverka_heshej.py"), run_name="__main__")


def test_sverka_sborka_zamok_ok(tmp_path, monkeypatch, capsys):
    _sverka(tmp_path, monkeypatch, "zamok")
    assert capsys.readouterr().out.strip().splitlines()[-1] == "VSE_OK"


def test_sverka_sborka_hesh_odnogo_fajla_ne_ok(tmp_path, monkeypatch, capsys):
    """Мутант: хэш только файла сборки (прежняя запись) не равен замку сборки."""
    _sverka(tmp_path, monkeypatch, "fajl")
    assert capsys.readouterr().out.strip().splitlines()[-1] == "NE_OK"


def test_sverka_sborka_pravka_chlena_ne_ok(tmp_path, monkeypatch, capsys):
    """Файл члена изменён после проверки — замок сборки меняется."""
    _sverka(tmp_path, monkeypatch, "zamok", ispravit_chlen=True)
    assert capsys.readouterr().out.strip().splitlines()[-1] == "NE_OK"


def test_sverka_obychnyj_variant_kak_prezhde(tmp_path, monkeypatch, capsys):
    from moex_volatility.kontr.pravila import dannye_tf
    doc = tmp_path / "docs/plany/kontr/pravila"
    (doc / "varianty").mkdir(parents=True)
    (doc / "varianty/Z2.json").write_text("{}")
    kod, dan = "a" * 64, "b" * 64
    (doc / "VERIFY_Z2.md").write_text(f"sha_koda: {kod}\nsha_dannyh: {dan}\nsha_varianta_json: {hashlib.sha256(b'{}').hexdigest()}\n\n"
                                      "ВЕРДИКТ: подтверждено\n", encoding="utf-8")
    monkeypatch.setattr(dannye_tf, "sha_koda", lambda *a, **k: kod)
    monkeypatch.setattr(dannye_tf, "sha_dannyh", lambda *a, **k: dan)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["sverka_heshej.py", "Z2"])
    runpy.run_path(str(INSTR / "sverka_heshej.py"), run_name="__main__")
    assert capsys.readouterr().out.strip().splitlines()[-1] == "VSE_OK"
