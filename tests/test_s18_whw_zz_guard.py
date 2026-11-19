"""W15-HW: сторож тестов (класс № 204 в, г). Снимок боевых артефактов делается при сборе тестов (до любого теста); в конце сверка: тесты не создали и не изменили
боевые FREEZE.json, ADMIT.*, CHECKPOINT, ALL_TRIALS, каталог выходов данных W15 и документы команды (законная запись координатора вне прогона тестов сторож не краснит).
Также: seeds в файлах тестов HW — только 85400…85499; литералы seeds допуска — только в `whw_adm.py`; сам сторож не слеп (изменение отслеживаемого файла виден)."""
from __future__ import annotations

import hashlib
import re

import s18_whw_helpers as H

from models_v2.s18 import w1_reg as REG

HW = H.ROOT / "docs/otchety/harj_struct/W15/HW"
WATCH = [HW / n for n in ("FREEZE.json", "ADMIT.json", "ADMIT.lock", "CARD.md", "DIFF.md", "REG.json", "GATES.md", "SEEDS.md", "RISKS.md")] + [REG.CKPT, REG.TRIALS]
DATA = H.ROOT / "data/regen/harj_struct/W15"


def snap(watch=None, data=DATA) -> dict:
    s = {str(p): (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет") for p in (WATCH if watch is None else watch)}
    s["data/W15"] = str(sorted(q.name for q in data.rglob("*")) if data.exists() else "нет")
    return s


BEFORE = snap()


def test_boevye_artefakty_ne_tronuty_testami():
    assert snap() == BEFORE


def test_storozh_ne_slep(tmp_path):
    f, d = tmp_path / "FREEZE.json", tmp_path / "data"
    s0 = snap([f], d)
    f.write_text("{}")
    assert snap([f], d) != s0                         # создан боевой артефакт — снимок изменился
    s1 = snap([f], d)
    f.write_text("{ }")
    assert snap([f], d) != s1                         # изменён
    s2 = snap([f], d)
    (d / "HW").mkdir(parents=True)
    assert snap([f], d) != s2                         # создан каталог выходов


def test_seeds_testov_v_diapazone():
    for f in H.ROOT.joinpath("tests").glob("*whw*.py"):
        txt = f.read_text(encoding="utf-8")
        for n in re.findall(r"\b8[0-9]{4}\b|\b9[0-9]{4}\b", txt):
            assert 85400 <= int(n) <= 85499 or f.name == "test_s18_whw_zz_guard.py", (f.name, n)


def test_seeds_dopuska_tolko_v_whw_adm():
    pat = re.compile(r"\b95" + r"4[0-9]{2}\b")
    hits = {f.name for f in H.MOD.glob("whw_*.py") if pat.search(f.read_text(encoding="utf-8"))}
    assert hits == {"whw_adm.py"}, hits
