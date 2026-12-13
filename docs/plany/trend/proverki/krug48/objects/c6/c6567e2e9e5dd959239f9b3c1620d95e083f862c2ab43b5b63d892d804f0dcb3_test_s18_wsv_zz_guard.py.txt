"""W15-SV: сторож тестов (класс № 204 в, г). Снимок боевых артефактов делается при сборе тестов (до любого теста); в конце сверка: тесты не создали и не изменили
боевые FREEZE.json, ADMIT.*, CHECKPOINT, ALL_TRIALS, каталог выходов данных W15 и документы команды (законная запись координатора вне прогона тестов сторож не краснит).
Также: seeds в файлах тестов SV — только 85300…85399; литералы seeds допуска — только в `wsv_adm.py`."""
from __future__ import annotations

import hashlib
import re

import s18_wsv_helpers as H

from models_v2.s18 import w1_reg as REG

SV = H.ROOT / "docs/otchety/harj_struct/W15/SV"
WATCH = [SV / n for n in ("FREEZE.json", "ADMIT.json", "ADMIT.lock", "CARD.md", "DIFF.md", "REG.json", "GATES.md", "SEEDS.md", "RISKS.md")] + [REG.CKPT, REG.TRIALS]
DATA = H.ROOT / "data/regen/harj_struct/W15"


def snap() -> dict:
    s = {str(p): (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет") for p in WATCH}
    s["data/W15"] = str(sorted(q.name for q in DATA.rglob("*")) if DATA.exists() else "нет")
    return s


BEFORE = snap()


def test_boevye_artefakty_ne_tronuty_testami():
    assert snap() == BEFORE


def test_seeds_testov_v_diapazone():
    for f in H.ROOT.joinpath("tests").glob("*wsv*.py"):
        txt = f.read_text(encoding="utf-8")
        for n in re.findall(r"\b8[0-9]{4}\b|\b9[0-9]{4}\b", txt):
            assert 85300 <= int(n) <= 85399 or f.name == "test_s18_wsv_zz_guard.py", (f.name, n)


def test_seeds_dopuska_tolko_v_wsv_adm():
    pat = re.compile(r"\b95" + r"3[0-9]{2}\b")
    hits = {f.name for f in H.MOD.glob("wsv_*.py") if pat.search(f.read_text(encoding="utf-8"))}
    assert hits == {"wsv_adm.py"}, hits
