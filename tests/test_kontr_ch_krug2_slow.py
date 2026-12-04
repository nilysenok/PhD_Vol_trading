"""K8, медленная проверка: KONTR_SLOW=1. Счётчик круга 1 после добавления круга 2 пересчитывается побайтно прежним (`KRUG_1.csv` и таблицы круга 1 из docs). Нужен куб K6; ≈5 мин, 6 процессов."""
import os
from pathlib import Path

import pytest

from moex_volatility.kontr.chestnyj import krug

KORENX = Path(__file__).resolve().parents[1]
KUB = KORENX / "moex_volatility" / "kontr" / "out" / "kub" / "k6_2026-12-04"
DOCS = KORENX / "docs" / "plany" / "kontr" / "chestnyj"
pytestmark = pytest.mark.skipif(os.environ.get("KONTR_SLOW") != "1", reason="медленный тест: KONTR_SLOW=1")


def test_krug_1_posle_dobavleniya_kruga_2_poschitan_pobajtno_prezhnim(tmp_path):
    assert krug.main(["--karta", "1", "--kub", str(KUB), "--out", str(tmp_path / "krug1")]) == 0
    for nazv in ("KRUG_1.csv", "KRUG_1_rezerv.csv", "KRUG_1_svodka.csv", "KRUG_1_tablica.md", "KRUG_1_parametry.csv", "KRUG_1_luchshij_tikery.csv"):
        assert (tmp_path / "krug1" / nazv).read_bytes() == (DOCS / nazv).read_bytes(), f"{nazv} изменился"
