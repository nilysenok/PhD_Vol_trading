"""K9, медленная проверка: KONTR_SLOW=1. Счётчики кругов 1 и 2 после добавления круга 3 пересчитываются побайтно прежними (таблицы из docs). Нужен куб K6; ≈3 + 7 мин, 6 процессов."""
import os
from pathlib import Path

import pytest

from moex_volatility.kontr.chestnyj import krug

KORENX = Path(__file__).resolve().parents[1]
KUB = KORENX / "moex_volatility" / "kontr" / "out" / "kub" / "k6_2026-12-04"
DOCS = KORENX / "docs" / "plany" / "kontr" / "chestnyj"
pytestmark = pytest.mark.skipif(os.environ.get("KONTR_SLOW") != "1", reason="медленный тест: KONTR_SLOW=1")
KRUG_1 = ("KRUG_1.csv", "KRUG_1_rezerv.csv", "KRUG_1_svodka.csv", "KRUG_1_tablica.md", "KRUG_1_parametry.csv", "KRUG_1_luchshij_tikery.csv")
KRUG_2 = ("KRUG_2.csv", "KRUG_2_rezerv.csv", "KRUG_2_svodka.csv", "KRUG_2_tablica.md", "KRUG_2_dopusk.csv", "KRUG_2_w13_povtory.csv", "KRUG_2_parametry.csv", "KRUG_2_luchshij_tikery.csv")


@pytest.mark.parametrize("karta,fajly", [(1, KRUG_1), (2, KRUG_2)], ids=["krug_1", "krug_2"])
def test_krugi_1_i_2_posle_dobavleniya_kruga_3_poschitany_pobajtno_prezhnimi(tmp_path, karta, fajly):
    assert krug.main(["--karta", str(karta), "--kub", str(KUB), "--out", str(tmp_path / f"krug{karta}")]) == 0
    for nazv in fajly:
        assert (tmp_path / f"krug{karta}" / nazv).read_bytes() == (DOCS / nazv).read_bytes(), f"{nazv} изменился"
