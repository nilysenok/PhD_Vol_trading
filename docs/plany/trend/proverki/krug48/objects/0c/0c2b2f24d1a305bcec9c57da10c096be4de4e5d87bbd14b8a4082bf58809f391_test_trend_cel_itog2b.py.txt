"""Л37: итог Т-005 (`CEL_ITOG2.md`) закреплён на открытиях 1–47 и реестре кругов ≤ 10 (`cel_itog2.N_OPEN_ITOG2`, `LAST_KRUG_ITOG2`) — открытия и строки после границы его не меняют и не роняют.
Проверка на копии файлов во временной папке: к концу `vorota.csv`, `vorota_k.csv`, `vorota_bd.csv` дописано открытие 55 с заведомо лучшей мерой пары — выбор лучшей пары, имена, срезы и текст документа прежние.
Мутации: граница открытий снята (N_OPEN_ITOG2 огромен) — тест падает; граница реестра снята (круги 1–11) — тест падает. К барам ворот и в сеть не ходит."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_itog2 as I2  # noqa: E402
import cel_run as R  # noqa: E402

NEW = "55"


def append_opening(src, dst, best):
    """Копия csv с дописанными строками открытия 55 (копия строк последнего номера); в `vorota_k.csv` мера пары — `best` (заведомо лучшая)."""
    with open(src, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        head, rows = rd.fieldnames, list(rd)
    last = rows[-1]["num"]
    extra = [dict(r, num=NEW) for r in rows if r["num"] == last]
    for r in extra:
        if "mera_pair_k" in r:
            r["mera_pair_k"] = best
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=head)
        w.writeheader()
        w.writerows(rows + extra)


@pytest.fixture
def extended(tmp_path):
    for name in ("vorota.csv", "vorota_k.csv", "vorota_bd.csv"):
        append_opening(R.CEL / name, tmp_path / name, "-9")
    return tmp_path / "vorota.csv"


def check_frozen(vorota):
    """Известный ответ: входы итога Т-005 по расширенным файлам равны входам по настоящим; документ из них — тот же, что в репозитории."""
    import chest_lib as CL
    base, ext = I2.inputs(), I2.inputs(vorota)
    assert len(ext["rows"]) == 47 and ext["rows"] == base["rows"] and ext["num"] == base["num"] and ext["row"] == base["row"]
    assert max(int(k) for k in ext["kmap"]) == 47 and max(int(k) for k in ext["bdmap"]) == 47 and NEW not in ext["kmap"] and NEW not in ext["bdmap"]
    assert ext["reestr"]["krug"].max() <= 10 and len(ext["reestr"]) == len(base["reestr"])
    gc = json.loads(I2.CACHE.read_text(encoding="utf-8"))
    assert I2.build(I2.make_ctx(ext, gc, CL.kr_diss())) == I2.DOC_PATH.read_text(encoding="utf-8")


def test_itog2_frozen_on_openings_1_47_with_later_rows(extended):
    check_frozen(extended)


def test_mutation_openings_bound_removed(extended, monkeypatch):
    monkeypatch.setattr(I2, "N_OPEN_ITOG2", 10**6)
    with pytest.raises((AssertionError, KeyError, FileNotFoundError)):        # на мутанте тест падает (лишние открытия попали в итог либо у них нет рядов)
        check_frozen(extended)


def test_mutation_reestr_bound_removed(extended, monkeypatch):
    monkeypatch.setattr(I2, "LAST_KRUG_ITOG2", 11)
    with pytest.raises((AssertionError, KeyError)):
        check_frozen(extended)
