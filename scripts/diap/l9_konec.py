"""L9: приложение и раздел «Где лежит и как пересобрать». Все числа — из таблиц и манифеста."""
import json

from l9_format import ROOT, VHODY_SHA, Otkaz, sha256
from l9_legenda import SSYLKI
from l9_razdely_a import opredeleniya_polnye, sverka_risunka

MANIFEST_L7 = ROOT / "docs/plany/diap/vyhod/l7/manifest.json"


def prilozhenie(dannye):
    """Раздел 10: полная таблица определений, сверка со скриптом рисунка, строки исходного кода (одним списком)."""
    return ["## 10. Приложение", "", *opredeleniya_polnye(dannye), *sverka_risunka(dannye),
            "### Строки исходного кода", "", SSYLKI, ""]


def minuty_polnogo_progona():
    """Минуты полного прогона L7 — из manifest.json (vremya_vsego_s); нет файла — None."""
    if not MANIFEST_L7.is_file():
        return None
    return round(json.loads(MANIFEST_L7.read_text(encoding="utf-8"))["vremya_vsego_s"] / 60)


def gde_lezhit(papka, konec_p2):
    """Раздел 11: пути, порядок пересборки с нуля, проверка одной командой, SHA-256 входных таблиц."""
    m = minuty_polnogo_progona()
    vremya = f"около {m} минут (два процесса, `manifest.json`: `vremya_vsego_s`)" if m else "время — в `manifest.json`"
    out = ["## 11. Где лежит и как пересобрать", "", "Отчёт: `docs/plany/diap/OTCHET_A.md`. Таблицы: `docs/plany/diap/tables/`. "
           "Исходные входы (SHA-256 файлов позиций, цен, ставки, печати): `docs/plany/diap/tables/l6_vhody.csv`.", "",
           f"Соблюдение правил: последняя дата данных в расчёте — {konec_p2}; вход с датой позже неё даёт отказ (код 2), расчёт не "
           "выполняется; подходы B, C, D в этом отчёте не пересчитывались.", "",
           "Порядок с нуля (из корня рабочей копии; L7 раньше L6, потому что L6 читает `vyhod/l7/parametry_A_varianty.csv`):",
           "1. Позиции подхода A (`docs/plany/diap/vyhod/l4/`) и таблицы `tables/l2_*.csv` — готовые, в ветке.",
           f"2. Варианты отбора (L7): полный прогон `python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7` — "
           f"{vremya}; либо готовые позиции из ветки (`vyhod/l7/pozicii_A_varianty.parquet`) и пересчёт таблиц оценки "
           "`... --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta` (секунды).",
           "3. Таблицы подхода A (L6): `python3 scripts/diap/l6_a_tablicy.py`.",
           "4. Этот отчёт: `python3 scripts/diap/l9_otchet.py` (сверка файла с таблицами — с `--check`).",
           "5. Вся цепочка одной командой, ничего не пишет: `python3 scripts/diap/a_proverka.py` — шаги L7, L6, L9 и тесты; "
           "итог `OK` или `НЕ OK`.",
           "Пересчёт с файлом ставки владельца: те же команды шагов 2–3 с ключом `--stavka <файл>` (файл должен покрывать "
           f"весь период с 2022 года и не содержать дат позже {konec_p2}), затем шаг 4.", "",
           "SHA-256 входных таблиц отчёта:", ""]
    for imya in VHODY_SHA:
        f = papka / f"{imya}.csv"
        if not f.is_file():
            raise Otkaz(f"нет входной таблицы {f}")
        try:
            put = f.relative_to(ROOT)
        except ValueError:
            put = f
        out.append(f"- `{put}` — {sha256(f)}")
    return out + [""]
