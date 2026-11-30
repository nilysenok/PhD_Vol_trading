"""Статус независимых проверок версии (Р3-FXT): строки-вердикты из всех `VERIFY*.md` под `docs/otchety/gl3v` сопоставляются с версией по id ряда,
имени ряда и горизонту. Только чтение. Вердикт — последняя ячейка строки таблицы: «воспроизведено» / «с замечаниями» / «не воспроизведено».
"""
from __future__ import annotations

import re
from pathlib import Path

from ..m7 import spec

DOCS = spec.ROOT / "docs/otchety/gl3v"
# имя ряда в строках проверок: точное — не требует отсутствия другого id в строке; общее — требует (иначе «XGBoost h5: `T2U.Kv.r2`» засчитается точной)
SPECIFIC = {"T1-FULL-FINAL": ["HAR-J FINAL"], "T2-FULL": ["XGBoost T2 FULL"], "T2-FULL.r2": ["XGBoost T2 FULL"], "T3-FULL": ["LightGBM T3 FULL"],
            "T1-C3B-HARC-F": ["HAR-C"], "T2-C3-ENS.full": ["ансамбль"]}
GENERIC = {"T1-FULL-FINAL": ["HAR-J h"], "T2-FULL": ["XGBoost h"], "T2-FULL.r2": ["XGBoost h"], "T3-FULL": ["LightGBM h"]}
RANK = {"воспроизведено": 0, "с замечаниями": 1, "не воспроизведено": 2}


def verdict_of(cell: str):
    s = cell.replace("*", "").lower()
    if "не воспроизвед" in s:
        return "не воспроизведено"
    if "воспроизвед" not in s:
        return None
    return "с замечаниями" if "замечани" in s else "воспроизведено"


def read_rows(root: Path = DOCS) -> list:
    """[(файл относительно root, текст объекта, вердикт, ячейка вердикта)] по всем `VERIFY*.md`."""
    out = []
    for f in sorted(Path(root).rglob("VERIFY*.md")):
        for ln in f.read_text(encoding="utf-8").splitlines():
            cells = [c.strip() for c in ln.strip().strip("|").split("|")] if ln.lstrip().startswith("|") else []
            v = verdict_of(cells[-1]) if len(cells) >= 2 else None
            if v:
                out.append((str(f.relative_to(root)), " | ".join(cells[:-1]), v, cells[-1].replace("*", "")))
    return out


def _id_in(text: str, sid: str) -> bool:
    return re.search(r"(?<![\w.-])" + re.escape(sid) + r"(?![\w-])(?!\.\w)", text) is not None


def kl_set(text: str) -> set:
    return {"KL" + m for m in re.findall(r"[KК][LЛ]\s?(\d(?:b\b)?)", text)}


def row_matches(text: str, sid: str, h: int, kl: str, with_kl: bool) -> bool:
    if "справочно" in text.lower():  # строка «КЛ4 (справочно)» — не проверка версии
        return False
    # h: «h5» / «h = 5» в тексте или отдельная ячейка таблицы «| 5 |»
    if not (re.search(rf"(?<![\w])h\s*=?\s*{h}(?!\d)", text) or re.search(rf"(?:^|\| ){h} \|", text)):
        return False
    ks = kl_set(text) - {"KL0"}
    if (kl not in ks) if with_kl else bool(ks):
        return False
    if _id_in(text, sid) or any(a in text for a in SPECIFIC.get(sid, [])):
        return True
    other_id = re.search(r"`[A-Za-z][\w.-]*`", text) is not None
    return (not other_id) and any(a in text for a in GENERIC.get(sid, []))


def status(rows: list, sid: str, h: int, kl: str, with_kl: bool) -> dict | None:
    """{'status', 'refs'} по строкам-вердиктам; None — ни одной строки. Худший из найденных вердиктов."""
    hit = [r for r in rows if row_matches(r[1], sid, h, kl, with_kl)]
    if not hit:
        return None
    worst = max((r[2] for r in hit), key=RANK.get)
    return {"status": worst, "refs": [f"{r[0]}: {r[1][:90]} — {r[3][:60]}" for r in hit]}


def accepted(st) -> bool:
    return bool(st) and st["status"] in ("воспроизведено", "с замечаниями")


# --- Р7-FIX8: реестр вердиктов `VERIFY_STATUS_ITOG.csv` (пишет дирижёр) для версий и канала гибрида выпуска R8 ---
REGISTRY = DOCS / "VERIFY_STATUS_ITOG.csv"
# Слова проверяющих → слова статуса манифеста. VERIFY_S5 пишет «воспроизведено», VERIFY_B6 — «подтверждена» / «подтверждена с оговорками»; в манифесте одно слово на смысл.
# Слово вне таблицы («уточнено», «частично», пустое) статуса не даёт: строка пропускается, молча «воспроизведено» не засчитывается.
MAP = {"воспроизведено": "воспроизведено", "воспроизведено с замечаниями": "с замечаниями", "воспроизведено с замечанием": "с замечаниями",
       "подтверждена": "воспроизведено", "подтверждена с оговорками": "с замечаниями", "подтверждена с оговоркой": "с замечаниями",
       "не воспроизведено": "не воспроизведено", "не подтверждена": "не воспроизведено"}
PENDING = "ждёт проверки (R8)"


def map_verdict(cell: str):
    """Слово статуса манифеста по ячейке «вердикт» реестра (`MAP`) или None."""
    return MAP.get(" ".join(cell.replace("*", "").lower().split()))


def read_registry(path: Path = REGISTRY) -> list:
    """[(объект, статус манифеста | None, ячейка вердикта, время)] в порядке файла; файла нет — пусто (реестр только дополняется, последняя строка объекта главнее)."""
    import csv  # noqa: PLC0415

    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return [(r["объект"], map_verdict(r["вердикт"]), r["вердикт"], r["время"]) for r in csv.DictReader(f)]


def registry_status(rows: list, ids: tuple, name: str = REGISTRY.name) -> dict | None:
    """Статус по строкам реестра для всех `ids` (id ряда или файла в ячейке «объект»): по каждому id — последняя строка каждого объекта со словом из `MAP`; худший из найденных.
    Нет строки хотя бы у одного id — None («ждёт проверки»)."""
    latest = {}
    for obj, st, raw, when in rows:
        for i in ids:
            if st is not None and _id_in(obj, i):
                latest[(i, obj)] = (st, raw, when)
    if any(not any(k[0] == i for k in latest) for i in ids):
        return None
    worst = max((v[0] for v in latest.values()), key=RANK.get)
    return {"status": worst, "refs": [f"{name}: {o} — {v[1]} ({v[2]})" for (_, o), v in sorted(latest.items())]}


def pending(ids: tuple) -> dict:
    return {"status": PENDING, "refs": [f"нет строки в {REGISTRY.name} для: {', '.join(ids)}; числа — отчёты команды и пересчёт из рядов"]}
