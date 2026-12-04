"""Проверки документов листа В6-H22R3 (только чтение). Запуск из корня копии:
    python3 docs/plany/lgbm/gipotezy_h22_r3/diag/check_r3.py cards | nofull | order | expect | pit

cards  — карточек H22-<N>.md (N ≥ 16) не меньше четырёх, у каждой все обязательные разделы и они не пусты.
nofull — READ_FILES_R3.csv и тексты скриптов не называют файлов full / fwd / OTL и запрещённых каталогов листа; каждая строка документов со словом full
         и десятичным числом (не датой) содержит путь к отчёту-источнику (docs/…) — новых чисел full лист не создаёт.
order  — PORYADOK.md: раздел «Первые три» называет ровно три разные карточки листа, у каждой в таблице указано число обучений.
expect — раздел «Ожидаемый эффект на dev» каждой карточки ссылается на существующую таблицу диагностики (diag/E<k>…csv) или содержит слова «оценка без расчёта».
pit    — E4_sobytiya_dannye.csv: у каждого ряда событий непустой источник и PIT-статус «есть» / «нет» / «правило»; рядов не меньше шести.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
FIELDS = ("## Механизм", "## Что меняется в коде", "## Ожидаемый эффект на dev", "## Отличие от ближайшей непрошедшей ступени", "## Критерий успеха (до счёта)",
          "## Критерий остановки", "## Число обучений", "## Проверки утечек", "## Пометка о full")
NUM = re.compile(r"(?<![\d.,])\d+[,.]\d{2,}(?![\d.])")
SCRIPTS = ("diag_r3.py", "r3_lib.py", "r3_div.py", "r3_cal.py", "r3_or.py")
BAN_DIRS = ("plany/lgbm/vorota", "plany/lgbm/itog", "ZHURNAL", "gl3v_lgbm/h22f", "gl3v_lgbm/h22g", "gl3v_lgbm/h1f")
FIRST = 16


def num(p: Path) -> int:
    return int(re.search(r"H22-(\d+)", p.name).group(1))


def cards() -> list:
    return sorted([p for p in DOCS.glob("H22-*.md") if num(p) >= FIRST], key=num)


def sections(text: str) -> dict:
    out, cur = {}, None
    for ln in text.splitlines():
        if ln.startswith("## "):
            cur = ln.strip()
            out[cur] = []
        elif cur:
            out[cur].append(ln)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def chk_cards() -> int:
    miss, cs = 0, cards()
    for p in cs:
        s = sections(p.read_text(encoding="utf-8"))
        for f in FIELDS:
            if len(s.get(f, "")) < 20:
                miss += 1
                print("нет поля:", p.name, f)
    ok = miss == 0 and len(cs) >= 4
    print(f"cards: {'OK' if ok else 'ОТКАЗ'}, карточек {len(cs)}, полей не хватает {miss}")
    return 0 if ok else 1


def nofull() -> int:
    bad = []
    rf = (HERE / "READ_FILES_R3.csv").read_text(encoding="utf-8")
    for w in ("full", "fwd", "OTL", "PROTOKOL_OTLOZH") + BAN_DIRS:
        if w in rf:
            bad.append(f"READ_FILES_R3.csv: {w}")
    for sc in SCRIPTS:
        for m in re.findall(r"[\w./\-{}]+\.(?:parquet|csv)", (HERE / sc).read_text(encoding="utf-8")):
            if re.search(r"full|fwd|OTL", m) or any(b in m for b in BAN_DIRS):
                bad.append(f"{sc}: {m}")
    for p in sorted(DOCS.glob("*.md")):
        for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"(?<![\w])full(?![\w])", ln) and NUM.search(ln) and "docs/" not in ln:
                bad.append(f"{p.name}:{i}")
    for b in bad:
        print("нарушение:", b)
    print("nofull: OK" if not bad else f"nofull: ОТКАЗ ({len(bad)})")
    return 0 if not bad else 1


def order() -> int:
    t = (DOCS / "PORYADOK.md").read_text(encoding="utf-8")
    first = next((v for k, v in sections(t).items() if "ервые три" in k), "")
    ids = list(dict.fromkeys(re.findall(r"\*\*(H22-\d+)\*\*", first)))
    names = {p.stem for p in cards()}
    tab = [ln for ln in t.splitlines() if ln.startswith("| H22-")]
    with_n = {re.match(r"\| (H22-\d+)", ln).group(1) for ln in tab if re.search(r"\|\s*\d+\s*\|", ln)}
    ok = len(ids) == 3 and set(ids) <= names and set(ids) <= with_n and "бучени" in t
    print(f"order: {'OK' if ok else 'ОТКАЗ'}, первых три: {', '.join(ids)}; обучений названо у {len(with_n)} карточек из {len(names)}")
    return 0 if ok else 1


def expect() -> int:
    bad, cs = 0, cards()
    for p in cs:
        s = sections(p.read_text(encoding="utf-8")).get(FIELDS[2], "")
        refs = re.findall(r"diag/(E\d\w*\.csv)", s)
        if not (refs and all((HERE / r).exists() for r in refs)) and "оценка без расчёта" not in s:
            bad += 1
            print("нет основания:", p.name)
    ok = bad == 0 and len(cs) >= 4
    print(f"expect: {'OK' if ok else 'ОТКАЗ'}, карточек {len(cs)}, без основания {bad}")
    return 0 if ok else 1


def pit() -> int:
    with open(HERE / "E4_sobytiya_dannye.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    no_src = sum(1 for r in rows if len((r.get("источник") or "").strip()) < 5 or len((r.get("файл") or "").strip()) < 5)
    no_pit = sum(1 for r in rows if (r.get("дата_известности") or "").strip() not in ("есть", "нет", "правило") or len((r.get("как_задана_известность") or "").strip()) < 1)
    ok = len(rows) >= 6 and no_src == 0 and no_pit == 0
    print(f"pit: {'OK' if ok else 'ОТКАЗ'}, рядов событий {len(rows)}, без источника {no_src}, без PIT-статуса {no_pit}")
    return 0 if ok else 1


if __name__ == "__main__":
    f = {"cards": chk_cards, "nofull": nofull, "order": order, "expect": expect, "pit": pit}.get(sys.argv[1] if len(sys.argv) == 2 else "")
    if f is None:
        print("использование: check_r3.py cards | nofull | order | expect | pit")
        sys.exit(2)
    sys.exit(f())
