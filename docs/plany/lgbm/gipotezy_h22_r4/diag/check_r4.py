"""Проверки документов листа В9-H22R4 (только чтение). Запуск из корня копии:
    python3 docs/plany/lgbm/gipotezy_h22_r4/diag/check_r4.py cards | nofull | order | expect | rows

cards  — карточек H22-<N>.md (N ≥ 22) не меньше пяти, у каждой все обязательные разделы (как у набора 3) и они не пусты.
nofull — READ_FILES_R4.csv и тексты скриптов не называют файлов full / fwd / OTL и запрещённых каталогов листа; строка документов листа со словом full
         и десятичным числом (не датой) обязана содержать путь к источнику (docs/…) — новых чисел full лист не создаёт.
order  — PORYADOK.md: раздел «Первые три» называет ровно три разные карточки листа, у каждой в таблице указано число обучений.
expect — раздел «Ожидаемый эффект на dev» каждой карточки ссылается на существующую таблицу диагностики (diag/Q<k>…csv) или содержит слова «оценка без расчёта».
rows   — число строк таблиц Q1…Q8 равно числу в строке «строк диагностики: N» отчёта OTCHET_V9_H22R4.md и в Q0_meta.csv.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
FIELDS = ("## Механизм", "## Что меняется в коде", "## Ожидаемый эффект на dev", "## Отличие от ближайшей непрошедшей ступени", "## Критерий успеха (до счёта)",
          "## Критерий остановки", "## Число обучений", "## Проверки утечек", "## Пометка о full")
NUM = re.compile(r"(?<![\d.,])\d+[,.]\d{2,}(?![\d.])")
SCRIPTS = ("diag_r4.py", "r4_lib.py", "r4_sostav.py", "r4_sloi.py", "r4_razbros.py", "r4_lin.py")
BAN_DIRS = ("plany/lgbm/vorota", "plany/lgbm/itog", "ZHURNAL", "H22KF", "H1F", "plany/lgbm/t19", "plany/lgbm/srav", "gl3v_lgbm/h22f", "gl3v_lgbm/h22g",
            "gl3v_lgbm/h22k", "gl3v_lgbm/h1f", "div_sverka", "T4K1", "t4k1")
FIRST = 22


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
    ok = miss == 0 and len(cs) >= 5
    print(f"cards: {'OK' if ok else 'ОТКАЗ'}, карточек {len(cs)}, полей не хватает {miss}")
    return 0 if ok else 1


def nofull() -> int:
    bad = []
    rf = (HERE / "READ_FILES_R4.csv").read_text(encoding="utf-8")
    for w in ("full", "fwd", "OTL", "PROTOKOL_OTLOZH") + BAN_DIRS:
        if w in rf:
            bad.append(f"READ_FILES_R4.csv: {w}")
    for sc in SCRIPTS:
        for m in re.findall(r"[\w./\-{}]+\.(?:parquet|csv)", (HERE / sc).read_text(encoding="utf-8")):
            if re.search(r"full|fwd|OTL", m) or any(b in m for b in BAN_DIRS):
                bad.append(f"{sc}: {m}")
    for p in sorted(DOCS.glob("*.md")) + sorted(HERE.glob("*.md")):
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
        refs = re.findall(r"diag/(Q\d\w*\.csv)", s)
        if not (refs and all((HERE / r).exists() for r in refs)) and "оценка без расчёта" not in s:
            bad += 1
            print("нет основания:", p.name)
    ok = bad == 0 and len(cs) >= 5
    print(f"expect: {'OK' if ok else 'ОТКАЗ'}, карточек {len(cs)}, без основания {bad}")
    return 0 if ok else 1


def rows() -> int:
    n = sum(len(pd.read_csv(p)) for p in sorted(HERE.glob("Q[1-8]_*.csv")))
    meta = int(pd.read_csv(HERE / "Q0_meta.csv")["строк_гипотез"].iloc[0])
    m = re.search(r"строк диагностики:\s*(\d+)", (DOCS / "OTCHET_V9_H22R4.md").read_text(encoding="utf-8"))
    rep = int(m.group(1)) if m else -1
    ok = n == meta == rep
    print(f"rows: {'OK' if ok else 'ОТКАЗ'}, строк гипотез {n} (Q-таблицы), в Q0_meta {meta}, в отчёте {rep}")
    return 0 if ok else 1


if __name__ == "__main__":
    f = {"cards": chk_cards, "nofull": nofull, "order": order, "expect": expect, "rows": rows}.get(sys.argv[1] if len(sys.argv) == 2 else "")
    if f is None:
        print("использование: check_r4.py cards | nofull | order | expect | rows")
        sys.exit(2)
    sys.exit(f())
