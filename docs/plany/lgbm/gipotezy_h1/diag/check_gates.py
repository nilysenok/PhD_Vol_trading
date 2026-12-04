"""В1-H1: CHECK-команды гейтов G1, G2, G4, G5, G6 (только читает). Запуск из корня копии: python3 .../check_gates.py g1|g2|g4|g5|g6"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
ROOT = HERE.parents[4]
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # только чтение (файлы вне git)
FIELDS = ("Механизм: математика", "Механизм: экономика", "Признаки и формула", "PIT-правило", "База", "Ожидаемый эффект dev",
          "Диагностическое число", "Отличие от ближайшей непрошедшей ступени", "Критерий успеха до счёта", "Порог величины",
          "Критерий остановки", "Число обучений", "Проверки утечек", "Условия")
REF = re.compile(r"`([\w./\-]+\.(?:py|md|json|parquet)):(\d+)`")
BAD_TOKENS = ("fwd", "OTL", "PROTOKOL_OTLOZH")
READERS = ("read_parquet", "read_csv", "read_text", "open(")


def _n_lines(rel: str) -> int:
    for base in (ROOT, EXT):
        p = base / rel
        if p.is_file():
            return len(p.read_text(errors="replace").splitlines()) if p.suffix != ".parquet" else 10 ** 9
    return -1


def g1() -> int:
    rows = [l for l in (DOC / "H1_DANNYE.md").read_text().splitlines() if re.match(r"\|\s*\d+\s*\|", l)]
    bad = []
    for l in rows:
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        refs = REF.findall(c[3])
        if not refs and "нет в проекте" not in c[3]:
            bad.append(f"строка {c[0]}: нет ссылки")
        for rel, ln in refs:
            n = _n_lines(rel)
            if n < int(ln):
                bad.append(f"строка {c[0]}: {rel}:{ln} — файла нет или строк меньше ({n})")
    if bad or len(rows) < 20:
        print("G1 ОТКАЗ:", bad, "строк", len(rows))
        return 1
    print(f"G1 ok: строк {len(rows)}, без ссылки 0")
    return 0


def _cards() -> list:
    return sorted(DOC.glob("H1-*.md"), key=lambda p: int(p.stem.split("-")[1]))


def g2() -> int:
    bad, cards = [], _cards()
    for p in cards:
        t = p.read_text()
        heads = re.findall(r"^## (.+)$", t, flags=re.M)
        if tuple(heads) != FIELDS:
            bad.append(f"{p.name}: заголовки полей не совпали с перечнем ({len(heads)})")
            continue
        for body in re.split(r"^## .+$", t, flags=re.M)[1:]:
            if len(body.strip()) < 20:
                bad.append(f"{p.name}: пустое поле")
        if not re.search(r"[+−-]\d+,\d+…[+−-]?\d+,\d+ %|\+\d+,\d+ % М17 dev", t.split("## Ожидаемый эффект dev")[1].split("## ")[0]):
            bad.append(f"{p.name}: ожидание не числом")
    if bad or len(cards) < 8:
        print("G2 ОТКАЗ:", bad, "карточек", len(cards))
        return 1
    print(f"G2 ok: карточек {len(cards)}, полей {len(FIELDS)} в каждой")
    return 0


def _src() -> dict:
    return {p.name: p.read_text().splitlines() for p in sorted(HERE.glob("h1_*.py"))}


def g4() -> int:
    bad = []
    for name, lines in _src().items():
        for i, l in enumerate(lines, 1):
            if "read_parquet(" in l:
                if name == "h1_feats.py":
                    if 'filters=[("begin", "<", BAR_CUT)]' not in l:
                        bad.append(f"{name}:{i} чтение баров без фильтра")
                elif "_guard(" not in l:
                    bad.append(f"{name}:{i} чтение без сторожа")
            if "data.load(" in l and '"dev"' not in l:
                bad.append(f"{name}:{i} панель не dev")
    src = "\n".join("\n".join(v) for v in _src().values())
    if '".full."' not in src or 'BAR_CUT = pd.Timestamp("2022-01-01")' not in src:
        bad.append("нет сторожа .full. или границы баров")
    import pandas as pd
    s = pd.read_csv(HERE / "sanity.csv").set_index("what")["value"]
    if s["max t+ (ггггммдд)"] > 20211231 or s["max дата бара/признака (ггггммдд)"] > 20211231:
        bad.append("даты > 2021-12-31 в sanity.csv")
    n_full = 0
    for p in sorted(DOC.glob("*.md")):
        for i, l in enumerate(p.read_text().splitlines(), 1):
            if re.search(r"\bfull\b", l) and re.search(r"\d,\d", l):
                n_full += 1
                if "копия:" not in l and "арифметика" not in l:
                    bad.append(f"{p.name}:{i} число рядом с full без пометки")
    if bad:
        print("G4 ОТКАЗ:", bad)
        return 1
    print(f"G4 ok: (а) чтений без сторожа/фильтра 0, панель только dev, max t+ {int(s['max t+ (ггггммдд)'])}; "
          f"(б) строк с числом рядом с full {n_full}, без пометки «копия:»/«арифметика» 0")
    return 0


def g5() -> int:
    t = (DOC / "PORYADOK.md").read_text()
    m3 = re.search(r"\*\*Первые три: (H1-\d+), (H1-\d+), (H1-\d+)\*\*", t)
    mn = re.search(r"\*\*Обучений всего: (\d+)\*\*", t)
    if not m3 or not mn or any(not (DOC / f"{c}.md").is_file() for c in m3.groups()):
        print("G5 ОТКАЗ: нет строки первых трёх, числа обучений или карточки")
        return 1
    print(f"G5 ok: первые три = [{', '.join(m3.groups())}], обучений всего = {mn.group(1)}")
    return 0


def g6() -> int:
    bad = []
    if not (DOC / "OTCHET_V1_H1.md").is_file():
        bad.append("нет OTCHET_V1_H1.md")
    for name, lines in _src().items():
        for i, l in enumerate(lines, 1):
            if any(k in l for k in BAD_TOKENS) and any(r in l for r in READERS):
                bad.append(f"{name}:{i} путь отложенной выборки в чтении")
    feats = "\n".join(_src()["h1_feats.py"])
    if 'pd.read_parquet(p, filters=[("begin", "<", BAR_CUT)])' not in feats or 'BAR_CUT = pd.Timestamp("2022-01-01")' not in feats:
        bad.append("нет фильтра баров < 2022-01-01 в чтении parquet")
    if bad:
        print("G6 ОТКАЗ:", bad)
        return 1
    print("G6 ok: OTCHET_V1_H1.md есть; строк с fwd/OTL/PROTOKOL_OTLOZH в вызовах чтения 0 (эти слова стоят только в стороже-отказе и в описании); "
          "бары читаются с фильтром begin < 2022-01-01")
    return 0


if __name__ == "__main__":
    f = {"g1": g1, "g2": g2, "g4": g4, "g5": g5, "g6": g6}.get(sys.argv[1] if len(sys.argv) == 2 else "")
    if f is None:
        print("usage: check_gates.py g1|g2|g4|g5|g6")
        sys.exit(2)
    sys.exit(f())
