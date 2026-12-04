"""Проверки документов листа В1-H22 (только чтение). Запуск из корня копии:
    python3 docs/plany/lgbm/gipotezy_h22/diag/check_docs.py spec | cards | nearest | nofull

spec    — каждая строка таблицы между <!-- spec:begin --> и <!-- spec:end --> в H22_RAZBOR.md: `файл:строка` и токен (последняя ячейка в обратных кавычках);
          указанная строка файла обязана содержать токен.
cards   — у каждой карточки H22-<N>.md есть все обязательные разделы и они не пусты.
nearest — раздел «Отличие от ближайшей непрошедшей ступени» каждой карточки называет id ступени из списка непрошедших.
nofull  — скрипты диагностики не читали full / fwd / OTL (READ_FILES.csv, тексты скриптов); каждая строка документов со словом full и десятичным числом
          (не датой) содержит путь к отчёту-источнику (docs/…).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
ROOT = HERE.parents[4]
FIELDS = ("## Механизм", "## Что меняется в коде", "## Ожидаемый эффект на dev", "## Отличие от ближайшей непрошедшей ступени", "## Критерий успеха (до счёта)",
          "## Критерий остановки", "## Число обучений", "## Проверки утечек", "## Пометка о full")
FAILED = ("NR2", "SHR", "LT22", "G22", "A22", "T22", "MON", "M22", "WD", "S10", "SM", "LM", "QO", "AG", "MK", "LV", "Y1", "E22", "Q22", "ME22", "MQ22", "EQ22", "MEQ22",
          "K22", "F22", "L1", "L2", "H22-A", "H22-B", "H22-C", "H22-D", "Z1", "Z2", "КЛ1", "КЛ3")
NUM = re.compile(r"(?<![\d.,])\d+[,.]\d{2,}(?![\d.])")  # десятичное число; дата вида 31.12.2021 не подходит


def cards() -> list:
    return sorted(DOCS.glob("H22-*.md"), key=lambda p: int(re.search(r"H22-(\d+)", p.name).group(1)))


def sections(text: str) -> dict:
    out, cur = {}, None
    for ln in text.splitlines():
        if ln.startswith("## "):
            cur = ln.strip()
            out[cur] = []
        elif cur:
            out[cur].append(ln)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def spec() -> int:
    t = (DOCS / "H22_RAZBOR.md").read_text(encoding="utf-8")
    body = t.split("<!-- spec:begin -->")[1].split("<!-- spec:end -->")[0]
    n, bad = 0, []
    for ln in body.splitlines():
        if not ln.startswith("|") or set(ln) <= set("|-: "):
            continue
        ticks = re.findall(r"`([^`]+)`", ln)
        refs = [x for x in ticks if re.fullmatch(r"[\w./\-]+:\d+", x)]
        if len(refs) != 1:
            continue
        f, k = refs[0].rsplit(":", 1)
        p = ROOT / f
        lines = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
        n += 1
        if not (0 < int(k) <= len(lines)) or ticks[-1] not in lines[int(k) - 1]:
            bad.append(refs[0])
    for b in bad:
        print("не найдено:", b)
    print(f"spec: {'OK' if not bad and n >= 12 else 'ОТКАЗ'}, ссылок {n}, не найдено {len(bad)}")
    return 0 if not bad and n >= 12 else 1


def chk_cards() -> int:
    miss, cs = 0, cards()
    for p in cs:
        s = sections(p.read_text(encoding="utf-8"))
        for f in FIELDS:
            if len(s.get(f, "")) < 20:
                miss += 1
                print("нет поля:", p.name, f)
    ok = miss == 0 and len(cs) >= 6
    print(f"cards: {'OK' if ok else 'ОТКАЗ'}, карточек {len(cs)}, полей не хватает {miss}")
    return 0 if ok else 1


def nearest() -> int:
    bad, cs = 0, cards()
    for p in cs:
        s = sections(p.read_text(encoding="utf-8")).get(FIELDS[3], "")
        if not any(re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", s) for i in FAILED):
            bad += 1
            print("нет ступени:", p.name)
    ok = bad == 0 and len(cs) >= 6
    print(f"nearest: {'OK' if ok else 'ОТКАЗ'}, карточек {len(cs)}, без ступени {bad}")
    return 0 if ok else 1


def nofull() -> int:
    bad = []
    rf = (HERE / "READ_FILES.csv").read_text(encoding="utf-8")
    for w in ("full", "fwd", "OTL", "PROTOKOL_OTLOZH"):
        if w in rf:
            bad.append(f"READ_FILES.csv: {w}")
    for sc in ("diag_h22.py", "diag_dop.py", "diag_ryady.py"):
        for m in re.findall(r"[\w./\-{}]+\.parquet", (HERE / sc).read_text(encoding="utf-8")):
            if re.search(r"full|fwd|OTL", m):
                bad.append(f"{sc}: {m}")
    for p in sorted(DOCS.glob("*.md")):
        for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"(?<![\w])full(?![\w])", ln) and NUM.search(ln) and "docs/" not in ln:
                bad.append(f"{p.name}:{i}")
    for b in bad:
        print("нарушение:", b)
    print("nofull: OK" if not bad else f"nofull: ОТКАЗ ({len(bad)})")
    return 0 if not bad else 1


if __name__ == "__main__":
    f = {"spec": spec, "cards": chk_cards, "nearest": nearest, "nofull": nofull}.get(sys.argv[1] if len(sys.argv) == 2 else "")
    if f is None:
        print("использование: check_docs.py spec | cards | nearest | nofull")
        sys.exit(2)
    sys.exit(f())
