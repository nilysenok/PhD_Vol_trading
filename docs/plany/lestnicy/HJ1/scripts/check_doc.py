"""Структурная проверка LESTNICA.md (только чтение самого документа).

Запуск: python3 -I docs/plany/lestnicy/HJ1/scripts/check_doc.py [путь к LESTNICA.md]
Проверяет таблицу 1.3: порядок по мере (компонент, параметров, окно), оценки = параметров x 3 / x 5, скачок и переоценка у каждой ступени.
"""
import re
import sys
from pathlib import Path

p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "LESTNICA.md"
text = p.read_text(encoding="utf-8")
sec = text.split("### 1.3. Ступени", 1)[1].split("### 1.4", 1)[0]
rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in sec.splitlines() if re.match(r"\| (S\d\d|верх) ", ln)]
bad = []
prev = None
for r in rows:
    name, ident, spec, comp, par, est, win, jump, reest = r[:9]
    if name == "верх":
        continue
    c, k = int(comp), int(re.match(r"\d+", par).group())
    w = int(win) if win.isdigit() else 10**6  # EWMA: окно не определено — после конечных
    key = (c, k, w)
    if prev and key < prev:
        bad.append(f"{name}: порядок нарушен {prev} -> {key}")
    prev = key
    if est.split(" / ")[0] != str(k * 3) or est.split(" / ")[1] != str(k * 5):
        bad.append(f"{name}: оценки {est} != {k*3} / {k*5}")
    if jump != "да" or reest != "да":
        bad.append(f"{name}: скачок/переоценка нарушены")
    if "γJ" not in spec:
        bad.append(f"{name}: нет γJ в спецификации")
print(f"ступеней в таблице 1.3: {len(rows) - 1} + верх; нарушений: {len(bad)}")
for b in bad:
    print(" ", b)
sys.exit(1 if bad else 0)
