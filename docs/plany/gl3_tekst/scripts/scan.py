"""Поиск печатных значений ячеек (135 + вне 135) в прозе docx. Только чтение.
Запуск: python3 -I scan.py <par.tsv> <SPISOK.csv> <каталог TAB> <выход hits.tsv>
Формы числа: 3 знака с запятой и точкой, 2 знака (округление и отсечение), проценты."""
import csv
import re
import sys
from decimal import Decimal, ROUND_HALF_UP, ROUND_DOWN

par, spisok, tab, out = sys.argv[1:5]
cells = {}  # число (канон. с запятой) -> [ячейки]


def add(num, label):
    cells.setdefault(num, [])
    if label not in cells[num]:
        cells[num].append(label)


keys135 = set()
for r in csv.DictReader(open(spisok, encoding="utf-8")):
    keys135.add((r["таблица"], r["ключ_строки"], r["столбец_таблицы"]))
    if r["служебное_поле"] == "1":
        continue
    v = r["число_в_docx(оригинал)"].strip()
    if v:
        add(v, "135|%s|%s|%s" % (r["таблица"], r["ключ_строки"], r["столбец_таблицы"]))
for t in ("3.1", "3.2", "3.3", "3.4", "3.5", "3.9"):
    for r in csv.DictReader(open("%s/TAB_ITOG_%s.csv" % (tab, t), encoding="utf-8")):
        if r["строка"].startswith("2026"):
            continue
        o = r["оригинал"].strip()
        if not o or (t, r["строка"], r["столбец"]) in keys135:
            continue
        add(o, "вне135|%s|%s|%s" % (t, r["строка"], r["столбец"]))

forms = {}  # форма -> (канон, вид)
for num in cells:
    m = re.fullmatch(r"(\d+),(\d+)", num)
    if m:
        d = Decimal(num.replace(",", "."))
        f3 = num
        f2a = str(d.quantize(Decimal("0.01"), ROUND_HALF_UP)).replace(".", ",")
        f2b = str(d.quantize(Decimal("0.01"), ROUND_DOWN)).replace(".", ",")
        for f, kind in ((f3, "3зн"), (f2a, "2зн"), (f2b, "2зн-отсеч")):
            for g in (f, f.replace(",", ".")):
                forms.setdefault(g, []).append((num, kind))
    else:
        p = re.sub(r"[^\d]", "", num)
        if p:
            forms.setdefault(p + "%", []).append((num, "%"))

NUM = re.compile(r"(?<![\d,.])\d+(?:[,.]\d+)?(?:\s?%)?")
rows = []
for line in open(par, encoding="utf-8"):
    pid, st, text = line.rstrip("\n").split("\t", 2)
    if not pid.startswith("P"):
        continue
    n = int(pid[1:])
    for m in NUM.finditer(text):
        g = m.group(0).replace(" ", "").replace(" ", "")
        if g.endswith("%"):
            key = g.replace(",", ".")
            key = key if key in forms else None
        else:
            key = g if g in forms else None
        if key is None:
            continue
        for num, kind in forms[key]:
            a, b = max(0, m.start() - 60), min(len(text), m.end() + 60)
            rows.append((pid, "гл3" if 574 <= n <= 649 else "вне", m.group(0), kind, num,
                         "; ".join(cells[num]), text[a:b]))
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["абзац", "зона", "найдено", "вид", "печатное", "ячейки", "контекст"])
    w.writerows(rows)
print("чисел-ключей", len(cells), "форм", len(forms), "попаданий", len(rows),
      "в гл3", sum(1 for r in rows if r[1] == "гл3"), "вне", sum(1 for r in rows if r[1] == "вне"))
