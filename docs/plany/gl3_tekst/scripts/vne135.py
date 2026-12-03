"""Ячейки таблиц 3.1-3.5 и 3.9 (HEAD), где напечатанное (оригинал) != итоговое при округлении до 3 знаков,
и которых нет в списке 135 (SPISOK.csv, в_135 = 1). Только чтение csv из docs/.
Запуск из корня копии: python3 -I docs/plany/gl3_tekst/scripts/vne135.py
Правило значения: итоговый; если пуст - исправленный; если пуст - воспроизведённый. Ячейки без числа в оригинале и
процентные/текстовые (оригинал не число) пропускаются и считаются отдельно."""
import csv
import re

T = "docs/otchety/gl3v/TAB/TAB_ITOG_%s.csv"
S = "docs/plany/gl3_tekst/SPISOK.csv"
in135 = set()
for r in csv.DictReader(open(S, encoding="utf-8")):
    if r["в_135"] == "1":
        in135.add((r["таблица"], r["ключ_строки"], r["столбец_таблицы"]))
NUM = re.compile(r"^[+\-−]?\d+(,\d+)?$")
out, nprinted, same = [], 0, 0
for t in ("3.1", "3.2", "3.3", "3.4", "3.5", "3.9"):
    for r in csv.DictReader(open(T % t, encoding="utf-8")):
        o = r["оригинал"].strip()
        if not NUM.match(o):
            continue
        nprinted += 1
        v = r["итоговый"] or r["исправленный"] or r["воспроизведённый"]
        try:
            val = round(float(v), 3)
        except ValueError:
            continue
        printed = round(float(o.replace(",", ".").replace("−", "-")), 3)
        if abs(val - printed) < 5e-4 + 1e-12 and ("%.3f" % val) == ("%.3f" % printed):
            same += 1
            continue
        key = (t, r["строка"], r["столбец"])
        out.append((key in in135, t, r["строка"], r["столбец"], o, v))
print("с печатным числом:", nprinted, "совпало при округлении:", same, "отличается:", len(out))
vne = [x for x in out if not x[0]]
for t in ("3.1", "3.2", "3.3", "3.4", "3.5", "3.9"):
    print(t, "вне 135:", sum(1 for x in vne if x[1] == t), "в 135:", sum(1 for x in out if x[0] and x[1] == t))
print("вне 135, всего:", len(vne), "(без 3.9:", sum(1 for x in vne if x[1] != "3.9"), ")")
for x in vne:
    print("|".join(map(str, x[1:])))
