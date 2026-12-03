"""Сверка новых значений из списка мест с первичными таблицами TAB_ITOG_*.csv (поле «итоговый», HEAD-рабочая копия).
Запуск: python3 -I g3_src.py <каталог TAB> <MESTA_GL3.tsv>. Только чтение."""
import csv
import sys

tab, mesta = sys.argv[1:3]
txt = open(mesta, encoding="utf-8").read()
# (таблица, строка, столбец, ожидаемая запись в списке мест, id места)
CHK = [("3.1", "H=1", "HAR-J", "0,3025", "M01"), ("3.1", "H=5", "HAR-J", "0,4266", "M02"),
       ("3.1", "H=22", "GJR-GARCH", "0,8214", "M05"), ("3.2", "2022", "QLIKE H = 1", "0,6401", "M12"),
       ("3.2", "2022", "QLIKE H = 5", "2,3969", "M12"), ("3.2", "2020", "QLIKE H = 22", "1,0917", "M15"),
       ("3.2", "Среднее 2017-2025", "QLIKE H = 1", "0,3679", "M17"), ("3.3", "XGBoost", "H = 1", "0,2804", "M21"),
       ("3.3", "LightGBM", "H = 22", "0,4599", "M22"), ("3.4", "LSTM", "H = 1", "0,3240", "M24"),
       ("3.5", "Гибрид", "H = 5", "0,4050", "M27"), ("3.5", "Гибрид", "H = 22", "0,4578", "M27"),
       ("3.9", "H=5", "QLIKE HAR-J", "0,6357", "M04")]
bad = 0
for t, row, col, exp, mid in CHK:
    v = [r["итоговый"] for r in csv.DictReader(open("%s/TAB_ITOG_%s.csv" % (tab, t), encoding="utf-8"))
         if r["строка"] == row and r["столбец"] == col]
    got = ("%.4f" % float(v[0])).replace(".", ",") if len(v) == 1 else "нет строки"
    line = [x for x in txt.splitlines() if x.startswith(mid + "\t")]
    ok = got == exp and len(line) == 1 and exp in line[0]
    bad += not ok
    print(t, row, col, "| TAB:", got, "| в списке:", exp, mid, "| совпало" if ok else "| РАСХОЖДЕНИЕ")
print("сверено", len(CHK), "расхождений", bad)
sys.exit(1 if bad else 0)
