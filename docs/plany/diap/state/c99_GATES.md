# GATES C99
G1 Предзапись до счёта. CHECK: git log -1 -- kartochki/C99.md
EXPECT: коммит до запуска; EVIDENCE: pending
G2 Разработка. CHECK: c99_reproduce.py --out /tmp/c99
EXPECT: последний бар <=2021-12-30; EVIDENCE: pending
G3 Воспроизведение. CHECK: повтор команды и сравнение JSON
EXPECT: числа идентичны; EVIDENCE: pending
G4 Учёт попыток. CHECK: csv.DictReader prosmotry_c99_*.csv
EXPECT: 3 новых конфигурации на стратегию; EVIDENCE: pending
