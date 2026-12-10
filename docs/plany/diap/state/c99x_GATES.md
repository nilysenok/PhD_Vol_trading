# GATES C99x
G1 Предзапись до счёта. CHECK: git log -1 -- kartochki/C99x.md
EXPECT: коммит до запуска; EVIDENCE: 6c119982c, первый запуск после commit exit0
G2 Разработка. CHECK: c99x_reproduce.py --out /tmp/c99
EXPECT: последний бар <=2021-12-30; EVIDENCE: result.json 2021-12-30 18:40:00, assert OK
G3 Воспроизведение. CHECK: повтор команды и сравнение JSON
EXPECT: числа идентичны; EVIDENCE: c99x_verdict PASS до8.88e-16, родитель повторил exit0; JSON cmp идентичен
G4 Учёт попыток. CHECK: csv.DictReader prosmotry_c99x_*.csv
EXPECT: 3 новых конфигурации на стратегию; EVIDENCE: CSV 4 строки, 3 конфигурации + 1 контроль; assert OK
