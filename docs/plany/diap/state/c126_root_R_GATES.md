# C126. Первичный этап
G1 PASS. fb9955c81, проверены git 160/30 и два полных proof.
G2 CHECK две роли по 26, 4 CSV и хэши каждого результата.
G3 CHECK compare, EXPECT 32/544, веса, сигналы, отказы и книги.
G4 CHECK все первичные пороги, отказ исключает V и соседей.

G2 PASS. 2add729c9, 52 уникальных START/SUCCESS, четыре CSV.
G3 PASS. Все 32/544, по 592 таблицы, REF118 на каждой стороне,
метрики Δ5,68e−14. Общие границы в krugi/c126_report.md.
G4 PASS проверка. Первичный допуск 2/6, полный 0/6, соседи закрыты.
CHECK python3 -B docs/plany/diap/krugi/analiz126_verify.py
