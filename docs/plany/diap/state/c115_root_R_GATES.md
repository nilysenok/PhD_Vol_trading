# C115. Первичный этап
G1 CHECK до допуска. PASS 6fa3a71b6 150/17 git и оба proof 94 PASS.
G2 CHECK две роли по 8, 4 CSV и хэши каждого результата.
G3 CHECK compare, EXPECT 14/238, вечерние решения, отмены и книги.
G4 CHECK все первичные пороги, отказ исключает V и соседей.

G2 PASS. 16 разных попыток, START и SUCCESS совпали с идентификаторами
по четырём CSV. Обе роли exit0. Все SHA из evidence повторно проверены.
G3 PASS. Команда
python3 docs/plany/diap/krugi/c115_reproduce.py compare --author data/run/diap_c115_author_01 --independent data/run/diap_c115_independent_01
exit0, 14 книг и 238 массивов позиций, расхождение метрик 7.105427357601002e-15.
G4 PASS проверки решения. Сверены пять условий для каждого из шести.
Ни один не допущен. Учёт 9a97d7557. Отчёт и доказательства
krugi/c115_report.md, krugi/c115_evidence.json, state/c115_compare_01.json.
