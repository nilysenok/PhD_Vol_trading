# C117. Первичный этап
G1 CHECK до допуска. PASS be1e5b267 150/18 git и оба proof 122 PASS.
G2 CHECK две роли по 8, 4 CSV и хэши каждого результата.
G3 CHECK compare, EXPECT 14/238, веса, сигналы, отказы и книги.
G4 CHECK все первичные пороги, отказ исключает V и соседей.

G2 PASS. 16 разных попыток, START и SUCCESS совпали с идентификаторами
по четырём CSV. Обе роли exit0. Все SHA из evidence повторно проверены.
G3 PASS. Команда
python3 docs/plany/diap/krugi/c117_reproduce.py compare --author data/run/diap_c117_author_01 --independent data/run/diap_c117_independent_01
exit0, 14 книг и 238 массивов позиций, расхождение метрик 7.105427357601002e-15.
G4 PASS проверки решения. Сверены пять условий для каждого из шести.
Первично прошёл только S5-3. Учёт 8c7c119a4 и 268ba3b62. Отчёт и доказательства
krugi/c117_report.md, krugi/c117_evidence.json, state/c117_compare_01.json.
