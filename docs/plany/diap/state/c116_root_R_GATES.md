# C116. Первичный этап
G1 CHECK до допуска. PASS 5ecfcdfda 152/17 git и оба proof 112 PASS.
G2 CHECK две роли по 8, 4 CSV и хэши каждого результата.
G3 CHECK compare, EXPECT 14/238, вечерние заявки, отказы и книги.
G4 CHECK все первичные пороги, отказ исключает V и соседей.

G2 PASS. 16 разных попыток, START и SUCCESS совпали с идентификаторами
по четырём CSV. Обе роли exit0. Все SHA из evidence повторно проверены.
G3 PASS. Команда
python3 docs/plany/diap/krugi/c116_reproduce.py compare --author data/run/diap_c116_author_01 --independent data/run/diap_c116_independent_01
exit0, 14 книг и 238 массивов позиций, расхождение метрик 7.105427357601002e-15.
G4 PASS проверки решения. Сверены пять условий для каждого из шести.
Ни один не допущен. Учёт eed86edcd. Отчёт и доказательства
krugi/c116_report.md, krugi/c116_evidence.json, state/c116_compare_01.json.
