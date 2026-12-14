# C118. Первичный этап
G1 PASS. f51724089 153/18 git и два полных proof 97 PASS.
G2 CHECK две роли по 8, 4 CSV и хэши каждого результата.
G3 CHECK compare, EXPECT 14/238, веса, сигналы, отказы и книги.
G4 CHECK все первичные пороги, отказ исключает V и соседей.

G2 PASS. 16 разных попыток, START и SUCCESS совпали с идентификаторами
по четырём CSV. Обе роли exit0. Все SHA из evidence повторно проверены.
G3 PASS. Команда
python3 docs/plany/diap/krugi/c118_reproduce.py compare --author data/run/diap_c118_author_01 --independent data/run/diap_c118_independent_01
exit0, 14 книг и 238 массивов позиций, расхождение метрик 1.1368683772161603e-13.
G4 PASS проверки решения. Сверены пять условий для каждого из шести.
Только S5-1 прошёл первично. Учёт cc410fa2a и ed066985e. Отчёт и доказательства
krugi/c118_report.md, krugi/c118_evidence.json, state/c118_compare_01.json.
