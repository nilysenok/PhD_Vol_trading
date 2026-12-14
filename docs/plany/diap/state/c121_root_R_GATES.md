# C121. Первичный этап
G1 PASS. 253e4c62b, проверены git 144/23 и два полных proof.
G2 CHECK две роли по 12, 4 CSV и хэши каждого результата.
G3 CHECK compare, EXPECT 20/340, веса, сигналы, отказы и книги.
G4 CHECK все первичные пороги, отказ исключает V и соседей.

G2 PASS. 24 разные попытки, START и SUCCESS совпали с идентификаторами
по четырём CSV. Обе роли exit0. Все SHA из evidence повторно проверены.
G3 PASS. Команда
python3 docs/plany/diap/krugi/c121_reproduce.py compare --author data/run/diap_c121_author_01 --independent data/run/diap_c121_independent_01
exit0, 20 книг и 340 массивов позиций, расхождение метрик 7.105427357601002e-15.
G4 PASS проверки решения. Сверены пять условий для каждого из шести.
Ни один не допущен. Учёт c064190b9. Отчёт и доказательства
krugi/c121_report.md, krugi/c121_evidence.json, state/c121_compare_01.json.
