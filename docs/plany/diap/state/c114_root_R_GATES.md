# C114. Первичный этап
G1 CHECK до допуска. PASS fcba27099 145/16 git и оба proof 87 PASS.
G2 CHECK две роли по 8, 4 CSV и хэши каждого результата.
G3 CHECK compare, EXPECT 14/238, отмены, события и книги.
G4 CHECK все первичные пороги, отказ исключает V и соседей.

G2 PASS. 16 разных попыток, START и SUCCESS совпали с идентификаторами
по четырём CSV. Обе роли exit0. Все SHA из evidence повторно проверены.
G3 исходный строгий FAIL. Отдельный postcheck PASS. Команда
python3 docs/plany/diap/krugi/postcheck114.py
exit0, 14 книг и 238 массивов позиций, расхождение метрик 2.1316282072803006e-14.
G4 PASS проверки решения. Сверены пять условий для каждого из шести.
Ни один не допущен. Учёт 1ac51df7f. Отчёт и доказательства
krugi/c114_report.md, krugi/c114_evidence.json, state/c114_compare_01.json.
