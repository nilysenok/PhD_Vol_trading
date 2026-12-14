# C112. Решение по первой волне

G1 CHECK git и proof обеих ролей. EXPECT 133/15 и отдельное решение до входов.
EVIDENCE PASS ac188c082, ab4afbf06. Личный proof SHA 85f71fe113e8f88480be17cdcf88a969cf12e0689e714a2000a67e746dfdd9c4.
G2 CHECK lifecycle, реестры и manifest. EXPECT полный учёт START даже при ошибке.
G3 CHECK compare, оба сохранённых архива. EXPECT 14 views, 238 массивов, деньги 2e-12.
G4 CHECK primary gates и новая сумма попыток. EXPECT только полностью прошедшие центры, V без отдельного допуска нет.

G2 PASS. Каждый из 16 START совпал с CSV и SUCCESS, 16 разных ID.
G3 PASS. Оба процесса exit0. Проверка сохранённых архивов
python3 docs/plany/diap/krugi/c112_reproduce.py compare --author data/run/diap_c112_author_01 --independent data/run/diap_c112_independent_01
exit0, 14 книг и 238 массивов, расхождение метрик 7.105427357601002e-15.
G4 PASS проверки решения. Все пять условий заново сверены для 6 ID.
Ни одного допущенного центра. Никаких дополнительных экспериментов.
Учёт 273aa53c9, отчёт и свидетельства в krugi/c112_report.md,
krugi/c112_evidence.json и state/c112_compare_01.json.
