# C113. Первая волна на разработке

G1 CHECK proof и git. PASS 152/22, автор и проверяющий 41 тест каждый,
личный SHA a57199848cceca53230ce6c035682b70171751369a9fa959463f0b2f6e3d1dbd.
G2 CHECK две роли и четыре CSV, EXPECT все попытки учтены.
G3 CHECK compare, EXPECT все позиции, книги, метки, прогнозы.
G4 CHECK первичные условия, EXPECT никакого V без полного допуска.

G2 PASS. 16 разных попыток, START и SUCCESS совпали с идентификаторами
по четырём CSV. Обе роли exit0. Все SHA из evidence повторно проверены.
G3 PASS. Команда
python3 docs/plany/diap/krugi/c113_reproduce.py compare --author data/run/diap_c113_author_01 --independent data/run/diap_c113_independent_01
exit0, 14 книг и 238 массивов позиций, расхождение метрик 1.4210854715202004e-14.
G4 PASS проверки решения. Сверены пять условий для каждого из шести.
Ни один не допущен. Учёт bc0388d5a. Отчёт и доказательства
krugi/c113_report.md, krugi/c113_evidence.json, state/c113_compare_01.json.
