# C124. Первичный этап
G1 PASS. 3685bd49d, проверены git 162/25 и два полных proof.
G2 CHECK две роли по 18, 4 CSV и хэши каждого результата.
G3 CHECK compare, EXPECT 24/408, веса, сигналы, отказы и книги.
G4 CHECK все первичные пороги, отказ исключает V и соседей.

G2 PASS учёта. 36 разных attempt_id, обе последовательности
START→SUCCESS по 18. По 9 строк без заголовка в четырёх CSV.
Проверены идентификаторы run, attempt и provenance, имена,
порядок и хэши каждого из 36 manifest. Оба процесса exit0.
Суммы R 9403 и 11023 в saved_counts_124_R.md.

G3 PASS. Команда c124_reproduce.py compare --author
data/run/diap_c124_author_01 --independent data/run/diap_c124_independent_01.
По 448 таблиц на сторону. REF118 два PASS. Максимум по метрикам
1,4210854715202004e−14. state/c124_compare_01.json.
G4 PASS проверки пяти условий и §5. S5-1 и S5-2 прошли пять,
по дополнительным запретам ни один не допущен. krugi/c124_report.md.
