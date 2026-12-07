# Гейты листа В36-PRIL (написаны до работы, 07.12.2026 22:41 по `date`; EVIDENCE — 22:49)

Рабочая копия: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`. Обучений нет, чтений позже 03.02.2026 нет.

G1. Пакет `lgbm_nhpr` пишет таблицы и проверяет числа.
- CHECK: `python3 -m models_v2.gl3v.lgbm_nhpr --write && python3 -m models_v2.gl3v.lgbm_nhpr --check`
- EXPECT: код 0; числа равны записанным до шести знаков; файлы равны пересчёту
- EVIDENCE: «записано: …/prilozhenie»; «ок: числа равны записанным (шесть знаков); файлы равны пересчёту»; rc=0

G2. `PO_GODAM` (.md и .csv): годы 2017–2025 и строка 2026, чтения А и Б.
- CHECK: `pytest tests/test_gl3v_lgbm_nhpr.py -k "files_on_disk or reading_b"`
- EXPECT: passed
- EVIDENCE: 12 passed (весь файл тестов); файлы на диске равны пересчёту

G3. `PO_BUMAGAM`: 17 бумаг, оба периода, оба чтения, тест 2019.
- CHECK: `pytest tests/test_gl3v_lgbm_nhpr.py -k sum_over_tickers`
- EXPECT: сумма по бумагам / 17 = М17 (16 таблиц full и 6 теста 2019); passed
- EVIDENCE: passed

G4. `DVA_PERIODA_DVA_CHTENIYA`: столбец 2017–2025, чтение А, равен записанным; строка 2026 не попадает в него.
- CHECK: `pytest tests/test_gl3v_lgbm_nhpr.py -k "dva or 2026"`
- EXPECT: passed; мутант «2026 в столбце 2017–2025» ловится
- EVIDENCE: passed (`test_dva_numbers_equal_recorded`, `test_2026_not_in_2017_2025_column`, `test_mutant_2026_in_old_column_is_caught`)

G5. `POPYTKI` из первичных файлов; счёт сверен с ожиданием дирижёра.
- CHECK: `pytest tests/test_gl3v_lgbm_nhpr.py -k "popytki or skipped or steps"`
- EXPECT: счётчик = числу первичных записей; мутант «пропущена запись» ловится; расхождения — первой строкой отчёта
- EVIDENCE: passed; full 14 (блок 4, справочное 1), тест 2019 — 8, ступеней 81 — сходится; уточнения — в отчёте

G6. `README.md` каталога: файлы, определения, статус, хэши входов.
- CHECK: `pytest tests/test_gl3v_lgbm_nhpr.py -k files_on_disk`
- EXPECT: passed
- EVIDENCE: passed

G7. Таблицы `.md` не шире 60 знаков; файлы кода ≤ 200 строк; функции ≤ 40.
- CHECK: `pytest -k table_width`; `wc -l models_v2/gl3v/lgbm_nhpr/*.py`
- EXPECT: passed; наибольший файл ≤ 200
- EVIDENCE: passed; наибольший `popytki.py` 146 строк; функций > 40 строк нет

G8. Существующие пакеты не изменены, суммы пакета рядов прежние.
- CHECK: `git status --short`; `shasum -a 256 -c SHA256SUMS.txt` в `data/regen/gl3v_lgbm/nh/ryady`
- EXPECT: мои изменения — только в пути владения; ошибок сумм 0
- EVIDENCE: новые пути — `lgbm_nhpr/`, `tests/test_gl3v_lgbm_nhpr.py`, `nh/prilozhenie/`; строк не «OK»: 0 (64 из 64 OK)

G9. Тесты соседних пакетов зелёные.
- CHECK: `pytest tests/test_gl3v_lgbm_nhpr.py tests/test_gl3v_lgbm_nhsr.py tests/test_gl3v_lgbm_nhc.py`
- EXPECT: passed
- EVIDENCE: 43 passed
