# GATES — таблицы главы 3, строки HAR-J версии K11.Jl15

Рабочий каталог: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj` (ветка `gl3-v-harj`, база `6f002e5b5`, не коммитилось). Статус: разработка, после аудита. Закрыто 14 из 14 (G11–G14 добавлены правкой 04.12); ABANDON нет. Ручной гейт один (G1, смысл формата).

## G1. Формат таблиц 3.1, 3.2, 3.3, 3.5, 3.6, 3.8 и определения метрик найдены (ручной по смыслу + команда на источник)
CHECK: `grep -n "^## 11.2\|^## 11.6\|^## 11.8" docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md`
EXPECT: три строки разделов с форматом таблиц 3.2, 3.6, 3.8 (остальные — строки 844-848, 892-896, 926-934 того же файла)
EVIDENCE: `856:## 11.2. Таблица 3.2 …`, `948:## 11.6. Таблица 3.6 …`, `996:## 11.8. Таблица 3.8 — QLIKE, RMSE и MAE`; определения: `tab3/metr.py:45-54`, `TAB/MET_SPEC.md:16-19`, `common/evalq.py:24-27`; перечень — `GLAVA3.md`, раздел 1. Закрыт.

## G2. Пересборка равна файлам, `--check` ничего не пишет
CHECK: `OMP_NUM_THREADS=2 python3 -m models_v2.gl3v.harj_gl3.g3_komanda --check; echo rc=$?`
EXPECT: `check: ок`, rc=0
EVIDENCE: `check: ок` / `rc=0`. Неизвестный флаг: `--bogus` → `использование: …`, rc=2. Закрыт.

## G3. Контрольные числа задания
CHECK: `head -1 docs/plany/harj/GLAVA3/GLAVA3.md`
EXPECT: М17 full 0.488425 / 0.725221 / 0.882000; тест 2019 0.300500 / 0.406838 / 0.464379
EVIDENCE: «М17 full 0.488425 / 0.725221 / 0.882000, тест 2019 0.300500 / 0.406838 / 0.464379 (контроль задания совпал)». Закрыт.

## G4. Годовые числа 2017–2025 равны `ITOG2/GODA.csv`
CHECK: `python3 -m pytest tests/test_gl3v_harj_gl3_vyhody.py -q -k "table_32"`
EXPECT: passed (независимый numpy-пересчёт и сверка с GODA.csv, rel 1e-12); при сборке `check_goda` — 63 ячейки, расхождение < 1e-12
EVIDENCE: `1 passed`; в `GLAVA3.md`: «63 ячеек, наибольшее расхождение 4.4e-16». Закрыт.

## G5. Строка 2026: якорь по правилу движка, данные до 03.02.2026, строки не входят в средние
CHECK: `grep -n "^\(1\|5\|22\),январь" docs/plany/harj/GLAVA3/T3_2.csv | cut -c1-120` и `pytest tests/test_gl3v_harj_gl3_vyhody.py -q -k "row_2026"`
EXPECT: строки 17·(27 − h) = 442 / 374 / 85; обучение якоря: дата ≤ 2024-12-31, цель ≤ 2025-12-31
EVIDENCE: `h1: 442 строк, М17 0.595456`; `h5: 374, 0.587184`; `h22: 85, 0.711525`; `1 passed`; якорь: последняя дата обучающей пары 2024-12-30, последняя цель 2025-02-04, ≥ 1375 пар на бумагу. Закрыт.

## G6. Жёсткий отказ при дате > 03.02.2026 и тест на него
CHECK: `python3 -m pytest tests/test_gl3v_harj_gl3_ohrana.py -q -k "limit or read_panel or refuses"`
EXPECT: passed; 03.02.2026 проходит, 04.02.2026 и 02.03.2026 — `HeldOutError`; панель, у которой фильтр чтения не сработал, отвергается; якорь отказывает на панели позже границы
EVIDENCE: `3 passed, 3 deselected`. Последняя дата панели: 2026-02-03 (метаданные parquet и `GLAVA3.md`). Закрыт.

## G7. Тест 2019 — отдельный прогон, не срез общего ряда
CHECK: `pytest tests/test_gl3v_harj_gl3_vyhody.py -q -k "test2019"` и `pytest tests/test_gl3v_harj_gl3_metriki.py -q -k "test2019"`
EXPECT: passed; отдельный 0.300500 ≠ срез общего 0.300424 (h1), метка `anchor == 'test2019'` обязательна
EVIDENCE: `1 passed` и `1 passed`. Закрыт.

## G8. Известный ответ на синтетике: QLIKE, RMSE, MAE, два усреднения
CHECK: `python3 -m pytest tests/test_gl3v_harj_gl3_metriki.py -q`
EXPECT: 8 passed
EVIDENCE: `8 passed in 0.78s`. Закрыт.

## G9. Мутанты ловятся (подмена кода, затем возврат к исходному)
CHECK: подмены по одной в `g3_metriki.py`/`g3_konst.py`/`g3_god2026.py`, затем `pytest` двух файлов
EXPECT: тест падает на каждом мутанте
EVIDENCE: год по дате цели — `test_year_by_forecast_date_not_target_date` упал; среднее с 2026 — `test_2026_row_not_in_nine_mean` упал; граница 02.03.2026 — `test_assert_limit_boundary`, `test_read_panel_filter_…` упали; якорь на 2025 — `test_anchor_mutant_learns_on_2025_is_caught` упал; тест 2019 без метки — `test_test2019_only_separate_run` упал; RMSE без корня — `test_rmse_mae_known_answer_and_mutants` упал. После возврата: `diff -r` с копией — совпало. Закрыт.

## G10. Размер и время
CHECK: `wc -l models_v2/gl3v/harj_gl3/*.py tests/test_gl3v_harj_gl3_*.py`; `pytest tests/test_gl3v_harj_gl3_*.py -q --durations=3`
EXPECT: файлы ≤ 500 строк; каждый тестовый файл ≤ 50 с
EVIDENCE (обновлено 04.12): максимум 141 строка в пакете, 164 в тестах; `32 passed` на четыре файла (metriki 8, ohrana 6, vyhody 9 — 53 с из-за пересборки, obshie 9). Закрыт.

## G11. Таблица 3.8 — основная строка на общих ключах семи моделей, собственные ключи справочно
CHECK: `grep -n "строк (общие\|^| QLIKE (М17 full)\|^| RMSE × 10⁴ \|^| MAE × 10⁴ \|QLIKE D1\|без 2022\|доля 2022\|строк, собственные" docs/plany/harj/GLAVA3/GLAVA3.md`; `pytest tests/test_gl3v_harj_gl3_obshie.py tests/test_gl3v_harj_gl3_vyhody.py -q -k "t38 or table_38"`
EXPECT: n = 39236 на всех h; QLIKE 0.4892 / 0.7273 / 0.8843; RMSE 56.58 / 57.94 / 58.00; MAE 4.158 / 4.699 / 5.030 (проверяющий); собственные 39488 справочно; мутант «собственные ключи» падает
EVIDENCE: n 39236 / 39236 / 39236; QLIKE 0.4892 / 0.7273 / 0.8843; RMSE 56.5758 / 57.9431 / 58.0003; MAE 4.1581 / 4.6991 / 5.0299; D1 на общих 0.4901 / 0.7483 / 0.9128; собственные ключи 39488, 252 лишние строки — все 2017 года; доля 2022 в сумме квадратов 97.59 / 97.58 / 97.39 %; RMSE без 2022 9.27 / 9.51 / 9.89. Тесты `4 passed`; мутант (X считается на собственных ключах) уронил `test_t38_common_keys_known_answer_and_own_key_mutant`, возврат — зелёный. Закрыт. Расхождение с числами проверяющего: RMSE без 2022, h22: 9.89 против 9.91 — не подгонялось.

## G12. Таблица 3.2 — оригинал, текущее, изменение к оригиналу и к предыдущей версии, вклад года
CHECK: `pytest tests/test_gl3v_harj_gl3_obshie.py -q -k "contrib or t32 or orig_year or prev_version"`; `head -5 docs/plany/harj/GLAVA3/T3_2.csv | tail -2 | cut -c1-400`
EXPECT: passed; сумма вкладов лет = М17 full, доли = 100 %, сумма вкладов в отклонение = М17 full − цель; оригинал по годам равен столбцу «оригинал» tab3; мутант «вклад не суммируется» падает
EVIDENCE: `5 passed`; мутант (вес года без числа строк бумаги) уронил три теста, возврат — зелёный. Предыдущая версия — HAR-J блока tab3 (`TAB_ITOG_3.2.csv`, «исправленный»: UPR11.HJ1.R9 / UPR11.HJ5.S1 / UPR8.HJ22.N1, М17 на собственных ключах версии). Оригинал по годам — `docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md:858-870`. Закрыт.

## G13. Строка января–февраля 2026: число замен и число строк; оговорка про 2019
CHECK: `grep -n "^\(1\|5\|22\),январь" docs/plany/harj/GLAVA3/T3_2.csv | awk -F, '{print $1, $5, $(NF-1)}'`; `pytest tests/test_gl3v_harj_gl3_obshie.py -q -k "row_2026"`; `grep -n "Строка 2019" docs/plany/harj/GLAVA3/GLAVA3.md | cut -c1-400`
EXPECT: замен 9 / 0 / 1, строк 442 / 374 / 85; в тексте обе оценки 2019: срез 0.3004 / 0.4062 / 0.4610 и отдельный прогон 0.3005 / 0.4068 / 0.4644, оригинал 0.305 / 0.424 / 0.467
EVIDENCE: `GLAVA3.md`: «замен фильтром движка среди них: h1 9, h5 0, h22 1»; строки 442 / 374 / 85; абзац «Строка 2019» с тремя тройками чисел; `1 passed`. Закрыт.

## G14. `--check` ок и не пишет; охрана даты сохранена
CHECK: `python3 -m models_v2.gl3v.harj_gl3.g3_komanda --check; echo rc=$?` и `pytest tests/test_gl3v_harj_gl3_ohrana.py -q`
EXPECT: `check: ок`, rc=0, mtime файлов не меняется (`test_check_passes_and_writes_nothing`); отказ при дате > 03.02.2026 работает
EVIDENCE: `check: ок`, rc=0; `6 passed`; `--bogus` → rc=2. Закрыт.
