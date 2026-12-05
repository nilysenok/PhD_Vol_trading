# GATES_L7 — круг 7, лист Л7 (сверка IRAO версии T12_18gp12 и фраза о вечерней сессии), модули st21_*

Записано до первой правки кода (05.12.2026); EVIDENCE заполнены после счёта. Числа на full и 2019 не печатались и не смотрелись; печатался только dev и счётчики из json ячеек.

Определение (карточка, «Сверка IRAO новой версии»): T12_18gp12_d = T12_18gp12, пары `gl3-v-harj:docs/plany/harj/DEFEKT/PARY.csv` исключены из обучения (МНК опоры, пол, границы v0 обучающих строк, fallback, деревья настройки и итоговые, s²); отбор признаков (total_gain T6_5a) не меняется. Цепочка: T18gp12_5d (настройка, источник общей точки) → T12_18gp12_d. Три горизонта (h1, h5, h22). Формы T2c30, exp.

G1. Пустой список пар воспроизводит T18gp12_5 / T12_18gp12 побитно (известный ответ, синтетика)
- CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_st21_cell.py -q`
- EXPECT: зелёные, в т.ч. тест пустого списка (прогноз, остатки, мета без stage/seconds/excl/source)
- EVIDENCE: «10 passed» (`test_empty_list_equals_st14_bitwise_tune_and_final`) — ЗАКРЫТ

G2. Ячейка с исключением совпадает с независимым пересчётом (опора, пол, границы, деревья, s² не видят пары), строки валидации и прогноза не меняются
- CHECK: тот же файл
- EXPECT: зелёные
- EVIDENCE: те же 10 passed (`test_final_cell_with_exclusion_matches_independent_oracle`, `test_tune_cell_with_exclusion_…`, `test_validation_and_forecast_rows_unchanged_even_if_listed`) — ЗАКРЫТ

G3. Ключ кэша: список (имя и sha множества), источник, код st21 входят в ключ; смена любого — другой ключ
- CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_st21_stages.py -q`
- EXPECT: зелёные
- EVIDENCE: «8 passed» — ЗАКРЫТ

G4. Решение «копировать из базы / считать», побайтное копирование
- CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_st21_run.py -q`
- EXPECT: зелёные
- EVIDENCE: «5 passed» — ЗАКРЫТ

G5. Ячейки готовы: T18gp12_5d и T12_18gp12_d по 17 × 3 × 9 = 459 (ячейки и остатки)
- CHECK: `python3 -m models_v2.gl3v.xgbtik.st21_run --proverka-gotovo`
- EXPECT: «готово 459 из 459» у каждой ступени
- EVIDENCE: «T18gp12_5d: готово 459 из 459 (ячейки и остатки)»; «T12_18gp12_d: готово 459 из 459 (ячейки и остатки)» — ЗАКРЫТ

G6. Реальный пересчёт кодом st21 совпадает с хранимым (скопированные, пересчитанные и ячейки IRAO)
- CHECK: `python3 -m models_v2.gl3v.xgbtik.st21_run --proverka`
- EXPECT: «совпало побитно» у каждой
- EVIDENCE: 7 ячеек (AFLT h1 2019 копия; IRAO h5 2018, h22 2021, h1 2020; MTLR h5 2025 копия; AFLT h22 2017 и LSRG h22 2018) — у всех «совпало побитно» — ЗАКРЫТ

G7. Счётчики: число пересчитанных ячеек, число пар (h, якорь) со сменой общей точки — в журнале; числа full и 2019 не печатались
- CHECK: `python3 -m models_v2.gl3v.xgbtik.st21_sverka`
- EXPECT: печатает только счётчики (из json ячеек); запись в ZHURNAL_L7.md
- EVIDENCE: пересчитано 27 + 43 = 70, скопировано 848; пар (h, якорь) со сменой общей точки 1 из 27 (h22, 2017: (9, 500) → (32, 500)); запись в журнале есть — ЗАКРЫТ

G8. dev-оценка: T12_18gp12_d и T12_18gp12 × h1, h5, h22 × 11 форм
- CHECK: `python3 -m models_v2.gl3v.xgbtik.st21_ocenka`
- EXPECT: `docs/plany/xgb/tik/krug_7/OCENKA_dev_L7.csv`; у T12_18gp12 · T2c30 dev М17 = 0,2795 / 0,4036 / 0,6023 (h1/h5/h22)
- EVIDENCE: «записано 1584 строк»; T12_18gp12 · T2c30 М17 = 0.2795 / 0.4036 / 0.6023 (совпало); T12_18gp12_d · T2c30 = 0.2790 / 0.4034 / 0.5982 — ЗАКРЫТ

G9. Реестр ступеней `st21_stages.py` в виде `st14_stages.py` (register, key, code_sha, make_ctx); регистрация не оставляет следа в общих реестрах после теста
- CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_st21_stages.py -q -k reestr`
- EXPECT: зелёные
- EVIDENCE: 2 passed (`test_reestr_register_adds_names_14_inputs_and_leaves_no_trace`, `test_reestr_dicts_restored_after_fixture`); подмена `st14_cell._setup` — только внутри `patched()` — ЗАКРЫТ

G10. Фраза о вечерней сессии: строка таблицы «Состав модели» в генераторе; тест; пересборка; сверка
- CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_tabl_vecher.py -q` и `python3 -m models_v2.gl3v.xgbtik.tabl_run --write` и `--check`
- EXPECT: тест зелёный, `--check` — «совпадает (5 файлов)»
- EVIDENCE: до `--write` проектный файл без строки — `test_project_file_has_the_row_in_sostav` падал; после: 3 passed; «записано 5 файлов»; «совпадает (5 файлов): версия T12_18gp12 · T2c30»; в `tabl/` изменена одна строка (+1). Отступление: константа в `tabl_cfg.py` (сканер чисел) — ЗАКРЫТ

G11. Существующие тесты tabl, st13, st14, st15 зелёные без изменений
- CHECK: `python3 -m pytest tests/test_gl3v_xgbtik_tabl*.py tests/test_gl3v_xgbtik_st13*.py tests/test_gl3v_xgbtik_st14*.py tests/test_gl3v_xgbtik_st15*.py tests/test_gl3v_xgbtik_st21*.py -q`
- EXPECT: все зелёные (если падает побайтная сверка таблицы — доложить, тест не менять)
- EVIDENCE: до появления st22 (лист Л8): 237 passed (после фразы и константы в tabl_cfg — tabl 82 passed). Последний прогон: 238 passed, 1 failed — `test_gl3v_xgbtik_st14_reestr.py::test_newest_wrapper_registry_knows_every_stage_of_battle_popytki`: `st22_otchet` (чужой лист) без `st22_register_all`; не от моих файлов — ОТКРЫТ ПО ВНЕШНЕЙ ПРИЧИНЕ, доложено

G12. Мутации (подложены в мои файлы, пойманы тестами, возвращены)
- CHECK: ручной (запись в ZHURNAL_L7.md)
- EXPECT: не менее 5 мутаций, каждая поймана названным тестом
- EVIDENCE: 6 мутаций, все пойманы (одна — после усиления теста); таблица в ZHURNAL_L7.md — ЗАКРЫТ

G13. Числа full и 2019 не печатались и не писались
- CHECK: ручной (команды листа печатают только dev и счётчики; `st21_sverka` не читает прогнозы full)
- EXPECT: в журнале явная запись
- EVIDENCE: запись в ZHURNAL_L7.md; `st21_sverka` читает только json ячеек (`meta`), `st21_ocenka` — окно dev `st14_ocenka` — ЗАКРЫТ
