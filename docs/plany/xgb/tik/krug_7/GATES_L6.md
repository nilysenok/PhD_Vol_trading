# GATES — лист Л6 круга 7 (Т20в: строки остальных бумаг), исполнитель Л6, 05.12.2026

Все CHECK — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, `OMP_NUM_THREADS=1`. Числа full и 2019 нигде не печатаются и не смотрятся; только dev (дата цели не позже 31.12.2021).

## G1 — тесты листа зелёные (известный ответ, ключ кэша, сдвиг входа, мутации)
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbtik_st20_*.py
EXPECT: все passed, 0 failed
EVIDENCE: 20 passed (19:3x, код 0)

## G2 — мутация «строки чужой бумаги из будущего попадают в обучение» поймана тестом (мутант в копии пакета)
CHECK: тест `test_mutant_foreign_future_rows_in_training_is_caught` в G1 (применяет мутацию, падение мутанта и есть проход)
EXPECT: passed
EVIDENCE: passed в составе «20 passed»; мутант: настройка берёт строки итоговой модели (маска final вместо tune) — кривая начинает зависеть от чужих строк валидационного года, тест это фиксирует. Второй мутант (перепутанные веса `1.0 ↔ ω`) — `test_mutant_swapped_weights_is_caught`, passed

## G3 — известный ответ: при одной бумаге Т20в совпадает с st14 побитно (кривая и прогноз), при ω = 1 и ω = 0,1
CHECK: тесты `test_single_ticker_*` в G1
EXPECT: passed
EVIDENCE: 4 теста (tune и final × ω = 1 / 0,1) passed — кривая QLIKE, n, ŷ, s²-обуч, s²-вал, остатки совпали с `st14_cell.tune_cell` / `final_cell` побитно; `test_setup_all_equals_st14_setup` passed

## G4 — после тестов листа общий реестр форм и ступеней не изменён (st2_setka, st3_t2p зелёные одним прогоном с моими тестами)
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbtik_st20_*.py tests/test_gl3v_xgbtik_st2_setka.py tests/test_gl3v_xgbtik_st3_t2p.py
EXPECT: все passed
EVIDENCE: 39 passed. Полный прогон всех `tests/test_gl3v_xgbtik_*.py`: 1057 passed, 3 failed — st14_reestr (обёртка st22 ещё без `st22_register_all`, Л8), st19_stages и st21_stages (число входов 5 вместо 14: реестр `P14` потерян более ранним чужим тестом); тесты st20, st2_setka, st3_t2p — зелёные

## G5 — ячейки T20v100_5 готовы (17 бумаг × h5, h22 × якоря 2017–2025 = 306)
CHECK: python3 -m models_v2.gl3v.xgbtik.st20_run --proverka T20v100_5
EXPECT: готово 306 из 306
EVIDENCE: «T20v100_5: готово 306 из 306»

## G6 — ячейки T12_20v100 готовы (306, с остатками валидации)
CHECK: python3 -m models_v2.gl3v.xgbtik.st20_run --proverka T12_20v100
EXPECT: готово 306 из 306
EVIDENCE: «T12_20v100: готово 306 из 306»

## G7 — dev-оценка ω = 1 записана в OCENKA_dev_L6.csv
CHECK: python3 -m models_v2.gl3v.xgbtik.st20_ocenka --stupen T20v100_5,T12_20v100
EXPECT: 44 строки (2 ступени × 2 горизонта × 11 форм)
EVIDENCE: «окно dev: записано 44 строк» (19:19, до счёта ω = 0,1)

## G8 — ячейки T20v10_5 готовы (306)
CHECK: python3 -m models_v2.gl3v.xgbtik.st20_run --proverka T20v10_5
EXPECT: готово 306 из 306
EVIDENCE: «T20v10_5: готово 306 из 306»

## G9 — ячейки T12_20v10 готовы (306)
CHECK: python3 -m models_v2.gl3v.xgbtik.st20_run --proverka T12_20v10
EXPECT: готово 306 из 306
EVIDENCE: «T12_20v10: готово 306 из 306»

## G10 — dev-оценка всех четырёх ступеней записана
CHECK: python3 -m models_v2.gl3v.xgbtik.st20_ocenka
EXPECT: 88 строк (4 ступени × 2 горизонта × 11 форм)
EVIDENCE: «окно dev: записано 88 строк»; `wc -l` файла — 89 (с заголовком)

## G11 — повторный запуск расчёта ничего не считает (ключи кэша стабильны)
CHECK: python3 -m models_v2.gl3v.xgbtik.st20_run --cep w100,w10 (после готовности всех)
EXPECT: «к счёту 0» во всех партиях
EVIDENCE: восемь партий, во всех «к счёту 0, источник не готов 0»

## G12 — существующие файлы пакета и тесты не изменены Л6; добавлены только файлы во владении
CHECK: git status --short (отслеживаемые изменённые файлы)
EXPECT: среди изменённых нет файлов, которые правил Л6
EVIDENCE: изменены (не Л6, чужие листы): tabl_cfg.py, tabl_md.py, TABL_GIPERPARAMETRY_TIK.md, test_..._st16_cell.py, test_..._st18_stages.py; Л6 добавил только st20_*.py, test_..._st20_*.py, GATES_L6/ZHURNAL_L6/OCENKA_dev_L6

## G13 — запись в ZHURNAL_L6.md: что сделано, команды, выбор числа деревьев по якорям dev, отступления
CHECK: РУЧНОЙ — содержимое журнала нельзя проверить командой полностью; `test -s docs/plany/xgb/tik/krug_7/ZHURNAL_L6.md`
EXPECT: файл непустой, разделы заполнены
EVIDENCE: файл записан (разделы: что сделано, команды, выбор n по якорям, таблица dev, отступления)

## ABANDON
нет

## Реестр
закрыто 13 из 13; ABANDON: 0; pending: 0
