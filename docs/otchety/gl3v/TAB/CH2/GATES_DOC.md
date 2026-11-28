# GATES — Р4-DOC (спецификации по находкам Р4-V2, дефекты 2 и 4), 28.11.2026

Отступления: (1) скрипт подсчёта лежит в `docs/otchety/gl3v/TAB/scripts_doc_ch2/`, а не в `CH2/scripts_doc/`: подкаталог в `CH2/` роняет тест `test_check_green_and_writes_nothing` (копирует файлы каталога); (2) описание Д4 — в `T1/S/S_CARD_ADD2.md`, а не в `S_CARD.md`: sha карточки записан в `params_sha` регистраций `T1S.*` и в шапках S_DEV/S_FULL (`s_run.py:40`), правка сделала бы красной проверку; (3) один раз в хвосте pytest-команды был `2>&1` (запрещённая форма), вывод только читался.

## G1. Число затронутых строк Д4
CHECK: python3 -W ignore docs/otchety/gl3v/TAB/scripts_doc_ch2/d4_count.py
EXPECT: rc 0; 4 подстановки; 88 строк full; 0 на dev
EVIDENCE: rc 0; подстановок 4 (AFLT 17.08.2025, MOEX 30.03.2025, RTKM 13.04.2025, VTBR 30.03.2025); full h=1: 88 строк (по 22 у AFLT, MOEX, RTKM, VTBR); dev: 0. Закрыт.

## G2. Подстановка описана, S_CARD.md не изменён
CHECK: sha256sum docs/otchety/gl3v/T1/S/S_CARD.md
EXPECT: 87a63d9c04159d55…
EVIDENCE: 87a63d9c04159d5546232fcce9699fd86b814bf19031112870b3f69bd9c42412; описание — `S_CARD_ADD2.md`. Закрыт (с отступлением 2).

## G3. Табл. 2.7: определения в генераторе
CHECK: t2tab.build --write; --check; sha 2_7_rv_stat.csv
EXPECT: --check OK; sha 2_7 прежний
EVIDENCE: --check OK rc 0; 2_7_rv_stat.csv sha 79d37c4c… до и после — совпал. НО: `--write` пересобирает снимок из живых источников, а FIX_h*.json переизданы в 12:24 (после прошлой записи 12:00): изменились 2_5_modeli.csv, 2_8_gbm.csv, SNAPSHOT.json (остальные 8 CSV побитно прежние). Старые файлы не были в git и не сохранены. Закрыт частично: 2_7 — да, остальные — нет (причина — переиздание FIX, не правка текста).

## G4. Тесты
CHECK: python3 -m pytest tests/test_gl3v_t1s_*.py tests/test_gl3v_t2tab*.py -q
EXPECT: все проходят
EVIDENCE: 58 passed, 1 failed: `test_gl3v_t2tab_flow.py::test_models_table_follows_snapshot_n_inputs` — тест подменяет n_inputs у XGBoost роли `simple` на h5, а после переиздания FIX это `exact` (T2U.Kv.r2). Тесты не мои, не правились. Не закрыт.
