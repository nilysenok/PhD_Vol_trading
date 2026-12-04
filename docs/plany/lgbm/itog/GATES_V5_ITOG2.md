# GATES — В5-ITOG2, kodir, 04.12.2026

Общее: корень данных `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; ряды сессии — в этой копии (`data/regen/gl3v_lgbm/…`). Копии прежних csv до правки — scratch `itog_do/`.

## G1 — --check rc 0 после --write
CHECK: python3 -m models_v2.gl3v.lgbm_itog --write --data-root R; python3 -m models_v2.gl3v.lgbm_itog --check --data-root R
EXPECT: rc 0, «ВСЕ ТАБЛИЦЫ РАВНЫ ЗАПИСАННЫМ», последняя дата < 2026-03-02
EVIDENCE: «последняя дата в расчёте: 2025-12-30 (< 2026-03-02: True)», «ВСЕ ТАБЛИЦЫ РАВНЫ ЗАПИСАННЫМ; сверка ok», rc=0

## G2 — pytest листа зелёный (прежние 21 + новые)
CHECK: python3 -m pytest tests/test_gl3v_lgbm_itog*.py -q
EXPECT: passed, 0 failed
EVIDENCE: 32 passed; tests/test_gl3v_lgbm_itog.py отдельно: 21 passed

## G3 — сверка М17 full новых версий с VOROTA_REZULTAT.csv (допуск 1e-9)
CHECK: строки ITOG_SVERKA.csv для H1-5.VOL и H22-2.S3; разность ITOG_SUMMARY − VOROTA_REZULTAT
EXPECT: все ok, |Δ М17 full| ≤ 1e-9
EVIDENCE: 14 строк ok, FAIL 0 во всём файле; Δ М17 full H1-5.VOL 4.3e-10, H22-2.S3 3.8e-10 (округление csv до 9 знаков)

## G4 — прежние строки побитно те же
CHECK: diff scratch itog_do/*.csv против docs/plany/lgbm/itog/*.csv (grep -c '^<')
EXPECT: только добавленные строки
EVIDENCE: 8 файлов (ITOG_2019, ITOG_FILES, ITOG_SLOZHNOST, ITOG_SUMMARY, ITOG_SVERKA, ITOG_YEARS, SLOZHNOST, VERSII): удалённых/изменённых 0

## G5 — тест: ряд сессии с неверным sha — отказ до чтения данных
CHECK: pytest tests/test_gl3v_lgbm_itog_session.py -k sha
EXPECT: passed
EVIDENCE: 4 passed, 7 deselected (test_session_wrong_sha_refuses_before_reading_data: read_parquet подменён на падение)

## G6 — тест: мутант «ряд сессии читается без фильтра дат < 2026-03-02» ловится
CHECK: pytest tests/test_gl3v_lgbm_itog_session.py -k session_filter
EXPECT: passed
EVIDENCE: 1 passed (мутант: read_parquet без filters → отказ «≥ 2026-03-02»)

## G7 — ITOG.md и csv: по годам (а) и (б), 2019 (A), М17 dev / full, сложность — для двух новых версий
CHECK: grep в ITOG_SUMMARY/YEARS/2019/SLOZHNOST
EXPECT: строки есть, 9 лет у каждой
EVIDENCE: ITOG_SUMMARY 2 строки, ITOG_YEARS 18 строк (по 9), ITOG_2019 2 строки (A), ITOG_SLOZHNOST 2 строки; ITOG.md раздел 8

## G8 — сложность H1-5.VOL: деревья из json, листья — «не записано» там, где их нет
CHECK: pytest -k test_vol_complexity_row_follows_training_log
EXPECT: passed
EVIDENCE: passed (в составе 32); деревья 370,3 (81 модель), листья TR итоговая 3186,6, цепочка / TR первая — не записано
