# GATES — лист К8-Л2: чтение А рядом с чтением Б, старая опора в двух чтениях; агент kodir, 07.12.2026

Файлы: `models_v2/gl3v/xgbtik/st26_*.py`, `tests/test_gl3v_xgbtik_st26_*.py`, `krug_8/{GATES_L2,ZHURNAL_L2,STARAYA_OPORA_DVA_CHTENIYA}.*`.
Запуск: `cd /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb && OMP_NUM_THREADS=1 python3 …`.

## G1 — цель строк января 2026 из панели (срез 27.02.2026, даты не позже 03.02.2026): в матрице совпадает побитно, новых строк 17 / 85 / 374
CHECK: python3 -m models_v2.gl3v.xgbtik.st26_cel --proverka
EXPECT: h1 17, h5 85, h22 374 новых; совпадение с матрицей побитно; rv новых строк = столбцу rv K14 (отн. ≤ 1e-12); max дата цели ≤ 03.02.2026
EVIDENCE: h1: новых строк 17, даты цели до 2026-01-05; h5: 85, до 2026-01-12; h22: 374, до 2026-01-29; rv совпал с K14 (макс. отн. 0.00e+00); «G1: цели матрицы и панели совпали побитно», код 0

## G2 — модуль метрик: чтение Б совпадает с `otchet_metrika.pair_metrics` побитно (full, dev, тест 2019)
CHECK: pytest tests/test_gl3v_xgbtik_st26_metrika.py -k bitwise
EXPECT: passed
EVIDENCE: 1 passed, 10 deselected

## G3 — известный ответ: ряд HAR-J K14 даёт А = 0,482459 / 0,729579 / 0,901400, Б = 0,482583 / 0,730143 / 0,904356
CHECK: pytest tests/test_gl3v_xgbtik_st26_metrika.py -k harj
EXPECT: passed (6 знаков)
EVIDENCE: 3 passed, 8 deselected (h1, h5, h22)

## G4 — мутанты пойманы: год по дате цели; rv ≤ 0 входят; Б читается как А
CHECK: pytest tests/test_gl3v_xgbtik_st26_metrika.py -k mutant
EXPECT: passed
EVIDENCE: 3 passed, 8 deselected

## G5 — строки ячеек конца декабря 2025 получены пересчётом ячейки на расширенной панели; уже имеющиеся строки совпадают с файлами ячеек побитно
CHECK: python3 -m models_v2.gl3v.xgbtik.st26_stroki --proverka
EXPECT: для каждой ступени и h: «побитно да», новых строк 17 / 85 / 374
EVIDENCE: T12_18gp12 h1: общих 5366, побитно да, новых 17; T12_20v100 h5: 5298, да, 85; h22: 5009, да, 374; T19u25 h22: 5009, да, 374; T18gp_0 h1 / h5 / h22 — да; код 0

## G6 — таблица «старая опора в двух чтениях»: Б даёт «Было» 0,3808 / 0,6726 / 0,7795 (T19u25) и 0,7763 (T12_20v100 · T2a); ширина md ≤ 60 знаков; csv рядом
CHECK: python3 -m models_v2.gl3v.xgbtik.st26_tablica
EXPECT: четыре пары открыты (check_opened), Б совпадает с «Было» до 4 знаков
EVIDENCE: П1 Б 0,3808; П2 0,6726; П4 0,7795; П3 0,7763 — совпали (compute() не бросил ValueError); наибольшая строка md 56 знаков; csv записан

## G7 — POPYTKI.csv не тронут, новых пар нет
CHECK: sha256sum docs/plany/xgb/tik/POPYTKI.csv
EXPECT: 7a49348a07c5bdf885ef62cc4fa2e0919c1d2507998cf10951407857311ad9c3
EVIDENCE: 7a49348a07c5bdf885ef62cc4fa2e0919c1d2507998cf10951407857311ad9c3

## G8 — полный прогон тестов xgbtik: красные только вне листа
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings $(ls tests/test_gl3v_xgbtik_*.py) > <файл>
EXPECT: красных нет, кроме st22_reshenie_run (3) и тестов листа К8-Л1
EVIDENCE: 1202 passed, 5 failed (st22_reshenie_run зелёные; красные: sravn_k7_version ×3, tabl_k7_real ×1, tabl_real ×1 — расхождение версии h22 T12_20v100 / T19u25 и KeyError source_key; файлы st26 в них не используются; не чинились). 17 тестов st26 — passed. G8 закрыт ЧАСТИЧНО (ожидание «красных нет» не выполнено)

## G9 — размер файлов и компиляция
CHECK: wc -l своих файлов; python3 -m py_compile
EXPECT: ≤ 500 строк; без ошибок
EVIDENCE: максимум 118 строк; compiled

## Реестр
закрыто 8 из 9; ABANDON: 0; pending: 0; G8 — красные вне листа (5), не чинились
