# GATES — В9-SRAV, kodir, 04.12.2026

## G1 — ряды HAR-J прочитаны после проверки sha256 (все три файла равны README), коммит ветки записан
CHECK: python3 -m models_v2.gl3v.lgbm_srav --check; cat docs/plany/lgbm/srav/HARJ_SRC.csv; git -C /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj rev-parse HEAD
EXPECT: --check rc 0 (sha проверяются до чтения: несовпадение — отказ); коммит ветки gl3-v-harj записан
EVIDENCE: --check: «OK: файлы совпадают с пересчётом, sha рядов проверены», rc=0; sha h1 44f79a96…153b, h5 0eeddbad…1388, h22 8584c5d6…945eb (равны README); rev-parse HEAD = 6f002e5b57c99bc702c0c06e6d68cc6ed7736596 (ветка gl3-v-harj); git status --short по каталогу рядов — пусто

## G2 — ряды LightGBM: sha до чтения равен VERSII.csv / манифесту FIX; строк с датой >= 2026-03-02 нет
CHECK: python3 -m models_v2.gl3v.lgbm_srav --check; python3 -m pytest tests/test_gl3v_lgbm_srav.py -q -k forbidden
EXPECT: sha ok у каждого файла; тест отказа passed
EVIDENCE: --check rc 0 (sha 3 сессионных файлов и 6 файлов h5 сверены в коде до чтения; несовпадение — SravError); «1 passed, 10 deselected»; максимальная дата рядов 2025-12-30

## G3 — сверка ключей и факта: строки у каждого ряда, на пересечении, max |dRV| <= 1e-9
CHECK: cut -d, -f1-9,14 docs/plany/lgbm/srav/SRAV_SVERKA.csv
EXPECT: max_abs_drv, max_rel_drv <= 1e-9 во всех четырёх строках (иначе стоп)
EVIDENCE: строк (rv>0) LightGBM 39488 у всех, HAR-J 39488 (в файле 39492), на пересечении 39488; max_abs_drv = 0, max_rel_drv = 0 у всех четырёх; ok

## G4 — М17 каждого ряда на своём окне равен известному (LightGBM — ITOG_SUMMARY.csv; HAR-J — README)
CHECK: cut -d, -f1,10-14 docs/plany/lgbm/srav/SRAV_SVERKA.csv
EXPECT: ok во всех строках (допуск 1e-8 у LightGBM, 1e-6 у HAR-J: README даёт 6 знаков)
EVIDENCE: LightGBM 0.364666 / 0.625726 / 0.865542 / 0.847456 = ITOG_SUMMARY; HAR-J 0.488425 / 0.725221 / 0.882000 = README; ok во всех четырёх строках

## G5 — таблица: горизонт, версия, М17 обоих на пересечении, разница %, p DM (два), лет из N, бумаг из 17 — full, 2022–2025, 2019
CHECK: python3 -m models_v2.gl3v.lgbm_srav --write; python3 -m models_v2.gl3v.lgbm_srav --check; wc -l docs/plany/lgbm/srav/SRAV_HARJ.csv
EXPECT: SRAV_HARJ.csv 12 строк данных (4 версии x 3 окна); --check rc 0
EVIDENCE: «записаны: SRAV_HARJ.csv, SRAV_SVERKA.csv, SRAV_HARJ.md»; --check rc=0; 12 строк данных + заголовок; независимый пересчёт DM (циклы, без stat.core) совпал: h1 full DM_HLN 1.88284, p1 0.029923

## G6 — тесты: известный ответ DM на синтетике; мутант «не на пересечении» ловится; чтение >= 2026-03-02 — отказ
CHECK: python3 -m pytest tests/test_gl3v_lgbm_srav.py -q; мутанты (scratchpad/mut.py): nointersect, sign, nopredicate, lag
EXPECT: 11 passed; каждый из четырёх мутантов — failed
EVIDENCE: «11 passed in 1.84s»; мутанты: nointersect — test_intersection_mutant_is_caught failed; sign — test_sign_swapped_gives_complement_and_diff_sign failed; nopredicate — test_forbidden_dates_refused failed; lag — test_dm_known_answer_matches_independent_calc[1] failed

## G7 — пакет не импортирует lgbm_itog и пакеты ворот; запись только во владение
CHECK: grep -rnE "^\s*(import|from).*(lgbm_itog|lgbm_h1|lgbm_h22)" models_v2/gl3v/lgbm_srav/ tests/test_gl3v_lgbm_srav*.py; git status --short
EXPECT: grep пуст (rc 1); мои новые пути — только в владении
EVIDENCE: grep_rc=1; мои пути: models_v2/gl3v/lgbm_srav/, tests/test_gl3v_lgbm_srav.py, docs/plany/lgbm/srav/ (прочие строки status — чужие листы); ничего не добавлено в индекс и не закоммичено

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
