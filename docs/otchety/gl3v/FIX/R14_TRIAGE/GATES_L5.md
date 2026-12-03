# GATES Л5 (Ж-341, линия 1 п. 1: ветка (142) перед слиянием, 03.12.2026)

G1. Широкий прогон тестов (142) и закреплений R14 (он же G2 листа Л4).
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r14*.py tests/test_gl3v_r13k_harj.py tests/test_gl3v_r13_otd.py tests/test_gl3v_svod*.py tests/test_gl3v_tab3*.py tests/test_gl3v_pres*.py
EXPECT: 0 failed, 0 error
EVIDENCE: 03.12 11:3x, HEAD 34742737a, прогон дирижёра, rc 0: «297 passed, 2 skipped, 104 warnings in 374.96s» — `l5_logs/g1_wide_3.log`. История: `g1_wide.log` (04:4x) 246 passed, 2 failed → листы Л6, Л8, Л9, Л10; `g1_wide_2.log` (06:3x) 256 passed, 2 skipped.

G2. Независимое ревью ветки (142) проверяющим, который её не писал: без замечаний, мутанты ловятся, тесты не ослаблены.
CHECK: вердикт в docs/otchety/gl3v/FIX/R14_TRIAGE/VERIFY_142.md (ручной гейт: вердикт пишет проверяющий, файл записывает дирижёр из его ответа)
EXPECT: «без замечаний»
EVIDENCE: 03.12 11:2x — «без замечаний» (ревью Л10-П, kodir в роли проверяющего, мутанты исполнены). Цепочка: `VERIFY_142.md` (замечания: 3) → Л6 → `VERIFY_L6.md` (замечания: 4) → Л8 → ревью П2 (замечания: 3, шапка «Лист Л9» задания `2026-12-03_gl3v_l8_142_fix2.md`) → Л9 → ревью Л9-П (замечания: 1, шапка «Лист Л10») → Л10 → ревью Л10-П: без замечаний; 9 мутантов по строке «GJR к HAR-J» и литералу `SIMPLE_H`, все пойманы (сборкой и/или тестом `tests/test_gl3v_r14f_l8.py`); широкий набор у ревьюера 297 passed, 0 failed, 2 skipped; тесты не ослаблены (в `r14f_l8` +95 строк, 0 удалено). Наблюдения ревьюера, не требующие правки: литерал `SIMPLE_H` закрыт тестом равенства манифесту; пропуск строки и двойную подпись ловит тест, не сборка; строка T2019 выбирается по метке `rec`/`both`.

G3. Перепроверка дирижёра: --check материалов, затронутых (142).
CHECK: python3 -W ignore -m models_v2.gl3v.{otd.build,svod.build,tab3,pres.build,otd.otchet} --check; otd.otchet --check-known
EXPECT: все rc 0
EVIDENCE: 03.12 11:2x, HEAD 34742737a: tab3 rc=0; svod.build rc=0; pres.build rc=0; otd.build rc=0; otd.otchet rc=0; otd.otchet --check-known rc=0.

G4. Слияние в gl3-v без конфликтов, отслеживаемых правок нет.
CHECK: git checkout gl3-v && git merge --ff-only gl3-v-l2g-142-neprovereno; git status --porcelain --untracked-files=no
EXPECT: fast-forward; пусто
EVIDENCE: см. коммит слияния — вывод команды записан в сообщении следующего коммита `gl3-v` и в `STATUS` сводного отчёта (fast-forward 9daa4585f → HEAD ветки (142); `git status` пуст).
