# GATES Л5 (Ж-341, линия 1 п. 1: ветка (142) перед слиянием, 03.12.2026)

G1. Широкий прогон тестов (142) и закреплений R14 (он же G2 листа Л4).
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_r14*.py tests/test_gl3v_r13k_harj.py tests/test_gl3v_r13_otd.py tests/test_gl3v_svod*.py tests/test_gl3v_tab3*.py tests/test_gl3v_pres*.py
EXPECT: 0 failed, 0 error
EVIDENCE: pending

G2. Независимое ревью ветки (142) проверяющим, который её не писал: без замечаний, мутанты ловятся, тесты не ослаблены.
CHECK: вердикт в docs/otchety/gl3v/FIX/R14_TRIAGE/VERIFY_142.md (ручной гейт: вердикт пишет проверяющий, файл записывает дирижёр из его ответа)
EXPECT: «без замечаний»
EVIDENCE: pending

G3. Перепроверка дирижёра: --check материалов, затронутых (142).
CHECK: python3 -W ignore -m models_v2.gl3v.{otd.build,svod.build,tab3,pres.build,otd.otchet} --check; otd.otchet --check-known
EXPECT: все rc 0
EVIDENCE: pending

G4. Слияние в gl3-v без конфликтов, отслеживаемых правок нет.
CHECK: git checkout gl3-v && git merge --ff-only gl3-v-l2g-142-neprovereno; git status --porcelain --untracked-files=no
EXPECT: fast-forward; пусто
EVIDENCE: pending
