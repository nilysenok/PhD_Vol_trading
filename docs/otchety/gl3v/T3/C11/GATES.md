# GATES — Р7-LQ: LightGBM h1 и h22, цикл C11 (цель обучения, потеря, веса бумаг, монотонность), kodir, 30.11.2026

Правила: `.claude/rules/polnota.md`; задание — лист Р7-LQ (дирижёр). Рабочая копия `PhD_Vol_trading_gl3v`, ветка `gl3-v`. Не коммитить.
Все команды — из корня рабочей копии, `PYTHONPATH=.`, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, не более 4 процессов. Время — по `date` (30.11.2026, МСК).
CLI: `python3 -W ignore -m models_v2.gl3v.t3c11.run …`; отчёты: `python3 -W ignore -m models_v2.gl3v.t3c11.report --check dev|full`.
Закрыто 12 из 12 (прогон 30.11.2026 ≈ 17:00 МСК). ABANDON нет. Принятых ступеней нет — G8 и G10 закрыты по ветке «принятых нет».

## G1 — карточка записана до регистрации и счёта; sha карточки в реестре совпал; строк T3c11.* раньше карточки нет
CHECK: python3 -W ignore -m models_v2.gl3v.t3c11.run --check-card
EXPECT: rc 0, «sha совпал: True», «строк раньше карточки: 0»
EVIDENCE: rc 0; «карточка зарегистрирована 2026-11-30T16:37:08; sha совпал: True; строк раньше карточки: 0»

## G2 — регистрация до счёта; ключ кэша (спецификация, конфигурация, данные, код, карточка); отказ без регистрации; тесты не пишут в боевой реестр
CHECK: python3 -m pytest tests/test_gl3v_t3c11_reg.py -q
EXPECT: passed
EVIDENCE: «10 passed in 0.95s»

## G3 — вложение: конфигурация «без изменений» тем же кодом = ряды `T3c3.NOES` (h22) и `T3c2.RG4` с K1p и ES (h1) побитно; MON = ряды `T3c7.MON`
CHECK: python3 -m pytest tests/test_gl3v_t3c11_fit.py -q; python3 -W ignore -m models_v2.gl3v.t3c11.run control
EXPECT: passed; rc 0, «вложение: побитно»
EVIDENCE: «18 passed in 1.60s»; `control` (запуск `T3c11-control`, ЖУРНАЛ ZAPUSKI ok, rc 0): «вложение: побитно (h22 NOES; h1 RG4 с K1p и ES-прогнозы), 3 зерна × 5 шагов», `T3c11.control.json` bitwise true на зёрнах 42–44; `control-mon`: «M22 = T3c7.MON побитно, 3 зерна»

## G4 — PIT и мутации: «год Y в обучении», «эмбарго 1 вместо h» (№ 228), «ES-блок в обучении» (№ 99), «веса по full», «знак градиента QLIKE»; веса, монотонность, центрирование цели
CHECK: python3 -m pytest tests/test_gl3v_t3c11_pit.py tests/test_gl3v_t3c11_fit.py tests/test_gl3v_t3c11_cal.py tests/test_gl3v_t3c11_report.py -q
EXPECT: passed (мутанты ловятся, честный путь не ловится)
EVIDENCE: «38 passed in 6.80s» (pit 10, fit 18, cal 5 вместе с отчётом; полный набор C11 из пяти файлов — 48 passed)

## G5 — ряды ступеней посчитаны после регистрации, порядок «регистрация → ряд» соблюдён; full — только у принятых
CHECK: python3 -W ignore -m models_v2.gl3v.t3c11.run --check-order
EXPECT: rc 0, «нарушений порядка: 0», «full без принятия: 0»
EVIDENCE: rc 0; «нарушений порядка: 0 | full без принятия: 0»

## G6 — h22: решения ступеней M22, E22, Q22, ME22, MQ22, EQ22, MEQ22 (R2 против NOES, КЛ по (24) на своём ряде) записаны один раз
CHECK: python3 -W ignore -m models_v2.gl3v.t3c11.run status
EXPECT: каждая ступень h22 — «принята» или «не принята», без «к счёту»
EVIDENCE: M22, E22, Q22, ME22, MQ22, EQ22, MEQ22 — все «не принята» (M22: +12,911 %, p1 0,1782; ME22: +13,356 %, p1 0,1643; остальные не проходят по годам/бумагам/p1)

## G7 — h1: решения ступеней E1, Q1, EQ1 и TX1 (TR + лучшая по правилу карточки) записаны один раз
CHECK: python3 -W ignore -m models_v2.gl3v.t3c11.run status
EXPECT: каждая ступень h1 — «принята» / «не принята» / «не запускается (правило карточки)», без «к счёту»
EVIDENCE: E1, Q1, EQ1 — «не принята» (эффект −0,195 / −3,236 / −3,465 %); TX1 — «не запускается (правило карточки)» (ни у одной ступени эффект > 0)

## G8 — full 2017–2025 посчитан у каждой принятой ступени (если принятых нет — full не считался, строка `.full` в реестр не вносилась)
CHECK: python3 -W ignore -m models_v2.gl3v.t3c11.report --check full
EXPECT: rc 0, «совпадает с пересборкой»
EVIDENCE: rc 0; «C11_FULL.md: совпадает с пересборкой»; в отчёте «Принятых ступеней нет … full не считался»; `run full M22` → отказ rc 1 без записи

## G9 — отчёт dev из рядов и решений; `--check` только читает; sha кода — из записи расчёта (№ 230 а), N — по своим строкам (№ 178/215)
CHECK: python3 -W ignore -m models_v2.gl3v.t3c11.report --check dev
EXPECT: rc 0, «совпадает с пересборкой»
EVIDENCE: rc 0; «C11_DEV.md: совпадает с пересборкой»

## G10 — контроли к1/к2 принятых ступеней (или «принятых нет»)
CHECK: python3 -W ignore -m models_v2.gl3v.t3c11.run status
EXPECT: у каждой принятой ступени — результат контролей в `C11_DEV.md`; иначе явная запись «принятых нет»
EVIDENCE: `C11_DEV.md`, строка 386: «Контроли к1 и к2 — принятых ступеней нет: не считались (карточка, разд. 5).»

## G11 — файлы модуля ≤ 300 строк; запрещённые формы шелла и данные ≥ 2026-03-02 не использованы; боевой реестр тестами не писался
CHECK: wc -l models_v2/gl3v/t3c11/*.py; python3 -m pytest tests/test_gl3v_t3c11_reg.py -q
EXPECT: каждый файл ≤ 300; passed
EVIDENCE: cal 71, chain 108, fit 151, report 212, run 164, spec 138 (всего 844); «10 passed»; grep по модулю на даты 2026-03…, `test_locked` — пусто

## G12 — реестр гейтов: закрыто N из M, ни одного `pending`
CHECK: grep -c "^EVIDENCE: pending" docs/otchety/gl3v/T3/C11/GATES.md
EXPECT: 0
EVIDENCE: 0 (закрыто 12 из 12)
