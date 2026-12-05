# GATES — лист В21-CLOCK (H22-80, H22-81, H22-82; контроли C80, C81), kodir, 05.12.2026

Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; R = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; пакет — `models_v2.gl3v.lgbm_h22k.clock` (подпакет внутри `lgbm_h22k/`; файлы самого `lgbm_h22k/*.py` не тронуты — см. G8). Файл записан до карточек, до регистрации и до первого обучения кандидата: 2026-12-05 16:17 МСК (`date`).

## G1 — известные ответы: ENS.K 0,434424; H22-60.BAG 0,459742; BAG на b = 1…8 — 0,459145
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22s --data-root R --base ; затем python3 -W ignore -m models_v2.gl3v.lgbm_h22k.clock --data-root R --known
EXPECT: base: OK; known: BAG8 0,459145 (±5e-7)
EVIDENCE: base: М17 ENS.K = 0.434424; H22-60.BAG из сохранённого ряда = 0.459742; max |Δ ln F| слоёв 0.0; base: OK (16:18). known: BAG на b = 1…8 М17 dev = 0.459145 (ожидается 0.459145): OK (16:26). ЗАКРЫТ

## G2 — таблица STAC по H22-63 воспроизведена из сохранённых рядов побитно (М17 полный 0,556452; A8 0,556107; одиночные 0,555689…0,557121; размах 0,001432)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22k.clock --data-root R --known
EXPECT: known: H22-63 строка STAC_SVODKA.csv совпала с пересчётом (все поля, формат %.6f)
EVIDENCE: known: H22-63 из сохранённых рядов, строка STAC_SVODKA.csv: совпала побитно; пересчёт H22-63,23,0.556452,0.556107,0.459145,-21.117882,…,0.555689,0.556435,0.557121,0.001432,8,…; known: DONE (16:26). ЗАКРЫТ

## G3 — карточки H22-80, H22-81, H22-82 (+ определения контролей) и PORYADOK.md зарегистрированы до первого обучения кандидата
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22k.clock --check-cards
EXPECT: cards: OK (sha = REGISTR.md; ни один ряд кандидата не старше регистрации)
EVIDENCE: cards: OK (16:53 после 870 обучений; тот же результат до обучений 16:20). Регистрация 2026-12-05 16:19:40 (`REGISTR.md`), первый ряд кандидата 16:21:17 (mtime `H22-80.F3.y2017.s42.b00.*.json`). ЗАКРЫТ

## G4 — обучения H22-80 и H22-81 (по 270) и контролей C80, C81 (по 30: b = 0, 3 зерна) готовы: 600
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22k.clock --data-root R --status
EXPECT: models_done 270/270 (H22-80, H22-81), 30/30 (C80, C81); stale_files 0
EVIDENCE: H22-80 270/270, H22-81 270/270, C80 30/30, C81 30/30, stale_files 0 везде (16:30; повтор 16:53). ЗАКРЫТ

## G5 — таблица H22-80 / H22-81 с вердиктом (а)–(ж), эффектом к H22-63 и контролем; для принятой — строка K1
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22k.clock --data-root R --table ; затем --check
EXPECT: write …; check: OK
EVIDENCE: write: CLOCK_A_odinochnye.csv CLOCK_B_sravnenie.csv CLOCK_VERDICT.csv CLOCK_SVODKA.csv CLOCK_VS_H2263.csv CLOCK_META.csv (ступени H22-80, H22-81, H22-82; контроли C80, C81) (16:52); check: OK (16:53). Принятых ступеней нет — строки K1 нет (правило: только для принятой). ЗАКРЫТ

## G6 — H22-82: 270 обучений готово (или HANDOFF.md с командами статуса и счёта)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22k.clock --data-root R --status
EXPECT: H22-82 models_done 270/270; иначе HANDOFF.md и слово «передача» по H22-82
EVIDENCE: H22-82 270/270, stale_files 0, wall_s 3847.7 (16:51); HANDOFF.md не понадобился (написан в 16:40, удалён). ЗАКРЫТ

## G7 — тесты синтетики и мутантов (значение дня d+1 ловится; индекс времени монотонен; блок PIT; контроли; ключ кэша; правило (а)–(ж))
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_h22k.py
EXPECT: все passed, 0 failed
EVIDENCE: 18 passed (16:53): индекс времени (известный ответ, усечение, мутант d+1), перемешивание, блок (известные ответы окон Паркинсона / ставки), блок PIT-усечение с 4 мутантами (окно вперёд, значение d+1, ставка d+1, окно по всему ряду) — все ловятся; контроль C81 = старые данные; предикат чтения ставки; ключ кэша и ключ кода; состав 870 заданий; возобновление / перезапись / смена матрицы; проверка «контроль < ½»; (е) строгая и мягкая; CLI отказывает на --gate / --full; замыкание lgbm_h22k не изменено; реальные матрицы (24 / 33 / 235 / 24 / 33 входа, первые 23 = H22-63 побитно, первые 234 = действующая матрица побитно); реальный блок PIT на 40 датах. ЗАКРЫТ

## G8 — существующие пакеты, их тесты и VOROTA.csv не тронуты; sha замыкания `lgbm_h22k` не изменился
CHECK: python3 -W ignore -c "from models_v2.gl3v.lgbm_h22k import closure as C; print(C.code_sha())" ; git status --short
EXPECT: 9e70721a5efe8ad22bcfb6794c15e7204f7f4a38a7ff54e3b86a0ab108a3e5ab (замер до начала работы, 16:16); в статусе из моих путей только models_v2/gl3v/lgbm_h22k/clock/, tests/test_gl3v_lgbm_h22k.py, docs/plany/lgbm/gipotezy_h22_r15/
EVIDENCE: 9e70721a5efe8ad22bcfb6794c15e7204f7f4a38a7ff54e3b86a0ab108a3e5ab (16:53, совпал); git status по моим путям: `?? docs/plany/lgbm/gipotezy_h22_r15/`, `?? models_v2/gl3v/lgbm_h22k/clock/`, `?? tests/test_gl3v_lgbm_h22k.py`; `tests/test_gl3v_lgbm_vorota_sha.py` запущен один раз только на чтение (17 passed, 16:36) — отступление от «только свой файл», файл не менялся. Правки в `docs/plany/lgbm/itog/`, `srav/`, `lgbm_itog/`, `lgbm_srav/` в статусе — чужого листа. ЗАКРЫТ

## G9 — запреты: только dev (t⁺ ≤ 2021-12-31), внешние ряды — строки ≤ 2021-12-31, окно после 2021 не читалось, `--gate` не запускался
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22k.clock --data-root R --status (max_tp_fit, max_date_test); тест предиката чтения
EXPECT: max t⁺ ≤ 2021-12-31; предикат читает ≤ 2021-12-31
EVIDENCE: max_tp_fit 2019-12-30, max_date_test 2021-11-30 у всех ступеней; `matrix.inputs()`: RVI, IMOEX, ставка — максимальная дата 2021-12-30 (тест test_real_block_pit…, test_reader_predicate…); `--gate` не запускался (CLI отказывает rc 2, тест). ЗАКРЫТ

## G10 — отчёт OTCHET_V21_CLOCK.md с числами из таблиц
CHECK: РУЧНОЙ — числа отчёта сверяются с таблицами `CLOCK_*.csv` (--table)
EXPECT: каждое число отчёта — из таблицы или команды
EVIDENCE: числа отчёта взяты из `CLOCK_SVODKA.csv`, `CLOCK_B_sravnenie.csv`, `CLOCK_VERDICT.csv`, `CLOCK_VS_H2263.csv`, `CLOCK_A_odinochnye.csv` (check: OK 16:53). ЗАКРЫТ (ручной)

## ABANDON
нет

## Реестр
закрыто 10 из 10 (16:54); ABANDON: 0; pending: 0
