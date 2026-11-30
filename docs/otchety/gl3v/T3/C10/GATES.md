# GATES — Р7-L1: LightGBM h1, цикл C10 (год Y−1 в обучении, калибровка по (24), упрощение по (42)), kodir, 30.11.2026

Правила: `.claude/rules/polnota.md`; задание — лист Р7-L1 (дирижёр). Рабочая копия `PhD_Vol_trading_gl3v`, ветка `gl3-v`. Не коммитить.
Все команды — из корня рабочей копии, `PYTHONPATH=.`, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, не более 4 процессов.
Запуск CLI: `python3 -W ignore -m models_v2.gl3v.t3c10.run …`; отчёты: `python3 -W ignore -m models_v2.gl3v.t3c10.report --check dev|full`. Время — по `date` (30.11.2026, 12:32 MSK).

## G1 — карточка записана до регистрации и счёта; sha карточки в реестре совпал; строк T3c10.* раньше карточки нет
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10.run --check-card
EXPECT: rc 0, «sha совпал: True», «строк раньше карточки: 0»
EVIDENCE: rc 0: «карточка зарегистрирована 2026-11-30T12:26:08; sha совпал: True; строк раньше карточки: 0»

## G2 — регистрация до счёта; ключ кэша (спецификация, конфигурация, данные, код, карточка); отказ без регистрации; тесты не пишут в боевой реестр
CHECK: python3 -m pytest tests/test_gl3v_t3c10_reg.py -q
EXPECT: passed
EVIDENCE: «12 passed»; после всех тестов `git diff --stat docs/otchety/gl3v/REESTR.csv`: +33 строки = ровно 17 reg и 16 res строк листа (тесты в боевой реестр не писали)

## G3 — вложение: конфигурация «без дообучения, годовые HP, 234 признака, 3 зерна» = ряд `T3c2.RG4` (K1p) и его ES-прогнозы побитно; шаг TR на синтетике = независимый эталон
CHECK: python3 -m pytest tests/test_gl3v_t3c10_fit.py -q; python3 -W ignore -m models_v2.gl3v.t3c10.run control (запущен через `common.zapusk`, task T3c10-control3)
EXPECT: passed; rc 0, «вложение: побитно»
EVIDENCE: «7 passed»; ZAPUSKI.csv T3c10-control3 status ok rc 0; вывод «вложение: побитно (ряды с K1p и ES-прогнозы), 3 зерна × 5 шагов»; файл `data/regen/gl3v/T3/T3c10.h1.control.json`. Две первые попытки control (T3c10-control, -control2) упали по моим ошибкам (путь вывода zapusk совпал с именем файла; вызов `cal.apply` без метки) — исправлено, ничего не записано

## G4 — PIT и мутации: «год Y в обучении», «ES-блок в обучении» (№ 99), «финальная модель без последних пар» (№ 100), n ≠ best_iteration, «КЛ по full», K1p с шагом Y вместо Y−1, порядок выбора КЛ, ключ без конфигурации
CHECK: python3 -m pytest tests/test_gl3v_t3c10_pit.py tests/test_gl3v_t3c10_cal.py tests/test_gl3v_t3c10_fit.py tests/test_gl3v_t3c10_reg.py -q
EXPECT: passed (мутанты ловятся, честный путь не ловится)
EVIDENCE: pit «4 passed», cal «7 passed», fit «7 passed», reg «12 passed»

## G5 — ступень TR: ряды трёх зёрен посчитаны после регистрации, порядок «регистрация → ряд» соблюдён
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10.run --check-order
EXPECT: rc 0, «нарушений порядка: 0»
EVIDENCE: rc 0: «нарушений порядка: 0 | full без принятия: 0» (после TR и S1; регистрация TR 12:26:08, ряды TR записаны после неё, S1 — аналогично)

## G6 — решение TR (R2 против `T3c2.RG4` K1p, КЛ по (24) на своём ряде) записано один раз
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10.run status
EXPECT: TR — «принята» или «не принята» с числами в `C10_DECISIONS.json`
EVIDENCE: «TR не принята»: эффект D1 +0,789 % (порог (а) ≥ 1,0 % НЕ выполнен), лет лучше 3, худший год −2,06 %, бумаг лучше 10, DM p1 0,0741, все 3 зерна лучше; КЛ KL1; М17 dev 0,27629 против базы 0,27850 (−0,79 %). Решение в `C10_DECISIONS.json`, повтор записи — отказ (тест)

## G7 — ступени S1, S2, S3 решены по (42) до первой не прошедшей (50) или помечены «после остановки»
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10.run status
EXPECT: каждая ступень: принята / не принята / после остановки; без «к счёту»
EVIDENCE: «TR не принята / S1 не принята / S2 после остановки (50) / S3 после остановки (50)». S1: потеря +0,865 %, верхняя 90 % +1,354 % (условия (а) и (б) не выполнены), КЛ K1p, М17 dev 0,28091 против точной RG4 0,27850

## G8 — full считается только для принятых; регистрация `<id>.full` до счёта
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10.run --check-order
EXPECT: «full без принятия: 0»
EVIDENCE: «нарушений порядка: 0 | full без принятия: 0»; принятых ступеней нет, `.full` не регистрировался и не считался

## G9 — отчёты `C10_DEV.md`, `C10_FULL.md` из генератора; `--check` только читает
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10.report --check dev; python3 -W ignore -m models_v2.gl3v.t3c10.report --check full
EXPECT: rc 0, «совпадает с пересборкой»
EVIDENCE: «C10_DEV.md: совпадает с пересборкой», «C10_FULL.md: совпадает с пересборкой»; `tests/test_gl3v_t3c10_report.py` «9 passed» (подмена числа, мутант «check пишет», N по своим строкам)

## G10 — тесты листа целиком
CHECK: python3 -m pytest tests/test_gl3v_t3c10_*.py -q
EXPECT: passed
EVIDENCE: «39 passed»

## G11 — файлы модуля ≤ 300 строк
CHECK: wc -l models_v2/gl3v/t3c10/*.py
EXPECT: каждый ≤ 300
EVIDENCE: cal 81, chain 124, fit 102, report 194, run 152, spec 124, __init__ 0

## G12 — данные: ни одна дата ≥ 2026-03-02 не читалась; ряды dev не содержат дат > 2021-12-31
CHECK: python3 -m pytest tests/test_gl3v_t3_real.py -q
EXPECT: passed (классификация рядов T3c10.* по реестру, граница dev)
EVIDENCE: «5 passed»; данные ≥ 2026-03-02 не читались (full не считался; `data.CUT['full']` = 2026-02-27); `cal.assert_dev` отказывает на кадрах с t⁺ > 31.12.2021 (тест)

## G13 — контроли к1 и к2 (только если TR принята; не часть решения)
CHECK: grep -c "Контроли к1 и к2 — только при принятой TR" docs/otchety/gl3v/T3/C10/C10_DEV.md
EXPECT: «не требуются: TR не принята» — строка в отчёте
EVIDENCE: «1» (в C10_DEV.md есть строка «Контроли к1 и к2 — только при принятой TR»; TR не принята — контроли не считались)

## ABANDON (только с причиной; гейт не удалять и не переписывать)
(нет)

## Реестр
закрыто 13 из 13; ABANDON: 0; pending: 0
