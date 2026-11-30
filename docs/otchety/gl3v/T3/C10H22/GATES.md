# GATES — Р7-L22: LightGBM h22, цикл C10H22 (NOES + год Y−1 в обучении, калибровка по (24), R2 против NOES/F3), kodir, 30.11.2026

Правила: `.claude/rules/polnota.md`; задание — лист Р7-L22 (`docs/zadaniya/2026-11-30_gl3v_k7.md`). Рабочая копия `PhD_Vol_trading_gl3v`, ветка `gl3-v`. Не коммитить.
Все команды — из корня рабочей копии, `PYTHONPATH=.`, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, не более 4 процессов. Модуль `models_v2/gl3v/t3c10h22/`.
Запуск CLI: `python3 -W ignore -m models_v2.gl3v.t3c10h22.run …`; отчёты: `python3 -W ignore -m models_v2.gl3v.t3c10h22.report --check dev|full`.

## G1 — карточка записана до регистрации и счёта; sha карточки в реестре совпал; строк T3c10H22.* раньше карточки нет
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10h22.run --check-card
EXPECT: rc 0, «sha совпал: True», «строк раньше карточки: 0»
EVIDENCE: rc 0: «карточка зарегистрирована 2026-11-30T13:51:58; sha совпал: True; строк раньше карточки: 0» (перед регистрацией: «T3c10H22.CARD в реестре нет; строк … без карточки: 0»)

## G2 — регистрация до счёта; ключ кэша (конфигурация, спецификация, данные, код, карточка); отказ без регистрации и перезаписи; тесты не пишут в боевой реестр
CHECK: python3 -m pytest tests/test_gl3v_t3c10h22_reg.py -q
EXPECT: passed
EVIDENCE: «13 passed»; после всех тестов в `REESTR.csv` ровно 15 строк `T3c10H22*` = 8 reg (карточка, Y1, шесть КЛ) + 7 res (Y1, шесть КЛ) — тесты в боевой реестр не писали

## G3 — вложение: конфигурация «без дообучения» тем же кодом = ряды `T3c3.NOES` (3 зерна, 5 шагов) побитно
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10h22.run control
EXPECT: rc 0, «вложение: побитно»
EVIDENCE: ZAPUSKI.csv T3c10H22-control: status ok, rc 0 (13:47:00–13:49:58, до регистрации); лог: «вложение: побитно (ряды NOES), 3 зерна × 5 шагов»; файл `data/regen/gl3v/T3/T3c10H22.h22.control.json`

## G4 — шаг Y1 на синтетике h22 = независимый эталон; мутации: «год Y в обучении», «эмбарго 1 вместо 22» (№ 228), «ES-блок в обучении и остановке / определяет остановку» (№ 99), «финальная без последних пар» (№ 100), n ≠ n_json
CHECK: python3 -m pytest tests/test_gl3v_t3c10h22_fit.py -q
EXPECT: passed (мутанты ловятся, честный путь не ловится)
EVIDENCE: «10 passed» (честный шаг = эталон в обоих режимах; мутанты yearY, emb1, es_defines_n, es_in_train, last252, ntrees пойманы; страховка assert на пару t⁺ > cut)

## G5 — PIT: цели пар с t⁺ > 31.12.(Y−1) не влияют на прогноз года Y; мутанты меняют прогноз
CHECK: python3 -m pytest tests/test_gl3v_t3c10h22_pit.py -q
EXPECT: passed
EVIDENCE: «4 passed» (включая мутанты «год Y» и «эмбарго 1», тест не вырожден: хвост года Y−1 ≥ 66 пар)

## G6 — калибровка (24) на своём ряде; выбор только dev; мутации «выбор по full», «порядок выбора»
CHECK: python3 -m pytest tests/test_gl3v_t3c10h22_cal.py -q
EXPECT: passed
EVIDENCE: «7 passed» (+ известный ответ R2: кандидат = база не принимается, лучший на всех зёрнах принимается)

## G7 — ряд Y1 (3 зерна, dev) посчитан после регистрации; порядок «регистрация → ряд» соблюдён
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10h22.run --check-order
EXPECT: rc 0, «нарушений порядка: 0»
EVIDENCE: rc 0: «нарушений порядка: 0 | full без принятия: 0»; регистрация 13:51:58, ZAPUSKI T3c10H22-Y1-dev ok rc 0 (13:52:03–13:55:48)

## G8 — решение Y1 (R2 против `T3c3.NOES` со своей КЛ по (24), КЛ Y1 выбрана на своём ряде) записано один раз
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10h22.run status
EXPECT: «принята» или «не принята» с числами в `C10H22_DECISIONS.json`
EVIDENCE: «Y1 не принята»: эффект D1 −51,356 % (порог (а) ≥ 1,0 % не выполнен), лет лучше 1 из 5, худший год −109,94 % (2020), бумаг лучше 0 из 17, DM p1 0,9369, условие (д) «лучше на каждом из 3 зёрен» не выполнено; КЛ Y1 — KL0, КЛ базы — KL0; М17 dev 0,7999 против NOES 0,5296 (D1 0,8010 против 0,5292). Повтор записи — отказ (тест reg)

## G9 — full считается только при принятии; регистрация `Y1.full` до счёта
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10h22.run --check-order
EXPECT: «full без принятия: 0»
EVIDENCE: «нарушений порядка: 0 | full без принятия: 0»; Y1 не принята, `.full` не регистрировался и не считался (тест `test_full_refused_without_acceptance_and_writes_nothing`)

## G10 — отчёты `C10H22_DEV.md`, `C10H22_FULL.md` из генератора; `--check` только читает
CHECK: python3 -W ignore -m models_v2.gl3v.t3c10h22.report --check dev; python3 -W ignore -m models_v2.gl3v.t3c10h22.report --check full; python3 -m pytest tests/test_gl3v_t3c10h22_report.py -q
EXPECT: rc 0, «совпадает с пересборкой», passed
EVIDENCE: «C10H22_DEV.md: совпадает с пересборкой», «C10H22_FULL.md: совпадает с пересборкой»; report «11 passed»

## G11 — тесты листа целиком
CHECK: python3 -m pytest tests/test_gl3v_t3c10h22_*.py -q
EXPECT: passed
EVIDENCE: «45 passed»

## G12 — файлы модуля ≤ 300 строк
CHECK: wc -l models_v2/gl3v/t3c10h22/*.py
EXPECT: каждый ≤ 300
EVIDENCE: cal 66, chain 86, fit 77, report 167, run 136, spec 116, __init__ 0

## G13 — данные: даты ≥ 2026-03-02 не читались; ряды dev не содержат дат > 2021-12-31; ряды классифицированы по реестру
CHECK: python3 -m pytest tests/test_gl3v_t3_real.py -q
EXPECT: passed
EVIDENCE: «5 passed»; full не считался (`data.CUT['full']` = 2026-02-27), `cal.assert_dev` отказывает на кадрах с t⁺ > 31.12.2021 (тест)

## G14 — контроли к1 и к2 — только при принятом Y1 (не часть решения)
CHECK: grep -c "Контроли к1 и к2" docs/otchety/gl3v/T3/C10H22/C10H22_DEV.md
EXPECT: строка о статусе контролей («не требуются: Y1 не принята» или таблица контролей)
EVIDENCE: «1»: «Контроли к1 и к2 — не требуются: Y1 не принята (карточка, разд. 5); full не считается (70).»

## G15 — N закрытого отчёта по своим строкам `T3c10H22.*` (№ 178/215); повторная регистрация других строк отчёт не меняет
CHECK: python3 -m pytest tests/test_gl3v_t3c10h22_report.py -q -k "counts or later"
EXPECT: passed
EVIDENCE: «3 passed, 8 deselected»

## ABANDON (только с причиной; гейт не удалять и не переписывать)
(нет)

## Реестр
закрыто 15 из 15; ABANDON: 0; pending: 0
