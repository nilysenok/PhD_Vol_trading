# GATES — лист В2-H22A (слои «срез» и «пол» над F3, MON, S10; только dev), kodir, 04.12.2026

Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; DR = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v` (`--data-root`, только чтение).

## Решения до счёта (записаны до первого расчёта на реальных рядах)
- Сетка w — буквально по карточкам H22-2/H22-5: 0; 0,125; …; 1 (девять значений, включая 0,875). В диагностике (`diag_h22.py`, `GW`) значения 0,875 нет; расчёт на сетке диагностики выводится отдельной строкой устойчивости, вердикт — по сетке карточки.
- Сетка κ — как в карточках (десять значений). До 60 закрытых пар w = 0, κ = 0.
- Срез действует на дате только на бумагах с конечным якорем и только если таких бумаг ≥ 12 (H22-5); остальные бумаги даты не меняются, поэтому среднее ln F по дате сохраняется.
- Контроли среза: якорь соседней бумаги (w PIT); сжатие без якоря — PIT-w с плоским якорем и фиксированные ×0,9, ×0,8; условие «эффект каждого < половины эффекта ступени» проверяется по всем. Контроли пола: сосед и общий рыночный якорь. S3: сосед в обоих слоях (и контроль сам не проходит R2).
- (д) — по каждому из трёх зёрен: слой с собственным PIT на зерне против того же зерна без слоя (NOES s42/43/44; для MON — M22 s42/43/44 против NOES и против M22; для S10 — слой на S10av против слоя на каждом из трёх зёрен NOES).
- R2 — `t3/post.r2_pass` и `common` (evalq, m17, stats.dm NW лаг 21); эффект — по М17, годы — пул строк года (как в диагностике).

## G1 — `--check` пересобирает таблицы и ряды и сверяет, rc 0
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22a --check --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v
EXPECT: rc 0, «check: OK»
EVIDENCE: «строк dev 21097, max t⁺ 2021-12-30, М17 dev F3 0.526468; входов 9 / check: OK», rc=0 (после последней правки кода и --write)

## G2 — тесты зелёные, каждый мутант из перечня пойман
CHECK: python3 -W ignore -m pytest tests/test_gl3v_lgbm_h22a*.py -q -rA -p no:warnings
EXPECT: passed, 0 failed; в выводе строки MUTANT-CAUGHT по каждому мутанту
EVIDENCE: «27 passed in 25.80s»; MUTANT-CAUGHT: якорь по строкам панели; окно якоря включает d+1; порча RV после d меняет якорь дня d; d≤D вместо t⁺≤D (слои); d≤D (сквозной); окно с d+1 / порча RV после d меняет F дня d (сквозной); (д) по одному зерну; контроль соседней бумаги без сдвига (сдвиг 0)

## G3 — вложение w = 0, κ = 0 → F3 побитно
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22a --nest --data-root DR
EXPECT: max |Δ| = 0 (по F3, NOES ×3, MON, S10)
EVIDENCE: «вложение: max |Δ| (w=0, κ=0) = 0.0e+00; ранние строки = 0.0e+00», rc=0

## G4 — max t⁺ в расчёте ≤ 2021-12-30; подложенная строка 2022 — отказ
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22a --check --data-root DR (строка «max t⁺»); pytest -k guard
EXPECT: max t⁺ ≤ 2021-12-30; тест отказа зелёный
EVIDENCE: «max t⁺ 2021-12-30»; GUARD-OK: строка 2022, t⁺ > 2021, цель без даты, вход full — отказ (тест зелёный в составе 27 passed)

## G5 — таблица `H22A_DEV.md` по всем ступеням; база М17 dev F3 = 0,526468
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h22a --write --data-root DR; затем --check
EXPECT: в таблице S1, S2, S3, MON(H22-1), S10(H22-6); M17 F3 = 0,526468
EVIDENCE: write: H22A_DEV.csv … H22A_DEV.md; в таблице строки S1, S2, S3, MON1, MON2, S10 (+ справочные); М17 dev F3 0.526468

## G6 — сверка с диагностикой: эффект S3 PIT в пределах ±0,3 п. п. от +4,91 %
CHECK: строка S3 в `H22A_DEV.md`
EXPECT: |эффект − 4,91| ≤ 0,3; иначе — разбор причины до вывода
EVIDENCE: S3 +4,9124 % (H22A_DEV.csv), |Δ| = 0,002 п. п.; входит в --check (real_gates), check: OK

## G7 — среднее ln F по бумагам за дату после среза совпадает с F3 до 1e-12
CHECK: --nest (печатает max |Δ mean ln F|)
EXPECT: ≤ 1e-12
EVIDENCE: «дрейф среднего ln F по датам после среза = 5.3e-15»

## G8 — неизвестный флаг и `--full` — отказ без записи
CHECK: python3 -m models_v2.gl3v.lgbm_h22a --bogus; … --full; pytest -k cli
EXPECT: rc ≠ 0, файлов не создано
EVIDENCE: --bogus → «отказ: неизвестный аргумент '--bogus'», rc=2; --full → «отказ: режим --full … VOROTA.csv, его нет», rc=2; тест `test_cli_refuses_unknown_flag_full_and_missing_mode_without_writing` зелёный (список файлов до/после совпал)

## G9 — карточки H22-1, -2, -4, -5, -6 не изменены (sha256 = REESTR_LGBM.csv)
CHECK: входит в --check (`outputs.cards_ok`); pytest test_cards_unchanged_and_tampered_card_detected
EXPECT: sha совпали
EVIDENCE: check: OK; тест зелёный (подмена sha в реестре ловится)

## G10 — размеры: файл ≤ 200 строк, функция ≤ 40; py_compile
CHECK: python3 -m py_compile models_v2/gl3v/lgbm_h22a/*.py tests/test_gl3v_lgbm_h22a*.py; тест test_modules_fit_size_limits
EXPECT: rc 0, превышений нет
EVIDENCE: «compiled»; максимум 189 строк (tests/test_gl3v_lgbm_h22a_run.py); тест зелёный

## G11 — запись только во владение; git status — только свои файлы; ничего не закоммичено
CHECK: git status --short | grep -v -E "lgbm_h22a|rezultat/H22A|h22a"; git diff --cached --name-only | grep -E "lgbm_h22a|H22A"
EXPECT: вне владения — только файлы параллельных листов (lgbm_h1a, lgbm_h22b); индекс пуст по моим путям
EVIDENCE: вне владения — `?? models_v2/gl3v/lgbm_h1a/`, `?? models_v2/gl3v/lgbm_h22b/`, tests/test_gl3v_lgbm_h1a_*, tests/test_gl3v_lgbm_h22b.py (чужие листы); в индексе моих путей нет; DR и основная копия мной не изменялись

## ABANDON (только с причиной)
нет

## Реестр
закрыто 11 из 11; ABANDON: 0; pending: 0
