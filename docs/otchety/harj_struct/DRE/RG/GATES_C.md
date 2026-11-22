# RG, раздел C — гейты архитектора и статистика (до работы)

Записано 22.11.2026 11:3x MSK по `date`, до записи `CARD.md`, `STAT_PLAN.md`, `SEEDS.md`. Формат `"v": "drg-gates-c-1"`. Пакет — `docs/zadaniya/2026-11-22_rg_paket.md`, раздел C; блок — Ж-305.
Обозначения: `$R` = `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading`; `$S` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rgc`. Команды запускаются из `$R`.
Скрипты scratchpad (только чтение): `ckpt.py` (ключи и реестр), `arith.py` (арифметика по опубликованным CSV), `seeds_scan.py` (занятость seeds), `check_docs.py` (наличие обязательных элементов в документах).

## G1 — входы и их sha256 записаны в карточке
CHECK: `python3 -I $S/check_docs.py $R G1`
EXPECT: `G1 ok` — sha256 всех 14 входов (rck, W9-U1n, W15-DRe, W15-DRr, DX_T4, DX_T5, DRE_HIST_T1, wdr_walk, wdr_chk, wk_syn, dre_dx_feat, w15_eval, w15_bound, dre_hist_t), пересчитанные сейчас, есть в `CARD.md`
EVIDENCE: 11:39 — «проверено входов 14», «G1 ok», rc 0

## G2 — одно правило записано полностью (п. C.1)
CHECK: `python3 -I $S/check_docs.py $R G2`
EXPECT: `G2 ok` — в `CARD.md` есть: строго до d, ≥ 60, `np.quantile(hist, 2/3)`, линейная интерполяция, строго больше, равенство → W9, пропуск → W9, «нет RV_d», источник RV_d = rv rck пары с t⁺ = d, побитные копии
EVIDENCE: 11:39 — «G2 ok», rc 0

## G3 — контроли RG-r и RG-s; k = 252 обоснован одной строкой, без переноса (п. C.2)
CHECK: `python3 -I $S/check_docs.py $R G3`
EXPECT: `G3 ok`
EVIDENCE: 11:39 — «G3 ok», rc 0

## G4 — синтетика согласована с путём выпуска; оракул и доля — на конечном прогнозе; знаменатель по сценарию (п. C.3; № 187, 198, 205)
CHECK: `python3 -I $S/check_docs.py $R G4`
EXPECT: `G4 ok` — в `CARD.md`: DRe пересчитывается `wdr_walk.walk(…, "wdre")` на синтетическом Y; метка — на синтетическом RV_d; независимый генератор меток и неподвижная точка; архивный DRe в мирах запрещён; оракул, доля и знаменатель; условия B8 ≤ 0,50 % и доля ≥ 0,40
EVIDENCE: 11:39 — «G4 ok», rc 0

## G5 — seeds: диапазоны без пересечений с W12–W15, Ж-301 и прочими реестрами
CHECK: `python3 -I $S/seeds_scan.py $R 421 422 423 424 425`
EXPECT: в каждой из сотен 42100…42599 — только файлы `W15/OSNOVA.md`, `W15/GATES_0B.md` (объявление «41000–42999 свободны») и документы `DRE/RG/` (объявление RG)
EVIDENCE: 11:39 — «файлов просмотрено 5718»; 42100…42599: «вне RG и объявления «свободно» (OSNOVA, GATES_0B): 0» во всех пяти сотнях; rc 0. До записи документов RG (11:2x): в этих сотнях только `W15/OSNOVA.md`, `W15/GATES_0B.md`; 42600 занята числом в `harj_x1/CHECKPOINT.json` — не взята

## G6 — N и семейство явно; N программы взят из ключей, не из максимума и не из числа строк
CHECK: `python3 -I $S/ckpt.py $R | grep -c "S.W15.*n': 1091"; python3 -I $S/check_docs.py $R G6`
EXPECT: `9`; `G6 ok` — в `STAT_PLAN.md`: n_base 1095, n 1098, n_wide 3953, Холм внутри 8 строк, ключ `S.RG.registered`, запрет максимума по ключам и N = строк
EVIDENCE: 11:39 — `9` (все ключи `S.W15.<ID>.registered`: n 1091, n_wide 3923); «G6 ok», rc 0; ключа `S.RG.*` нет; последние id реестра — DRE-FWD-H1, H2, G+, G− (`ckpt.py`, 11:2x)

## G7 — порядок записи (карточка → код → тесты не автора → фиксация → один допуск → регистрация → расчёт → оценка → независимая проверка)
CHECK: `python3 -I $S/check_docs.py $R G7`
EXPECT: `G7 ok`
EVIDENCE: 11:39 — «G7 ok» (девять шагов в нужном порядке в CARD разд. 8), rc 0

## G8 — модули для кодера: функции, CLI, гейты
CHECK: `python3 -I $S/check_docs.py $R G8`
EXPECT: `G8 ok` — `drg_rule.py`, `drg_syn.py`, `drg_eval.py`, их CLI (`--run`, `--check`, `--pre`, `--smoke`, `--lock-test`, `--freeze`, `--admit`, `--write`) и обязательные мутанты
EVIDENCE: 11:39 — «G8 ok», rc 0. Отступление: «drg_syn — миры и допуск» разделён на `drg_syn.py` (миры, путь) и `drg_syn_chk.py` (проверки, заморозка, допуск) — предел 500 строк; оценка — `drg_eval.py` + `drg_eval_t.py` + `drg_doc.py`

## G9 — раскрытие просмотра; точечные значения, известные до регистрации, совпадают с арифметикой по опубликованным таблицам
CHECK: `python3 -I $S/arith.py $R; python3 -I $S/check_docs.py $R G9`
EXPECT: Δ % RG-e к W9 −1,257090; к DRe −0,375723; A_K2 1,2145, A_K3 1,2106; `G9 ok` — те же числа и раскрытие восьми признаков в `CARD.md`
EVIDENCE: 11:39 — `arith.py`: «Δ% RG-e к W9 = -1.257090», «Δ% RG-e к DRe = -0.375723», «A_K2 RG-e = 1.2145 п.п.; A_K3 = 1.2106 п.п.; A_K2 DRe = 0.8547; A_K3 DRe = 0.8520», «384 из 1549»; «G9 ok», rc 0

## G10 — реестр и ключи не изменены (только чтение)
CHECK: `python3 -I $S/ckpt.py $R | head -2`
EXPECT: `sha CHECKPOINT 73903aacd4d345536cf3c14f00e9b189be7506ce7c760fd0ca9885b0223fa2dd`; `sha ALL_TRIALS 1a1aecf2cfe978ecddae3b9b80609280ef785ec2681f9d2a78b8b4786bb81041` (значения на 11:2x до работы)
EVIDENCE: 11:39 — `sha CHECKPOINT 73903aacd4d3…a2dd`, `sha ALL_TRIALS 1a1aecf2cfe9…1041` — равны значениям до работы, rc 0

## G11 — расчётов на реальной RV нет: скрипты scratchpad не читают ряды и rck
CHECK: `python3 -I $S/check_docs.py $R G11`
EXPECT: `G11 ok` — в `ckpt.py`, `arith.py`, `seeds_scan.py` нет `read_parquet`, `load_inputs`, `rck.parquet`, `.parquet`
EVIDENCE: 11:39 — «G11 ok», rc 0 (sha файлов рядов считались `shasum` — чтение байтов, не значений)

## G12 — форматы, пересекающие границу процесса или времени, несут версию "v"
CHECK: `python3 -I $S/check_docs.py $R G12`
EXPECT: `G12 ok` — версии карточки, seeds, плана и всех выходов кода (REG, FREEZE, замок, ADMIT, ряды, таблицы, отчёт) объявлены
EVIDENCE: 11:39 — «G12 ok», rc 0 (drg-card-1, drg-seeds-1, drg-plan-1, drg-reg-1, drg-freeze-1, drg-lock-1, drg-admit-1, drg-series-1, rg-main-1, rg-bound-1, rg-regime-1, rg-years-1, rg-report-1)

## G13 — записаны только свои файлы
CHECK: `ls docs/otchety/harj_struct/DRE/RG; find models_v2/s18 tests docs/otchety/harj_x1 -type f -newermt "2026-11-22 11:16"`
EXPECT: в `RG/` — мои `CARD.md`, `GATES_C.md`, `SEEDS.md`, `STAT_PLAN.md` и только файлы раздела S (`GATES_S.md`, `SVERKA_ZH304.*`); в коде, тестах и `harj_x1` изменены после начала раздела C (11:16) только файлы раздела S (`drg_sverka.py`, его тесты) — моих нет (каталоги не отслеживаются git, поэтому сверка по времени, а не `git status`; ↺ команда CHECK заменена до первого прогона EVIDENCE, 11:39)
EVIDENCE: 11:39 — `RG/`: CARD.md, GATES_C.md, GATES_S.md, SEEDS.md, STAT_PLAN.md, SVERKA_ZH304.csv, SVERKA_ZH304.md; `find … -newermt "2026-11-22 11:16"`: только `models_v2/s18/drg_sverka.py` (раздел S); rc 0

## G14 — четыре прохода по документам (ручной гейт: проверку содержания нельзя выразить командой)
CHECK: ручной — перечитать CARD, STAT_PLAN, SEEDS как эксперт; найденные дефекты и исправления — строкой ниже
EXPECT: последний проход ничего не находит
EVIDENCE: ручной, 11:3x. Проход 2 (эксперт): SEEDS называл модуль допуска `drg_syn` вместо `drg_syn_chk` — исправлено; нет формата FREEZE — добавлен `drg-freeze-1`; фраза о доле к оракулу истины («при любом качестве») неточна — заменена на «даже точный переключатель ≈ 0,40»; символ c цены шума совпадал с константой мира — переименован в b; список модулей в шапке неполон — дополнен. Проход 3 (корректность, интеграция): проверка PIT сравнивала бы колонку rv строки (её собственную цель) — уточнено «label, src, F»; scan «не читает W15-DRe» противоречил sha во inputs — «не загружает значения»; сверка rv склада с rck перенесена в `--pre` (до регистрации), чтобы техническая ошибка не всплыла после регистрации; подтверждено по коду, что `r_loss.pool_of` берёт из `D["x"]` только d, t⁺ (`r_loss.py:96-104`); добавлено переиспользование `w15_eval.bound_rows`; скан seeds печатал 6 файлов из 8 — вывод расширен; CHECK G13 на `git status` неинформативен (каталоги не в git) — заменён. Проход 4: доля при знаменателе ≤ 0 не определена — дописан провал A-NZ «доступного эффекта нет». Повторный просмотр после этого — новых дефектов нет
