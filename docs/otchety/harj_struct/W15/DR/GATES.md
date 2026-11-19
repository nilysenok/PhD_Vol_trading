# GATES — W15-DR (вариант 01, геометрия дневного диапазона), arhitektor DR, 19.11.2026 16:38 MSK

Задание: `docs/zadaniya/2026-11-19_w15_paket.md` («Общее W15», «После этапа 0», «Раздел 3», указание DR); блок Ж-300 п. 01. Остановка — перед фиксацией (тесты — тестировщик; `--freeze`, `--admit` — координатор).
Пути scratchpad: `SCR` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/dr`.
Запуски — из корня репозитория, `python3 -W ignore -m models_v2.s18.<модуль>`. ↺ Запись вывода через `tee` отклонена хуком v23 («tee в файл»); вывод взят из выполненных команд и выписан в EVIDENCE (19.11 16:39). Код возврата — `${pipestatus[1]}` (zsh).

## G1 — DIFF.md: отличие от предшественников, кандидат в дубль опровергнут
CHECK: grep -c "^## " docs/otchety/harj_struct/W15/DR/DIFF.md; grep -n "точный дубль — нет" docs/otchety/harj_struct/W15/DR/DIFF.md
EXPECT: ≥ 4 разделов; строка «точный дубль — нет» с доказательством
EVIDENCE: 16:53 — `5`; разд. 3 п. 4 «Вывод: **точный дубль — нет**» (доказательство п. 1–3: реестр рядов, отсутствие архива G3, `grep -rln permut` — переноса экстремумов нет). Закрыт.

## G2 — CARD.md до кода: формула, время выпуска, входы с sha, окна, штраф, нейтральная точка, ранние даты и пропуски, ряды W15-DR*, основное сравнение и контроль, порядок операций нормировки и обрезки с доказательством mean_T A = 1, условия допуска и диагностика раздельно
CHECK: grep -cE "^## (1|2|3|4|5|6|7|8|9|10|11)\." docs/otchety/harj_struct/W15/DR/CARD.md
EXPECT: 11 пронумерованных разделов
EVIDENCE: 16:53 — `11`; содержание по пунктам пакета — разд. 2 (ряды), 3 (формула входа, sha), 4 (окно, штраф, нейтральная точка, порядок операций, доказательство), 5 (время, ранние даты, пропуски), 6 (сравнение, контроль, общий корректор), 7–8 (синтетика, условия и диагностика раздельно). **Порядок «до кода» нарушен**: CARD записан после первой версии кода — отступление, CARD разд. 11 (своя ошибка). Закрыт по CHECK; порядок — отступление.

## G3 — SEEDS.md записан до первого запуска кода DR
CHECK: РУЧНОЙ — время первого запуска командой не восстанавливается (Edit переписывает файлы, время рождения кода сброшено): `stat -f "%SB" SEEDS.md` и порядок действий сессии
EXPECT: SEEDS.md раньше первого `wdr_data --selftest`
EVIDENCE: SEEDS.md рождён 16:38:04 (`stat -f "%SB"`); `date` перед его записью — 16:37:49; первый запуск кода DR (`wdr_data --selftest`) — после записи `wdr_data.py`, следующей за SEEDS.md и GATES.md. Закрыт (ручной).

## G4 — склад: тождества перестановки и PIT склада
CHECK: python3 -W ignore -m models_v2.s18.wdr_data --selftest | tail -1; echo rc=${pipestatus[1]}
EXPECT: `selftest: ok`, rc 0
EVIDENCE: 16:52 — `selftest: ok`, rc=0. Полный прогон (16:39): 241 сессия × 3 перестановки, набор r и fsum r² — 0 нарушений; RV рабочим кодом max отн. 1,0e-13 (допуск 1e-12); бары max 4,4e-16 (допуск 1e-15); тождественная перестановка max отн. 4,0e-13 (1e-10); мутант «экстремумы не перенесены» — 241 / 241; PIT ≤ 2022-06-30 — 155 сессий побитно: True. Закрыт.

## G5 — склад записан в scratchpad (не в data/regen), sha и описание распределений без цели
CHECK: python3 -W ignore -m models_v2.s18.wdr_data --write-scratch; python3 -W ignore -m models_v2.s18.wdr_data --info; echo rc=$?
EXPECT: rc 0; `--info: ok`; 0 нечисловых x на днях D_M
EVIDENCE: 16:51 — записано 3124 сессий в `SCR/wdr_store.npz`; sha массивов `7da7cd8273062a0814a923406028c86aa1d4b3650023222ac890a4369ed26c96` (= `wdr_walk.STORE_SHA`, не изменился после правок кода); дни d D_M 2198, без признака 0; `--info: ok`, rc=0. Закрыт.

## G6 — `wdr_walk --check` до регистрации: свойство mean_T A = 1 на каждом активном месяце, 3 ряда, синтетика
CHECK: python3 -W ignore -m models_v2.s18.wdr_walk --check | tail -1; echo rc=${pipestatus[1]}
EXPECT: `OK`, rc 0
EVIDENCE: 16:52 — `OK`, rc=0; 75 месяцев × 3 ряда × 2 мира, max |mean_T A − 1| ≤ 4,4e-16, обрезанных строк T 0. Закрыт.

## G7 — `wdr_chk --pre`: inputs, store, nest, level, pit, reg, scan; только чтение
CHECK: python3 -W ignore -m models_v2.s18.wdr_chk --pre | tail -2; echo rc=${pipestatus[1]}
EXPECT: `pre: ok`, «только чтение … True», rc 0
EVIDENCE: 16:53:53 — `pre: ok`, только чтение True, rc=0. Числа (16:52): inputs — sha rck, W9-U1n, склада = зафиксированным; 75 месяцев с 2020-08-03, 1549 активных дат, маска 0. store — u = dr − er ≤ 1,4e-15. reg — роли main / abl / ctrl, card_sha256 = CARD, разбор регистратора волн ok. nest — пустой пул и θ̂₁ = 0 → W9 побитно (3 ряда); независимая сверка max |∇| ≤ 7,4e-13, |Δ ln A| ≤ 4,0e-16; нетавтологичность 0,360 / 0,280. level — max 4,4e-16; мутанты (а) 4,69e-3, «k_T применён» 3,54e-2. pit — 3 d*: прошлое побитно; пара пула меняет DR1 по RV, W9, x, не по S-RCK; «закрыто + 1» отказан у 3 рядов. scan — `team_scan("DR")` пусто. Закрыт.

## G8 — `wdr_chk --smoke` (seeds разработки): B8 (5) и B8w (50) ≤ 0,50 %, доля оракула мира u ≥ 0,40, A-SH; контроли показаны
CHECK: python3 -W ignore -m models_v2.s18.wdr_chk --smoke | tail -1; echo rc=${pipestatus[1]}
EXPECT: `smoke: ok`, rc 0
EVIDENCE: 16:53 — `smoke: ok`, rc=0 (разработка, не допуск). W15-DR1: B8 (84110…84114) 0,028 %, B8w (50) 0,045 %, sd 0,072, групп > 0,50 — 0 из 10 [−0,001; 0,101]; мир u (20): доля 0,864 (sd 0,213), R²_shape 0,877 (min 0,757), sd-доля min 0,518, к W9 −3,598 %. Контроли в мире u: DRr 0,132, DRe −0,009; мир E/RV (5): DR1 −0,020, DRr 0,697, DRe 0,829. Закрыт.

## G9 — `wdr_chk --lock-test`: замок до расчёта, единственность, исключение в середине, отказ без FREEZE
CHECK: python3 -W ignore -m models_v2.s18.wdr_chk --lock-test | tail -1; echo rc=${pipestatus[1]}
EXPECT: `lock-test: ok`, rc 0
EVIDENCE: 16:53 — `lock-test: ok`, rc=0: без FREEZE и при чужом sha — отказ до замка; замок до расчёта True; повтор (замок и результат / только замок) отказан; повторная заморозка отказана; исключение в середине — замок остался, результата нет, повтор отказан; боевые FREEZE.json / ADMIT.* не существуют. Закрыт.

## G10 — диагностика пересечения с W1-A, AG, G3 (`c_park`) и z склада K — только входы, без цели
CHECK: python3 -W ignore -m models_v2.s18.wdr_chk --diag | tail -1; echo rc=${pipestatus[1]}
EXPECT: rc 0; корреляции напечатаны
EVIDENCE: 16:53 — `diag: ok`, rc=0. u: c_park 0,470 / 0,451; ln(F_A/S-RCK) 0,045 / 0,015; ln(AG1/S-RCK) 0,047 / 0,042; ln A W9 0,016 / −0,008 (Пирсон / Спирмен); D/RV: c_park Спирмен 1,000. Закрыт.

## G11 — файлы кода ≤ 500 строк; скан пуст (в G7)
CHECK: wc -l models_v2/s18/wdr_*.py
EXPECT: каждый ≤ 500
EVIDENCE: 16:52 — wdr_chk 500, wdr_data 252, wdr_walk 263. Закрыт.

## G12 — остановка перед фиксацией: нет ADMIT.*, FREEZE.json, каталога выходов DR
CHECK: ls docs/otchety/harj_struct/W15/DR/; ls data/regen/harj_struct/W15; test $? -ne 0
EXPECT: нет ADMIT.json, ADMIT.lock, FREEZE.json; каталога data/regen/harj_struct/W15 нет (ls — ненулевой код)
EVIDENCE: 16:53 — в W15/DR: CARD.md, DIFF.md, GATES.md, REG.json, RISKS.md, SEEDS.md; `ls data/regen/harj_struct/W15` — «No such file or directory», rc=1. Закрыт.

## G13 — ↺ D1: показатели уровня и `k_level` — из применённого множителя (CARD разд. 12)
CHECK: python3 -W ignore -m pytest tests/test_s18_wdr_data.py tests/test_s18_wdr_walk.py tests/test_s18_wdr_chk.py tests/test_s18_wdr_level_gate.py -q; python3 -W ignore -m models_v2.s18.wdr_chk --pre; python3 -W ignore -m models_v2.s18.wdr_walk --check; python3 -W ignore SCR/d1_bitwise.py
EXPECT: pytest — 134 passed, 3 failed = XPASS(strict) `test_s18_wdr_level_gate.py` (сигнал тестировщику снять xfail); `pre: ok` rc 0; `OK` rc 0; сверка с прежней записью — 0 расхождений из 450 месяцев
EVIDENCE: 19.11 17:5x — pytest: «3 failed, 134 passed in 18.14s», три failed — `[XPASS(strict)]` test_gate_blind_to_clip_h_minus_mean, test_gate_blind_to_kT_applied_forced_theta, test_pre_level_blind_to_clip_h_minus_mean; `wdr_chk --pre` rc=0, `pre: ok`, level: мутант (а) 4,69e-3, «k_T применён» 3,54e-2, применённый множитель DR1 из прохода 3,3e-16; `wdr_walk --check` rc=0, `OK`, max |mean_T A − 1| ≤ 4,4e-16; `d1_bitwise.py` rc=0: «месяцев сверено 450; расхождений 0». Код: wdr_walk 267 строк, wdr_chk 499. Закрыт (снятие xfail — тестировщик).

## ABANDON
(нет)

## Отступления
1. CARD.md записан после первой версии кода (G2; CARD разд. 11).
2. Цель подгонки сменена с гребня ln U на QLIKE уровня после первого `--smoke` разработки (↺ CARD разд. 11, обе версии чисел там же).
3. `tee` отклонён хуком — вывод выписан в EVIDENCE.
4. Нарушения запретов автором: одна команда с `2>&1`, одна `python3 -c` (имена колонок W9-U1n, W12-AG1) — RISKS п. 12.

## Реестр
закрыто 13 из 13 (G3 — ручной); ABANDON: 0; pending: 0. Перед фиксацией ждёт: тесты тестировщика (seeds 85100…85199), ответы на ❓ 1–2 CARD разд. 11, `--freeze` и `--admit` координатора.
