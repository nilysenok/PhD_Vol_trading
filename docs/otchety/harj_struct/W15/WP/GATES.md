# GATES — W15-WP (вариант 10, обучение той же поправки с учётом убыточных периодов), arhitektor WP, 19.11.2026 18:54 MSK

Задание: `docs/zadaniya/2026-11-19_w15_paket.md` («Общее W15», «После этапа 0», «Раздел 3» общая часть, «Раздел 3Q» указание WP); блок Ж-300 п. 10 и «Что зафиксировать до оценочного счёта». Остановка — перед фиксацией (тесты — тестировщик; `--freeze`, `--admit` — координатор).
Пути: `SCR` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/wp`. Запуски — из корня репозитория, `python3 -W ignore -m models_v2.s18.<модуль>`; скрипты scratchpad — с `PYTHONPATH=<корень>`. Код возврата — `${pipestatus[1]}` (zsh). Время рождения файлов (`stat -f %SB`) сбрасывается правками Edit — порядок «до кода» подтверждается порядком действий сессии (ручные гейты помечены).

## G1 — DIFF.md: отличие от DRr, R, V6 F1/F2; точный дубль опровергнут
CHECK: grep -c "^## " docs/otchety/harj_struct/W15/WP/DIFF.md; grep -n "точный дубль — нет" docs/otchety/harj_struct/W15/WP/DIFF.md
EXPECT: ≥ 4 разделов; строка «точный дубль — нет»
EVIDENCE: 19:11 — `6`; разд. 3 п. 4 «Вывод: **точный дубль — нет.**» (реестр, `grep` кода — точного max по блокам обучения нет; V6 F2 — мягкий максимум по годам над K1; один блок — тождество, не дубль). Закрыт.

## G2 — CARD.md до кода (формула цели, γ, блоки, штраф, решатель и старты, вход и sha, нейтральная точка, порядок нормировки и обрезки, ряды, сравнения, условия допуска и диагностика раздельно)
CHECK: grep -cE "^## (1|2|3|4|5|6|7|8|9|10|11)\." docs/otchety/harj_struct/W15/WP/CARD.md
EXPECT: 11 пронумерованных разделов
EVIDENCE: 19:11 — `11`. CARD записан (Write) до первого файла кода `wwp_model.py` (порядок сессии: SEEDS → DIFF → CARD → wwp_model, первый запуск 19:01:35); разд. 9 дополнен числами после запусков, разд. 4 — шагом 0 решателя (отступление, CARD разд. 11). Закрыт (порядок — ручная часть).

## G3 — SEEDS.md и γ записаны до первого запуска кода WP
CHECK: РУЧНОЙ — порядок сессии; `date` перед первым запуском
EXPECT: SEEDS.md (с γ = 0,5) раньше первого запуска `wwp_*`
EVIDENCE: SEEDS.md записан 18:55 (после `date` 18:54:40, до DIFF и CARD); первый запуск кода WP — `wwp_model --selftest` в 19:01:35 (`date` в той же команде). Дополнения SEEDS (85004 — 19:00, до selftest; 85005…85008 — 19:04, до `walkcopy` 19:04:31) — до своих запусков. γ = 0,5 не менялся. Закрыт (ручной).

## G4 — решатель: сертификат ККТ, независимая сверка, тождества, мутанты цели
CHECK: python3 -W ignore -m models_v2.s18.wwp_model --selftest | tail -1; echo rc=${pipestatus[1]}
EXPECT: `selftest: ok`, rc 0
EVIDENCE: 19:02 — `selftest: ok`, rc=0. Один блок против `fit_point` |Δθ| 1,7e-17; `fit(γ = 0)` = `fit_point` побитно; γ = 1e-7 — 4,1e-9; 4 мира: J(θ̂) − J(Nelder–Mead) ≤ 1,0e-17, стационарность ≤ 1,7e-17; пути polish ×3, origin ×1; мутанты (max без Ū_b, блоки от начала, мягкий max) — |Δθ| ≥ 2,8e-3. Первый запуск (19:01) — FAIL по различимости мутанта «блоки от начала» (n = 1260 кратно 126 — мутант совпадал с честной разметкой; тест исправлен на n = 1300) и выявил вырожденный излом θ = 0 (добавлен шаг 0, отступление CARD разд. 11). Закрыт.

## G5 — копия прохода при γ = 0 = `wdr_walk.walk` побитно (синтетика, все месяцы × миры)
CHECK: PYTHONPATH=<корень> python3 -W ignore SCR/walkcopy.py | tail -1; echo rc=$?
EXPECT: `walkcopy: ok`, rc 0
EVIDENCE: 19:04:31 — кадр побитно; 4 мира × 106 = 424 месяца, 17 собранных колонок побитно; «расхождений 0»; `walkcopy: ok`, rc=0. Закрыт.

## G6 — γ = 0 на рабочем пути = сохранённый W15-DRr побитно (QLIKE не считается)
CHECK: python3 -W ignore -m models_v2.s18.wwp_chk --nest-drr | tail -1; echo rc=${pipestatus[1]}
EXPECT: `nest-drr: ok`, rc 0
EVIDENCE: 19:09:03 — «колонок W15-DRr 17 …; побитно равны 17; расхождения: нет; строк 2198»; только чтение True; `nest-drr: ok`, rc=0. Закрыт.

## G7 — `wwp_walk --check`: mean_T A = 1 на применённом множителе (D1, № 205), каждый активный месяц, синтетика
CHECK: python3 -W ignore -m models_v2.s18.wwp_walk --check | tail -1; echo rc=${pipestatus[1]}
EXPECT: `OK`, rc 0
EVIDENCE: 19:04:05 — 75 месяцев × 2 ряда × 3 мира (85000…85002), max |mean_T A − 1| ≤ 4,4e-16, обрезанных пар T 0; `OK`, rc=0. Закрыт.

## G8 — `wwp_chk --pre`: inputs, reg, blocks, nest, level, pit, scan; только чтение
CHECK: python3 -W ignore -m models_v2.s18.wwp_chk --pre | tail -2; echo rc=${pipestatus[1]}
EXPECT: `pre: ok`, «только чтение … True», rc 0
EVIDENCE: 19:10:51 — `pre: ok`, только чтение True, rc=0 (первый прогон 19:08 — FAIL только reg: card_sha256 был заглушкой до окончания CARD). Числа — CARD разд. 9. Закрыт.

## G9 — `wwp_chk --smoke` (seeds разработки)
CHECK: python3 -W ignore -m models_v2.s18.wwp_chk --smoke | tail -2; echo rc=${pipestatus[1]}
EXPECT: `smoke: ok`, rc 0
EVIDENCE: 19:08:31 — `smoke: ok`, rc=0: B8 0,014 % / B8w 0,007 %; стационарный — доля оракула WP1 0,673 (γ = 0: 0,889); неоднородный — D̄_rev(γ = 0) 0,00315 (t 10,1), доля снятого вреда 0,900; цена +0,294 %. Таблица — CARD разд. 9. Закрыт.

## G10 — `wwp_chk --lock-test`
CHECK: python3 -W ignore -m models_v2.s18.wwp_chk --lock-test | tail -1; echo rc=${pipestatus[1]}
EXPECT: `lock-test: ok`, rc 0
EVIDENCE: 19:09:08 — отказы до замка (без FREEZE; sha ≠ FREEZE в группе files и в группе closure), замок до расчёта, повторы отказаны, исключение — замок остаётся; боевых FREEZE / ADMIT нет; `lock-test: ok`, rc=0. Закрыт.

## G11 — REG.json (одна строка main W15-WP1) и сухой прогон регистратора
CHECK: python3 -W ignore -m models_v2.s18.w1_reg --wave W15 --dry-run WP | tail -2; echo rc=${pipestatus[1]}
EXPECT: rc 0
EVIDENCE: 19:11:10 — «сухой прогон WP: строк 1; n_base 1061, n_wide_base 3863 -> N 1091, N_wide 3923»; «10 отказов до записи, регистрация на копии, check, подмены; боевые файлы не тронуты: True -> ok», rc=0. Закрыт.

## G12 — RISKS.md: мутанты для тестировщика
CHECK: grep -c "^| " docs/otchety/harj_struct/W15/WP/RISKS.md
EXPECT: ≥ 12 строк таблицы
EVIDENCE: 19:12 — `28` (заголовок и 27 мутантов, у каждого — проверка; разделитель `|---` не считается). Закрыт.

## G13 — только чтение боевых файлов
CHECK: shasum -a 256 docs/otchety/harj_x1/CHECKPOINT.json docs/otchety/harj_x1/ALL_TRIALS.csv data/regen/harj_struct/W15/DR/store/wdr_store.npz data/regen/harj_struct/W15/DR/W15-DRr.parquet; ls data/regen/harj_struct/W15/
EXPECT: sha 18:54:40 = sha после работы; каталога WP нет
EVIDENCE: 19:11:18 — CHECKPOINT `6b456e2bfa7c…`, ALL_TRIALS `624220af44fd…`, склад `808ed3874bf2…`, DRr `6d2120c062b6…` — равны 18:54:40; `ls`: BD, DR, SV — каталога WP нет. Закрыт.

Реестр: закрыто 13 из 13 (G2, G3 — с ручной частью). Своя ошибка: холостой `sed -i` в команде 19:07 отклонён хуком до выполнения (CARD разд. 11).
