# W15-BR — гейты команды (вариант 08, широта рыночного движения к закрытию; Ж-300)

Шаблон `templates/GATES.md`. Записано 19.11.2026 18:33 MSK по `date` до первого запуска кода команды; EVIDENCE — 18:37–18:46. Исполнитель — `arhitektor` BR. Остановка — перед фиксацией.
Базовые sha до работы (18:33): `CHECKPOINT.json` 6b456e2bfa7c…, `ALL_TRIALS.csv` 624220af44fd…; каталога `data/regen/harj_struct/W15/BR` нет. `<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad`.

**Реестр: закрыто 15 из 15.** ABANDON нет.

| id | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | DIFF.md: предшественники, дубль опровергнут или доказан | `grep -c "^## " docs/otchety/harj_struct/W15/BR/DIFF.md` | ≥ 5 разделов; вердикт «не точный дубль» с доводами | 6 разделов; разд. 3 «Точный дубль — опровергнут» (7 предшественников, риск дубля по информации с C вынесен в G11) |
| G2 | CARD.md до кода: все пункты блока «Что зафиксировать» | `grep -nE "^## " docs/otchety/harj_struct/W15/BR/CARD.md` | разделы 1–11 | 12 разделов (1–12); CARD записан 18:36 до первого модуля (`wbr_data.py` 18:37) |
| G3 | SEEDS.md до первого запуска; диапазоны свободны | `grep -rnoE '\b(848[0-9]{2}\|858[0-9]{2}\|958[0-9]{2}\|89[67][0-9]{2})\b' models_v2/s18 tests docs/otchety/harj_struct docs/zadaniya` (18:32) | только пакет и 95895 (не seed) | пакет `w15_paket.md:237` (84800, 85800, 95800); 95895 — `tests/test_s6v9f_t_audit.py:19`, `OSNOVA.md:129` (номер строки сделки); SEEDS.md 18:33 до первого запуска 18:37 |
| G4 | склад wbr-1: тождества и PIT | `python3 -W ignore -m models_v2.s18.wbr_data --selftest` | `selftest: ok` | `selftest: ok`: доноров 2883, поздний вектор побитно True, мутант «участки по отдельности» 2883 несовпадений; f = e + l max 1,4e-17; PIT ≤ 2022-06-30 — 17 массивов на 2013 сессиях побитно True (также в `--pre` store 18:46) |
| G5 | описание входов без цели | `python3 -W ignore -m models_v2.s18.wbr_data --info` | `--info: ok` | `--info: ok`; без x 1 день D_M (2024-11-07); последний бар 18:40 у всех 16; пропуски по бумагам — CARD разд. 12 |
| G6 | проход BR = проход DR побитно на одном входе | `PYTHONPATH=<корень> python3 -W ignore <sp>/w15/br/walkcopy.py` | `walkcopy: ok` | `walkcopy: месяцев сверено 636; расхождений 0` / `walkcopy: ok` (18:46) |
| G7 | свойство mean_T A = 1 на применённом множителе (D1, № 205) | `python3 -W ignore -m models_v2.s18.wbr_walk --check` | `OK` | `OK` (18:46); max |mean_T A − 1| ≤ 4,4e-16, обрезанных пар T 0, 3 ряда × 2 мира × 75 месяцев |
| G8 | `--pre` | `python3 -W ignore -m models_v2.s18.wbr_chk --pre` | `pre: ok` | rc 0, `pre: ok` (18:46:16; лог `<sp>/w15/br/pre.log`); inputs/store/reg/nest/level/pit/scan ok, только чтение True. Первый запуск 18:44 — FAIL reg (card_sha256 «pending» до записи) и scan (`tmp`-путь записи) — исправлено до повтора |
| G9 | синтетика разработки | `python3 -W ignore -m models_v2.s18.wbr_chk --smoke` | `smoke: ok` | rc 0, `smoke: ok` (18:44:50): BR1 B8 0,052 % / B8w 0,055 %; доля мира x_b 0,877 (BRp 0,030, BRw −0,015); мир x_w — BRw 0,843 |
| G10 | заморозка, замок, единственность | `python3 -W ignore -m models_v2.s18.wbr_chk --lock-test` | `lock-test: ok`; боевых FREEZE/ADMIT нет | rc 0, `lock-test: ok`; подмена sha files и closure по отдельности отказана до замка; боевые FREEZE/ADMIT.* — False |
| G11 | «дубль по информации» с C и сопоставления | `python3 -W ignore -m models_v2.s18.wbr_chk --diag` | `diag: ok`, вердикт напечатан | rc 0, `diag: ok`; AUC 0,468 / 0,484, логистика 0,555 → «не дубль»; корреляции — CARD разд. 12 |
| G12 | сухой прогон регистратора | `python3 -W ignore -m models_v2.s18.w1_reg --wave W15 --dry-run BR` | rc 0, N 1091 / 3923 | rc 0: «сухой прогон BR: строк 3; n_base 1061, n_wide_base 3863 -> N 1091, N_wide 3923 … боевые файлы не тронуты: True -> ok» |
| G13 | RISKS.md, REG.json; card_sha256 = sha CARD.md | `shasum -a 256 docs/otchety/harj_struct/W15/BR/CARD.md` против REG.json | равны | `8edc712aff5d…4298` = `card_sha256` REG.json; `--pre` reg: True |
| G14 | реальная RV новых рядов не считалась; выходов нет; реестр не изменён | `ls data/regen/harj_struct/W15`; `shasum -a 256` CHECKPOINT, ALL_TRIALS | нет BR; sha = базовым | `BD DR SV` (BR нет); 6b456e2bfa7c… / 624220af44fd… = базовым (18:46). Во всех путях rv = NaN (`syn_frame`) |
| G15 | файлы ≤ 500 строк | `wc -l models_v2/s18/wbr_*.py docs/otchety/harj_struct/W15/BR/*` | каждый ≤ 500 | wbr_chk 418, wbr_data 311, wbr_walk 243, wbr_syn 184; документы ≤ 153 |

Отступления: команда G6 запускается с `PYTHONPATH` (скрипт scratchpad вне пакета; первый запуск без него — ModuleNotFoundError, ничего не посчитано). Склад scratchpad пересобирался дважды после правки кода `wbr_data` (`rm` своего файла scratchpad; sha массивов не изменился).
