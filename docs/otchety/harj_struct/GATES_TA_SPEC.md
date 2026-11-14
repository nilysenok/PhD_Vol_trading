# GATES — TA-AUDIT и S-TA-SPEC: часы активности управляют скоростью обновления доверия X1 (Ж-269 п. 3–6), arhitektor, 14.11.2026 (записано 08:56 по `date`; EVIDENCE — по ходу)

Задание: `docs/zadaniya/2026-11-14_ta_arhitektor.md`; блок Ж-269. `<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/ta`.
**Отступление (своя ошибка):** файл гейтов записан в 08:56, после воспроизведения π (`<sp>/repro.py`, 08:46) и пробы мощности (`<sp>/probe.py`, 08:52 и 08:53). До этой записи в репозитории не было правок; работа шла только в scratchpad. Правило `polnota.md` п. 1 («гейты до работы») нарушено по порядку; гейты ниже покрывают и уже сделанное — их CHECK перезапускаются.
Входы до первой правки репозитория (sha256[:16], 08:55): `rck.parquet` 97d6fff21834f09e; `AM/act.parquet` d1fb6ada943a7137; `ALL_TRIALS.csv` 05ed607227692356; `CHECKPOINT.json` 2e6e616ad8db6ea6; `RD/rcd.parquet` 88b6b8e2e25fc3dc; `W5/w5g.parquet` 0ae40e1bcc7691e1.

## G1 — префикс TA свободен (класс № 182 а)
CHECK: `python3 -W ignore -m models_v2.s18.ta_spec_chk --pre`
EXPECT: `--pre: ok` — нет чужих `S_TA_*`, `TA_*` (кроме файлов этой работы), `models_v2/s18/ta_*.py` (кроме `ta_spec_chk.py`), `tests/test_s18_ta_*.py`, `data/regen/harj_struct/TA/`, ключей `S.TA*`, строк `S-TA*` в реестре; база N = 873 / 3451; код 0
EVIDENCE: 09:07: `база N: S.AM.registered n = 873, n_wide = 3451`, `--pre: ok`, rc=0. Первичная проверка 08:46 (до любых записей): `ls` по `docs/otchety/harj_struct/`, `models_v2/s18/`, `tests/`, `data/regen/harj_struct/` — ни одного `S_TA*`, `TA_*`, `ta_*.py`, `test_s18_ta_*`, каталога `TA/`; ключей `S.TA` — 0, строк `S-TA` — 0

## G2 — рекурсия доверия восстановлена из кода: независимая запись воспроизводит π S-RCK и π X1 побитно
CHECK: `python3 -W ignore <sp>/repro.py`
EXPECT: `E1(C_R).pi == rck.pi : True`, `my(C_R).pi == rck.pi : True`, `my(cfg8).pi == x1.pi : True`, `layers.F == rck.F : True`, `TA(a≡1).pi == rck.pi : True`, `TA(a≡1).F_frozenβ == rck.F : True`; sha `rck.parquet` до и после — 97d6fff21834f09e
EVIDENCE: 08:46 и повтор 09:07: все десять сверок `True` (E1(C_R).pi, combine = X1_R, layers.F, layers.beta, E1(cfg8).pi, α₀/α₁ x1, my(C_R).pi, my(C_R).alphas, my(cfg8).pi, TA(a≡1).pi, TA(a≡1).F_frozenβ); `1-(1-α)^1 == α` — False для 0,01; 0,02; 0,05; sha `rck.parquet` 97d6fff21834f09e до и после; rc=0

## G3 — таблица отличий: ссылки файл:строка существуют
CHECK: `python3 -W ignore -m models_v2.s18.ta_spec_chk --cites`
EXPECT: `--cites: ok` (все ссылки `TA_AUDIT.md` и `S_TA_SPEC.md` указывают на существующую строку), код 0
EVIDENCE: 09:07 и 09:08 (в составе `--all`): `ссылки файл:строка: 92`, `--cites: ok`, rc=0. Две ссылки исправлены до прогона по ручной сверке содержимого (`S_AM_SYN_VERIFY.md` :13 → :21, `S_B10_REPORT.md` :7 → :9); содержимое строк команда не сверяет — это ручная часть

## G4 — вердикт новизны записан с основанием и предъявлением ближайшего проверенного (W3 Б2)
CHECK: `python3 -W ignore -m models_v2.s18.ta_spec_chk --audit`
EXPECT: `--audit: ok` — в `TA_AUDIT.md` есть разделы 1–4 и строка «**Вердикт: новый механизм**», ближайший проверенный механизм назван с результатом (W3: захват DFTL126 −0,88, AH −0,12); код 0
EVIDENCE: 09:07 и 09:08: `аудит: разделы 1–5, вердикт, ближайший проверенный (W3 Б2)`, `--audit: ok`, rc=0

## G5 — проба мощности объявлена до первого запуска; сводка пробы воспроизводится
CHECK: `python3 -W ignore <sp>/probe_sum.py`
EXPECT: печать `"k": 4, "k_bound": true`; оценщик E: `"R": 200`; оценщик Q: `"R": 6400`; числа совпадают с `S_TA_SPEC.md` разд. 5.4; `DECL_PROBE.md` создан раньше первого `probe.csv` (время файлов печатается отдельно `stat`)
EVIDENCE: 09:07: `{"k": 4, "k_bound": true, …, "Q": {"s_hat": 0.6585…, "sd_rep": 2.0931…, "R": 6400}, "E": {"s_hat": 0.8549…, "h": 0.05, "sd_rep": 0.3639…, "R": 200}}` — совпадает с разд. 5.4; rc=0. **Часть «время файлов» не доказана командой:** `stat` показывает создание `DECL_PROBE.md` 08:57:14 — инструмент правки пересоздаёт файл при каждом дополнении (08:53, 08:57); первый `probe.csv` создан 08:51:57. Время объявления 08:51 — только запись в самом файле и вызов `date` 08:50:25 перед его записью (в журнале сессии). Гейт закрыт по числам, по времени объявления — **не закрыт** (ручное свидетельство)

## G6 — спецификация согласована: ряды, вложение, мутации с гейтами, sha входов, N реестра, правило допуска
CHECK: `python3 -W ignore -m models_v2.s18.ta_spec_chk --all`
EXPECT: `--all: ok`, код 0
EVIDENCE: 09:08:24: `--sha: ok` (22 строки) `--pre: ok` `--rows: ok` `--mut: ok` (18) `--gates: ok` (18) `--cites: ok` (92) `--audit: ok` `--formula: ok` (эталон при a ≡ 1 = `de_e1_state.run` побитно, 3 пары → π = 0,5; 0,29147; 0,446225) `--all: ok`, rc=0. Мутации самой проверки (`<sp>/chk_mut.py`, в памяти): 7 из 7 пойманы (база N 872; α_eff без ветки; S-TAX «новых 0»; R = 100; мутация без гейта; ссылка :999; гейт без EVIDENCE)

## G7 — гейты листов: у каждого CHECK / EXPECT / EVIDENCE, счётчик реестра совпадает
CHECK: `python3 -W ignore -m models_v2.s18.ta_spec_chk --gates`
EXPECT: `--gates: ok`, код 0
EVIDENCE: 09:07 и 09:08: `гейты листов: 18`, `--gates: ok`, rc=0

## G8 — работа только читала: сохранённые ряды, реестр и CHECKPOINT не изменились
CHECK: `shasum -a 256 data/regen/harj_struct/R/rck.parquet data/regen/harj_struct/AM/act.parquet docs/otchety/harj_x1/ALL_TRIALS.csv docs/otchety/harj_x1/CHECKPOINT.json data/regen/harj_struct/RD/rcd.parquet data/regen/harj_x1/W5/w5g.parquet`
EXPECT: те же sha256, что в шапке (CHECKPOINT и реестр — если их не изменил параллельный лист AMD; тогда сверка — что ключей `S.TA*` и строк `S-TA*` нет)
EVIDENCE: 09:07: 97d6fff21834f09e, d1fb6ada943a7137, 05ed607227692356, 2e6e616ad8db6ea6, 88b6b8e2e25fc3dc, 0ae40e1bcc7691e1 — совпадают с шапкой

## G9 — записаны только файлы из владения
CHECK: `find docs/otchety/harj_struct models_v2/s18 tests data/regen/harj_struct docs/otchety/harj_x1 -type f -newermt "2026-11-14 08:55:00" -not -name "*.pyc" -not -name "*amd*" -not -name "*AMD*"`
EXPECT: ровно `TA_AUDIT.md`, `GATES_TA_SPEC.md`, `S_TA_SPEC.md`, `GATES_TA.md`, `models_v2/s18/ta_spec_chk.py`
EVIDENCE: 09:07: ровно 5 файлов — `GATES_TA.md`, `TA_AUDIT.md`, `S_TA_SPEC.md`, `GATES_TA_SPEC.md`, `models_v2/s18/ta_spec_chk.py` (плюс `__pycache__/*.pyc` от запуска проверки — исключены фильтром)

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 8 из 9; ABANDON: 0; pending: 0; G5 — частично (числа сверены, время объявления пробы командой не доказано)
