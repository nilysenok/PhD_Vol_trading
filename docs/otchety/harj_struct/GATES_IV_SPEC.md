# GATES — IV-SPEC: оптимальность R, эквивалентность, спецификация пилота IV до счёта, кандидаты NSR3 (Ж-266, Ж-267 п. 4), arhitektor, 13.11.2026

Задание: `docs/zadaniya/2026-11-13_iv_arhitektor.md`; блоки Ж-266 (`docs/zadaniya/2026-11-13_harj_iv_blok.md`), Ж-267 п. 4 (`docs/zadaniya/2026-11-13_harj_g1_blok.md`, передан дирижёром 01:55).
Владение: `docs/otchety/harj_struct/R_OPTIMALITY.md`, `S_IV_SPEC.md`, `GATES_IV.md`, этот файл, `NSR3_CANDIDATES.md`, `models_v2/s18/iv_spec_chk.py` (только чтение), scratchpad `<sp>/iv/`.
Файл записан до работы над документами (01:57 по `date`); EVIDENCE — из прогонов 02:19–02:29. Закрыто 15 из 15 гейтов части 1. Прогнозов на D_M, реестра, CHECKPOINT в этом листе нет; цель t⁺ в окне D_M не читалась.
`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad`.
Снимок до работы (01:56:35): sha256 CHECKPOINT d54c306c…, ALL_TRIALS 118cf94d…, rck.parquet 97d6fff2… (`<sp>/iv/marker_start.txt`).

**Проверка проверщика.** `iv_spec_chk` прогнан на 10 мутированных копиях документов (`<sp>/iv/mut_spec_chk.py`): убран IV-DEC-5, ссылка на соседнюю строку кода, подменён sha, 873 → 874, гейт IV-M4 → несуществующий, убрана строка S-RL1 таблицы эквивалентности, у К3 убраны «Риски», подменено QLIKE S-RCK, гейт Y.G5 переименован, несуществующее `r_walk.MIN_POOLX` — поймано 10 из 10 (02:23). Первый прогон поймал 8 из 10: проверка пунктов искала строки по всему файлу, а не в своём разделе; исправлено (пункт → раздел).

## Часть 1. Гейты этой работы

## G1 — `R_OPTIMALITY.md`: вывод уравнения оптимальности R (части 1 и 2 поручения), разделы 1–7
CHECK: grep -c "^## " docs/otchety/harj_struct/R_OPTIMALITY.md
EXPECT: 7
EVIDENCE: `7` (02:25)

## G2 — численная проверка вывода R на синтетике (известное распределение; код `r_loss.rho`, `r_loss.clip_stats` без правок): тождество балла уровня, поглощение уровня m, наклон, хвостовое смещение, сжатие λ, мощность «2 из 3», абляции m / λ / правила, нулевой сигнал; числа документа = пересчёту
CHECK: python3 -W ignore <sp>/iv/r_opt_syn.py --verify docs/otchety/harj_struct/R_OPTIMALITY.md
EXPECT: «verify ok N/N», код 0
EVIDENCE: `verify ok 134/134 bad: [] extra: []`, rc 0 (02:25)

## G3 — ссылки код:строка в `R_OPTIMALITY.md`, `S_IV_SPEC.md`, `NSR3_CANDIDATES.md` верны (строка файла содержит объявленный фрагмент)
CHECK: python3 -W ignore -m models_v2.s18.iv_spec_chk --cites
EXPECT: «cites ok N/N», код 0
EVIDENCE: `cites ok 72/72 bad: []`, rc 0 (02:26; первый прогон 02:19 — 70/72: две ссылки на `x1_w5_gap.py` на строку ниже; исправлены)

## G4 — вердикт эквивалентности (часть 2): таблица прежних конструкций со ссылками и отличиями по пяти осям (уровень, связь, выпуклость, обрезка/m, признаки)
CHECK: python3 -W ignore -m models_v2.s18.iv_spec_chk --equiv
EXPECT: «equiv ok», код 0
EVIDENCE: `equiv ok строк таблицы 14 []`, rc 0 (02:26)

## G5 — `S_IV_SPEC.md`: все пункты части 3 и Ж-267 п. 4 покрыты (ряды, φ, выбор λ, положительный контроль, нулевой сигнал, абляции калибровки/λ/правила, критерии, реестр, листы, мутации, время)
CHECK: python3 -W ignore -m models_v2.s18.iv_spec_chk --items
EXPECT: «items 12/12», код 0
EVIDENCE: `items 12/12 missing: []`, rc 0 (02:26)

## G6 — ссылки `модуль.имя` и пути кода в `S_IV_SPEC.md` существуют
CHECK: python3 -W ignore -m models_v2.s18.iv_spec_chk --refs
EXPECT: «refs ok N/N», код 0
EVIDENCE: `refs ok 48/48 bad: []`, rc 0 (02:26; новые `iv_*.py` листов не проверяются — их ещё нет)

## G7 — таблица входов (sha256[:16]) совпадает с файлами
CHECK: python3 -W ignore -m models_v2.s18.iv_spec_chk --sha
EXPECT: «sha ok N/N», код 0
EVIDENCE: `sha ok 15/15 bad: []`, rc 0 (02:26)

## G8 — префикс IV свободен (файлы, дерево `harj-x1`, реестр, ключи CHECKPOINT), база N своей регистрации, предпосылки на сохранённых рядах (без RV)
CHECK: python3 -W ignore -m models_v2.s18.iv_spec_chk --pre
EXPECT: «pre ok», код 0; печать базы N 868 / 3441
EVIDENCE: `rck: строк 2198, активных месяцев 75; база N 868, N_wide 3441; строк S-IV в реестре 0; занятых путей 0`, `pre ok []`, rc 0 (02:26)

## G9 — обязательные мутации (9 из поручения + дополнение) — у каждой гейт листа
CHECK: python3 -W ignore -m models_v2.s18.iv_spec_chk --mut
EXPECT: «mutations 9/9 with gate», код 0
EVIDENCE: `mutations 9/9 with gate bad: [] | всего строк IV-M: 15`, rc 0 (02:26)

## G10 — положительный и нулевой синтетические контроли IV: аналитический разрыв IV-C − оракул, пороги, абляции процедуры IV — числа спецификации = пересчёту на синтетике
CHECK: python3 -W ignore <sp>/iv/iv_syn.py --verify docs/otchety/harj_struct/S_IV_SPEC.md
EXPECT: «verify ok N/N», код 0
EVIDENCE: `verify ok 117/117 bad: [] extra: []`, rc 0 (запуск 02:23, завершён 02:29; 5–6 мин; синтетика детерминирована по seed)

## G11 — `NSR3_CANDIDATES.md`: 4 кандидата, у каждого механизм / отличие со ссылками / данные / условие запуска до 2018 / масштаб «оценка» / риски; ранжирование
CHECK: python3 -W ignore -m models_v2.s18.iv_spec_chk --cand
EXPECT: «cand 4/4», код 0
EVIDENCE: `cand 4/4 bad: []`, rc 0 (02:26)

## G12 — числа прежних рядов в документах совпадают с источниками
CHECK: python3 -W ignore -m models_v2.s18.iv_spec_chk --nums
EXPECT: «nums ok N/N», код 0
EVIDENCE: `nums ok 20/20 bad: []`, rc 0 (02:26)

## G13 — `GATES_IV.md` объявляет гейты листов реализации (все листы спецификации)
CHECK: python3 -W ignore -m models_v2.s18.iv_spec_chk --gates
EXPECT: «gates ok», код 0
EVIDENCE: `gates ok объявлено 20, в спецификации 20 []`, rc 0 (02:26)

## G14 — только чтение: `--all` не меняет файлов; CHECKPOINT, ALL_TRIALS, rck.parquet = снимку до работы
CHECK: python3 -W ignore -m models_v2.s18.iv_spec_chk --all; shasum -a 256 docs/otchety/harj_x1/CHECKPOINT.json docs/otchety/harj_x1/ALL_TRIALS.csv data/regen/harj_struct/R/rck.parquet
EXPECT: «readonly ok», код 0; sha = снимку
EVIDENCE: `readonly ok`, rc 0; d54c306cad9d0d05…, 118cf94d0fdfa75d…, 97d6fff21834f09e… = снимку 01:56:35 (02:25)

## G15 — запись только в своём владении
CHECK: find docs models_v2 tests data/regen .claude -newer <sp>/iv/marker_start.txt -type f
EXPECT: только файлы владения этого листа
EVIDENCE: мои — 6 файлов владения (`iv_spec_chk.py`, `R_OPTIMALITY.md`, `S_IV_SPEC.md`, `GATES_IV.md`, `GATES_IV_SPEC.md`, `NSR3_CANDIDATES.md`). Кроме них новее метки: `docs/resheniya/resheniya.md` (журнал, пишет дирижёр), `docs/otchety/harj_struct/G1_AUDIT.md`, `GATES_G1_AUDIT.md` (параллельный архитектор Г1, сообщение дирижёра 01:55), `.claude/audit/*` (хук). Этим листом не писались: команд записи в них нет; командой авторство не доказывается — ручной гейт в этой части (02:25)

## Часть 2. Гейты листов реализации
Объявлены в `GATES_IV.md` (по `S_IV_SPEC.md` разд. 11); закрываются исполнителями листов. Закрыто 0 из 20.
