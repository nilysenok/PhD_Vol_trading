# W12-ME — гейты стадии спецификации (роль B, Ж-291 разд. 8)

Разработчик ME, 17.11.2026, по `date`. Формат `"v": "wme-gates-1"`. Задание — `docs/zadaniya/2026-11-17_w12_paket.md` («Общее W12», «Разделы A, B, C»); блок — Ж-291 `docs/zadaniya/2026-11-17_harj_struct_abc_blok.md` разд. 0–2, 6, 8, 11–15, 18, 22. Стадия: DIFF, CARD, код, проверки на синтетике и seeds разработки. `--admit`, `--run`, регистрация не запускались; на реальной RV новые ряды не считались. Остановка — «спецификация и код готовы к фиксации».

Порядок (раскрыто): черновики `wme_data`, `wme_model`, `wme_walk` (16:46–16:53) и разведка на синтетике (seeds 74000–74020: время прохода, выигрыш оракула) — **до** записи DIFF (16:55), SEEDS (16:56), CARD (16:57); формулы и пороги CARD после этого не менялись по результатам процедуры; сетка ME1u изменена до CARD (RISKS разд. 1).

## G1 — seeds объявлены, без пересечения
CHECK: `grep -rnoE '\b74[0-9]{3}\b'` и `'\b65[0-9]{3}\b'` по `docs/otchety/harj_struct/W*/*/SEEDS.md`, `W*/GATES*.md`, `W*/*/GATES*.md`, `tests/`, `models_v2/s18/`, `W12/`; `stat` SEEDS.md
EXPECT: 74000…74999 — нет; 65000…65999 — только 65536 (исключён); SEEDS.md раньше `--pre`
EVIDENCE: 16:5x — 74xxx: совпадений нет; 65xxx: только 65536 (`tests/test_gl3_r6b_g8.py:89`, `tests/test_progon_sobol_v5.py:203-204`, константа 2¹⁶) — исключён (`wme_chk._ADM`, assert). SEEDS.md 16:56:00; первый `--pre` 17:01 (pre_1.txt 17:01:46). Seeds 74000–74020 использованы до SEEDS.md — записаны в SEEDS.md «уже использованы». Закрыт.

## G2 — DIFF: ближайшие аналоги, четыре вещи, отличие, нет точного дубля
CHECK: `grep -c "^| " docs/otchety/harj_struct/W12/ME/DIFF.md`; `grep -n "^## \|Итог" DIFF.md`
EXPECT: таблица ≥ 12 аналогов (S-A1, S-A0, S-A2/S-RA2, C-K, К2/AL/AC, TA, L, I, J, H, W1-B/E, HARNet, DX G2); вывод «точного дубля нет» с причинами
EVIDENCE: 17:0x — 15 строк таблицы (13 аналогов + шапка); разделы 1–4; «Итог: точного дубля нет. Ближайший аналог — S-A1 …»; ME1a названа «контроль, не новый метод». Закрыт.

## G3 — CARD: граф, где HAR-J, что обучает ML, формула, ряды/роли, гибридность контроля, таблица допуска
CHECK: `grep -n "^## \|^### " docs/otchety/harj_struct/W12/ME/CARD.md`
EXPECT: разделы 1 (граф, какую HAR-J заменяем), 2 (формула, x, ограничения, выходная часть, итог, слои), 3 (ряды ≤ 4, степень гибридности), 4 (обучение, выбор λ, ансамбль, fallback, стоимость), 5 (PIT), 6 (диагностика, классы итога), 7 (миры, таблица «проверка → порог → статус → следствие»)
EVIDENCE: 17:0x — разделы 1–8 присутствуют; таблица допуска — 10 строк (5 обязательных + pre, 4 диагностических). Закрыт.

## G4 — `--pre`: вложение, независимая запись, градиенты, gate, PIT боевого пути, мутанты, скан, REG, только чтение
CHECK: `OMP_NUM_THREADS=4 python3 -W ignore -m models_v2.s18.wme_chk --pre`
EXPECT: rc 0, последняя строка `pre: ok`
EVIDENCE: 18.11 04:54:34–04:55:19 (стадия 2, после правки `scales`, sha `wme_model.py` d272ef22…; CARD.md ещё без строки S4), rc 0 — `scratchpad/w12/me/pre_4.txt`: inputs, nest, indep, grad, pit, scan, reg — ok; «только чтение … равны: True; 45 с»; `pre: ok`. `diff pre_3.txt pre_4.txt` (17.11 18:55, sha 8f2880… → 18.11) — отличаются только 4 строки времени (indep 4 → 0 с, grad 1 → 0 с, pit 57 → 43 с, итог 64 → 45 с); все числа проверок равны. `FILES_FIX` в `wme_chk` — только список путей для замка (`_shas()`), с зафиксированными sha не сравнивается. Закрыт (см. S4: после строки «↺» в CARD.md `card_sha256` REG.json не совпадает — reg упадёт до обновления REG.json владельцем).

## G5 — `--lock-test`: замок до расчёта, единственность, исключение в середине
CHECK: `OMP_NUM_THREADS=4 python3 -W ignore -m models_v2.s18.wme_chk --lock-test`
EXPECT: rc 0, `lock-test: ok`; боевые ADMIT.* не существуют
EVIDENCE: 18.11 04:55:31–05:21 (после правки, sha d272ef22…), отвязанный процесс, `scratchpad/w12/me/lock_3.txt`: «замок ADMIT.lock записан до расчёта», «после исключения замок остался, результата нет, повтор отказан: True», «первый допуск rc 1 [внутренний допуск на 5 seeds lock — ожидаемо, как в lock_2]; замок до расчёта True; … боевые ADMIT.json, ADMIT.lock существуют: False», «только чтение … True; 1547 с», `lock-test: ok` (по коду `main` строка `ok` печатается тогда и только тогда, когда rc 0; код возврата отвязанного процесса отдельно не записан — запись `echo >>` отказана хуком). `diff lock_2.txt lock_3.txt` — отличается одна строка: время 2491 → 1547 с; все числа условий равны. `ls W12/ME` — ADMIT.* нет; `scratchpad/w12/me/lock` пуст. Закрыт.

## G6 — `--smoke`: условия допуска исполнимы на seeds разработки (не допуск)
CHECK: `OMP_NUM_THREADS=4 python3 -W ignore -m models_v2.s18.wme_chk --smoke`
EXPECT: печать A-B8/A-B8w (ME1, ME1a), A-NZ/A-MV (ME1), диагностика; итог `smoke: ok` или FAIL с конкретной причиной (результат записывается как есть, пороги не меняются)
EVIDENCE: smoke не повторялся (указание владельца «не дублировать», задание 18.11). Версия v1 штрафа — `scratchpad/w12/me/smoke_1.txt` (17.11, FAIL syn: A-NZ/A-MV). Версия v2 (sha 8f2880…, до правки `scales`) — `scratchpad/w12/me/smoke_2.txt` (18.11 03:09): A-B8 ME1 0.203 %, ME1a 0.118 %; A-B8w ME1 0.132 %, ME1a 0.039 %; A-NZ/A-MV [mem] ME1 доля оракула 0.588, месяцев θ ≠ 0 0.79, движение логитов 1.00, sd 0.0254; «только чтение … True; 27186 с»; `smoke: ok`. Применимость к коду после правки: S2 — `scales`, θ̂ всех подгонок, λ*, ln F побитно равны (seeds 74000, 74200; и s всех 600 видов прохода); S3 — sha(ln F, θ) полных проходов ME1, ME1a, ME1u seed 74000 равны до и после; G4, G5 — выводы `--pre` и `--lock-test` совпадают с прежними во всех числах. Закрыт (по выводу v2 и побитной сверке, без повтора).

## G7 — `wme_walk --check` до записи рядов (нулевой мир 74000, только чтение)
CHECK: `OMP_NUM_THREADS=4 python3 -W ignore -m models_v2.s18.wme_walk --check`
EXPECT: rc 0, `OK`
EVIDENCE: 18.11 05:24–05:31 (после правки, sha d272ef22…), отвязанный процесс через `scratchpad/w12/me/rc_run.py` (печатает код возврата), `scratchpad/w12/me/wcheck_2.txt`: «ряды W12-ME не записаны — нулевой мир seed 74000; реальная RV не читается»; ME1 — активных месяцев 75, θ = 0 при включении 54, ок True; ME1a — 75, 37, True; ME1u — 75, 0, True; `OK`; `rc 0`. Совпадает с `wcheck_1.txt` (18.11 03:19, sha 8f2880…) построчно. Закрыт.

## G8 — изоляция: прежние волны и инфраструктура не изменены; свои файлы — только во владении
CHECK: `python3 -W ignore scratchpad/w12/me/tree_check.py` (blob sha1 рабочего дерева против `harj-x1` d137ab4d, `models_v2/s18`, `docs/otchety/harj_struct`)
EXPECT: изменены только 3 файла инженера (`w1_eval_cfg.py`, `w1_guard.py`, `w1_reg_w2.py`); новые вне W12 и wme_/wag_/wrk_/w12dx — нет; мои — 5 модулей `wme_*` и файлы `W12/ME/`
EVIDENCE: 17:0x — `tracked 1175; changed or missing 3: [w1_eval_cfg.py, w1_guard.py, w1_reg_w2.py]` (правка инженера, `KONTEKST.md` разд. 1); новых вне W12/своих префиксов — `[]`; мои — CARD, DIFF, REG.json, RISKS, SEEDS, wme_chk/data/model/syn/walk. Закрыт.

## G9 — реальная RV t⁺ не читается вне `run` / проверки записанных рядов
CHECK: `grep -n '"rv"' models_v2/s18/wme_*.py`
EXPECT: единственное чтение колонки rv — `wme_data.target()` (вызывают `wme_walk.run` после `w1_reg.require` и `wme_walk.check` только при записанных рядах)
EVIDENCE: 17:0x — `wme_data.py:126` (target); `wme_chk.py:143` — ключ словаря дневного ряда (RV сессий как вход), не цель. Закрыт.

## Реестр
закрыто 5 из 9 (G1, G2, G3, G8, G9); pending: G4–G7; ABANDON: 0

# Стадия диагностики обучаемости (18.11.2026, задание `docs/zadaniya/2026-11-18_w12_me_diag_zadanie.md`, стадия 1)
Разработчик ME, гейты записаны 18.11 03:48 по `date` (после запуска `diag_learn_full.py` 03:19:54, до записи `DIAG_LEARN.md`; раскрыто). Параллельно, 03:20–03:29, работал другой процесс той же роли (`diag_learn.py`, строка SEEDS.md 03:20:55); его вывод здесь не используется. Пути `scratchpad/…` — `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/…`. Документ — `W12/ME/DIAG_LEARN.md`; сверка чисел документа с выводами — `scratchpad/w12/me/diag_doc_chk.py` (все десятичные числа раздела должны быть в файлах «Источник:» раздела; оценки помечены «≈»).

## D0 — seeds диагностики записаны до запуска; только 74800…74803; проверочные не использованы
CHECK: `grep -n "74800…74803" docs/otchety/harj_struct/W12/ME/SEEDS.md`; `grep -noE "\b(65[0-9]{3}|81[0-9]{3})\b" scratchpad/w12/me/diag_learn_full.py scratchpad/w12/me/diag_learn_p2.py`; `head -2 scratchpad/w12/me/diag_learn_full.txt`
EXPECT: строка SEEDS со временем 03:13:32 (раньше запуска 03:19:54); 65xxx/81xxx в скриптах — нет; sha v1 502302…, v2 8f2880… в шапке вывода
EVIDENCE: 04:16 — `SEEDS.md:28` «74800…74803, записано 18.11.2026 03:13:32 MSK»; запуск 03:19:55 (`diag_learn_full.json` started), p2 — 03:46:03; grep 65xxx/81xxx по `diag_learn_full.py`, `diag_learn_p2.py`, `diag_learn_sum.py` — совпадений нет (rc 1); шапки `diag_learn_full.txt` и `diag_learn_p2.txt`: v1 502302702673f683, v2 8f2880b39fbff66f. Закрыт.

## D1 — пункт 1: таблица v1 рядом с v2 (smoke №1/№2): B8 (5, 50), доля оракула mem, мир HAR-J, стресс — ME1, ME1a, ME1u
CHECK: `python3 -W ignore scratchpad/w12/me/diag_doc_chk.py` (раздел 1 — источник `smoke_1.txt`, `smoke_2.txt`)
EXPECT: раздел 1: не найдено 0; строки ME1, ME1a, ME1u для нулевого мира, mem, har, stress
EVIDENCE: 04:16, rc 0 — «раздел 1: чисел 54, сверено 54, не найдено 0»; таблица: нулевой (B8 5 и 50), память (доля, к F⁰, R², движение, sd), HAR-J, стресс — колонки ME1 v1/v2, ME1a v1/v2, ME1u. Ограничение проверки: число ищется в файлах-источниках раздела, его место в файле не проверяется. Закрыт.

## D2 — пункт 2: точная функция штрафа до и после (формула, файл:строка обеих версий, s_i на пуле)
CHECK: `python3 -W ignore scratchpad/w12/me/diag_doc_chk.py` (раздел 2: ссылки `файл:строка` — фрагмент на этой строке; числа s_i — из `diag_learn_full.txt`)
EXPECT: раздел 2: ссылок ≥ 4, неверных 0; не найдено 0
EVIDENCE: 04:16, rc 0 — «раздел 2: чисел 90, сверено 90, не найдено 0; ссылок код 14, неверных 0» (v1 :131, :133, :134, :138; v2 :73, :106, :108–:111, :150, :153, :154, :158); s_i на всех парах и на пулах 2020-08, 2023-06, 2026-11. Закрыт.

## D3 — пункт 3: почему действие штрафа на логиты в v1 ≈ 10³ сильнее относительно данных — градиенты и кривизна в θ = 0 и в оптимуме, (s_a)²/s_δ²
CHECK: `python3 -W ignore scratchpad/w12/me/diag_doc_chk.py` (раздел 3 — источник `diag_learn_full.txt`)
EXPECT: раздел 3: не найдено 0; есть 1/s² по блокам a5, a22, c, ρ v1 и v2 по λ, ‖∇Q‖ в θ = 0 и баланс ‖∇Q‖ = ‖∇штрафа‖ в оптимуме
EVIDENCE: 04:16, rc 0 — «раздел 3: чисел 74, сверено 74, не найдено 0; оценок «≈» 2»; есть 1/s² (a5 966.3, a22 5227.1, c 60.4), ρ и сжатие v1/v2 по λ, ‖∇Q(0)‖ по блокам, KKT в оптимуме (a5: 8.6e-04 = 8.6e-04 v1; 5.8e-05 ≈ 5.7e-05 v2). Закрыт.

## D4 — пункт 4: фактические веса памяти (после softmax) и конечный F по месяцам, sd(ln F_ME1 − ln F_ME1a), ln F относительно ln F*
CHECK: `python3 -W ignore scratchpad/w12/me/diag_learn_sum.py > scratchpad/w12/me/diag_learn_sum.txt` (после завершения обоих прогонов); `python3 -W ignore scratchpad/w12/me/diag_doc_chk.py` (раздел 4)
EXPECT: свод печатает 4 seeds (74800…74803), «готово»; раздел 4: не найдено 0
EVIDENCE: 04:12, `diag_learn_sum.py` rc 0: «источники: diag_learn_full.json (seeds P [74802, 74803]); diag_learn_p2.json (seeds P [74800, 74801])», «== мир mem, seeds [74800, 74801, 74802, 74803]» и то же для har, последняя строка «готово». 04:16, `diag_doc_chk.py` rc 0 — «раздел 4: чисел 187, сверено 187, не найдено 0». Закрыт.

## D5 — пункт 5: память против более свободной подгонки — контроли (мир HAR-J, стресс, контроль «c» с s_логитов = 1, ME1a v2 = ME1 с закреплёнными логитами и тем же штрафом δ, доля по направлению θ*), ответы о HAR-J 0,465/0,314 и ME1a 0,237 → 0,298
CHECK: `python3 -W ignore scratchpad/w12/me/diag_doc_chk.py` (раздел 5)
EXPECT: раздел 5: не найдено 0; явные ответы на оба вопроса
EVIDENCE: 04:16, rc 0 — «раздел 5: чисел 122, сверено 122, не найдено 0; оценок «≈» 1»; есть абзацы «Почему ME1 обгоняет ME1a в мире HAR-J…» и «Выросла ли ME1a от смены масштаба штрафа δ…»; контроли «c», бесшумные HAR-J и память, направление разности, стресс. Закрыт.

## D6 — пункт 6: итог — подтверждено / нет / открыто, без вывода о допуске
CHECK: `python3 -W ignore scratchpad/w12/me/diag_doc_chk.py` (раздел 6: нет «допуск пройден» / «допущен»); `grep -n "^## 6" docs/otchety/harj_struct/W12/ME/DIAG_LEARN.md`
EXPECT: раздел 6 есть; подпункты «подтверждено», «не подтверждено», «открыто»; `doc: ok`
EVIDENCE: 04:16 — `DIAG_LEARN.md:226` «## 6. Итог», :229 «Подтверждено:», :240 «Не подтверждено:», :244 «Открыто:»; `diag_doc_chk.py` — «раздел 6: чисел 37, сверено 37», слов о допуске нет, итог `doc: ok`, rc 0. Закрыт.

## D7 — только чтение: модули `wme_*`, документы W12/ME (кроме SEEDS, GATES, DIAG_LEARN) и выходы рядов не изменены
CHECK: `shasum -a 256 models_v2/s18/wme_*.py docs/otchety/harj_struct/W12/ME/{CARD.md,DIFF.md,REG.json,RISKS.md}`; `ls data/regen/harj_struct/W12/ME`
EXPECT: sha `wme_model.py` 8f2880…, `wme_walk.py` a1ccc5…, `wme_syn.py` f04b76…, `wme_data.py` 9ffc22…, `wme_chk.py` f95b62… (как до работы, 03:11); каталога выходов нет
EVIDENCE: 04:16 — wme_chk f95b6221b63b060b, wme_data 9ffc22aa86dff7b6, wme_model 8f2880b39fbff66f, wme_syn f04b7624e1873187, wme_walk a1ccc5730f660227: равны снятым в 03:11. CARD, DIFF, REG.json, RISKS — изменены 17.11 (`stat`, 16:55–18:53), их sha: e1648069…, 4eacae8b…, 9f63afdf…, 10049b56…. `ls data/regen/harj_struct/W12/ME` — «No such file or directory». Закрыт.

## Реестр стадии диагностики
закрыто 8 из 8 (D0–D7); pending: 0; ABANDON: 0. Стадия 2 (ускорение `scales`, гейты сверки и хронометража) в этот запуск не входит, её гейты не записаны.

# Стадия 2 — ускорение `wme_model.scales` (18.11.2026, то же задание, стадия 2)
Разработчик ME, гейты записаны 18.11 04:2x по `date`, до первой правки `wme_model.py`. Прежняя версия — `scratchpad/w12/me/v2/wme_model.py` (sha 8f2880b39fbff66f…, равна рабочей до правки). Правка — только `scales` (и её вызов в `View`); точность, допуски L-BFGS, итерации, сетка λ, старты не меняются. Порядок: S1 → S2 → S3 → G4, G5, G7 (G6 — без повтора smoke) → S4.

## S1 — объём правки: изменена только `scales` (и вызов в `View`)
CHECK: `diff scratchpad/w12/me/v2/wme_model.py models_v2/s18/wme_model.py`; `shasum -a 256` обоих
EXPECT: отличия только в теле `scales` / вспомогательной функции, которую она вызывает, и в докстроке модуля о `scales`; `fit`, `loss`, `penalty`, `_mem`, `filters`, константы — без изменений
EVIDENCE: 04:27, `diff` — 5 мест: докстрока модуля (строка 14, о `scales`); `import hashlib` (строка 22, нужна ключу кэша — сверх буквы «только scales», раскрыто); `_rms_jac` — аргумент `vectorize=True` (строка 98; вызывается только из `scales`); словарь `_S` (строка 102); `scales` — ключ sha256 входов вида (rl, ok, jl, ln RV_d, ln(1 + J_d), b_w, b_m) + n + функции `_mem`, `filters`, `_rms_jac`, при промахе — `_scales` (прежнее тело без изменений), возврат `.clone()`. `View`, `fit`, `loss`, `penalty`, `_mem`, `filters`, константы — без изменений. sha до 8f2880b39fbff66f554d168ee7eda3930c60bbbb9e58751d05f38ae93881571a, после d272ef22e7157bfb3ca629a424f2f52bff831a1639404f4c6850b89c4adb1279; 226 строк. Закрыт.

## S2 — побитная сверка: `scales` всех построенных видов, θ̂ всех подгонок (блоки и финал), ln F месяца — новая против прежней
CHECK: `python3 -W ignore scratchpad/w12/me/s2_dump.py old` и `… new` (отдельные процессы; прежняя версия подставляется из копии в `sys.modules` только в своём процессе), затем `python3 -W ignore scratchpad/w12/me/s2_cmp.py`
EXPECT: нулевой мир seed 74000 и мир памяти seed 74200, 3 активных месяца каждый, ME1, ME1a, ME1u: число видов, подгонок и строк одинаково; `tobytes()` равны у каждого s, каждого θ̂ (все старты, все блоки и λ), λ*, ln F и sd ансамбля; итог `bitwise: ok`. При любом расхождении — стоп и доклад, допуск не объявляется
EVIDENCE: 04:27–04:29, `s2_dump.py old` (sha 8f2880…, `s2_dump_old.txt`) и `s2_dump.py new` (sha d272ef…, `s2_dump_new.txt`), rc 0; `s2_cmp.py` rc 0 (`s2_cmp.txt`): месяцы 2020-08-03, 2023-10-02, 2026-11-02; «видов 137 (n от 6 до 2198), подгонок 176 (θ стартов 528), месяцев×вариантов 18; сверено побитно: s, вход вида, θ̂, fun, nit, gnorm, λ*, w, G, θ, ln F, sd, dlnC, dh»; месяцев с θ ≠ 0 — 14 из 18 (все 9 мира памяти; ME1 нулевого мира — 2026-11-02); «расхождений 0», `bitwise: ok`. Дополнительно (кэш в `s2_dump new` даёт попадания на повторных пулах, поэтому векторизованный путь сверен отдельно без кэша): `s2_all.py` rc 0 (`s2_all.txt`) — все 600 видов полного прохода (75 активных месяцев × T_b, V_b, P, дни): «расхождений 0; max |Δs| 0.0e+00», `View.s` (через кэш) = прежней, `all-views bitwise: ok`. Закрыт.

## S3 — хронометраж одной реализации до и после
CHECK: `python3 -W ignore scratchpad/w12/me/timing_pass.py v2old ME1` и `… v2new ME1` (полный проход 106 месяцев, нулевой мир seed 74000; разложение View / fit); отдельно время одного `scales` на пуле 2023-06
EXPECT: время прохода и суммарное время View до/после — числами из вывода; число итераций L-BFGS до и после равно
EVIDENCE: метка `v2old`/`v2new` — только подпись: `timing_pass.py` с ней берёт рабочий модуль; `v2old` запущен 04:22 до правки (sha 8f2880…), `v2new` — 04:33 после (sha d272ef…). Проход ME1 (106 месяцев, seed 74000): `s3_before_ME1.txt` «проход 184 с; View 492 шт. 54 с; fit 696 вызовов … 130 с, итераций L-BFGS всего 312540»; `s3_after_ME1.txt` «проход 144 с; View 492 шт. 14 с; fit 696 вызовов … 130 с, итераций L-BFGS всего 312540». Реализация целиком (ME1 + ME1a + ME1u в одном процессе, как в smoke) `s3_real.py old|new`: `s3_real_old.txt` — ME1 182.9 с (View 53.0), ME1a 63.7 с (View 56.1), ME1u 344.0 с (View 66.0), «реализация … 590.7 с»; `s3_real_new.txt` — ME1 144.7 с (View 13.7), ME1a 8.9 с (View 1.3), ME1u 282.7 с (View 2.6), «реализация … 436.3 с»; итерации L-BFGS 312540 / 32348 / 1086968 и sha(ln F, θ) 0cd6854ac62e8ee2 / 6b5a8decb18a51d0 / 9e63ecde7e1ed007 — равны до и после. Одно `scales` без кэша (`s2_all.txt`, 600 видов): 67.6 → 19.0 с. В smoke и допуске пулы повторяются по всем seeds и мирам — `scales` считается один раз на пул; оценка для smoke (не замер, smoke не повторялся): ≈ −10⁴ с из 27 186 с. Закрыт.

## S4 — строка «↺» в CARD.md (разд. 4.6 «Стоимость») о правке и новых цифрах стоимости
CHECK: `grep -n "↺" docs/otchety/harj_struct/W12/ME/CARD.md`; `shasum -a 256 CARD.md`, `grep card_sha256 REG.json`
EXPECT: строка «↺ — что · откат: как (18.11)» с числами S3; если `card_sha256` в REG.json (вне владения) перестаёт совпадать — это выносится в отчёт как «требует решения», REG.json не правится
EVIDENCE: 05:32 — `CARD.md:68` «↺ — `wme_model.scales` ускорена 18.11 …» (разд. 4.6, числа из S3 и G5, откат — копия v2 sha 8f2880…). Записана после G4, G5, G7 (их прогоны шли при прежнем CARD — снимок «только чтение» включает CARD). sha CARD.md e1648069… → 1eebb2bc7c66f782…; `REG.json:4` card_sha256 = e1648069… — **не совпадает**: `wme_chk --pre` (проверка reg) теперь даст FAIL, пока владелец REG.json не обновит `card_sha256` на 1eebb2bc7c66f782fdb21415219bd379417acc0e4ff5dff1ec90e38af9ae4e54. REG.json не правился (вне владения). Закрыт по EXPECT; следствие — в «требует решения».

## Реестр стадии 2
закрыто 4 из 4 (S1–S4); G4, G5, G6, G7 — закрыты (18.11). Всего по файлу: G1–G9 9 из 9, D0–D7 8 из 8, S1–S4 4 из 4; pending: 0; ABANDON: 0. Открыто: `card_sha256` в REG.json после строки «↺» (S4) — повтор `--pre` даст FAIL reg до обновления REG.json.

# Стадия F — два дефекта тестировщика до фиксации (18.11.2026)
Разработчик ME, гейты записаны 18.11 06:02 по `date`, после правки кода (правки хирургические, порядок отступает от «гейты до правки» — раскрыто). sha до: `wme_walk.py` a1ccc5730f660227…, `wme_chk.py` f95b6221b63b060b…, `SEEDS.md` dc324cc3d5f56be6…, `RISKS.md` 10049b5640c4e4aa…, `GATES.md` d642813cb4143eac…; CARD.md не меняется (1eebb2bc7c66f782…).

## F1 — `wme_walk.check`: object-колонки сравниваются значениями, числовые — побитно
CHECK: `OMP_NUM_THREADS=4 python3 -W ignore -m pytest tests/test_s18_wme_walk.py -q -p no:cacheprovider`
EXPECT: единственный FAILED — `test_check_identical_saved_series_gives_no_alarm` с XPASS(strict); `test_check_saved_branch_alarms_on_tampered_column_bytes` и мутанты check — passed
EVIDENCE: 06:00, хук после правки (тот же файл тестов): «FAILED tests/test_s18_wme_walk.py::test_check_identical_saved_series_gives_no_alarm; 1 failed, 37 passed»; в F6 причина — «[XPASS(strict)] ДЕФЕКТ wme_walk.py:199 …». Правка: `check` — числовые/логические/датовые колонки (`dtype.kind` ∈ biufcmM) побитно с равенством dtype, object/строковые — поэлементно `type(p) is type(q) and p == q`. Закрыт (XPASS снимает тестировщик).

## F2 — `admit` (боевой путь `out == ADMIT`): отказ до замка без `FREEZE.json` или при любом расхождении sha (каждый файл `FILES_FIX` и замыкания отдельно), ничего не записано
CHECK: `python3 -W ignore scratchpad/w12/me/f_freeze.py` (временный каталог `scratchpad/w12/me/f_freeze/`, `ADMIT`/`LOCK` модуля переназначены туда; расчёт подменён заглушками; боевые файлы не трогаются)
EXPECT: отказ до замка: нет эталона; подмена sha одного файла files (wme_walk, RISKS); одного файла closure (cm_model, ленивый a_feat); выпавший и лишний файл замыкания; подмена в files при верном sha того же файла в closure (№ 192); v ≠ wme-freeze-1; честный эталон — admit rc 0; небоевой путь эталона не требует; боевые FREEZE/ADMIT.* не созданы; `F_FREEZE: ok`
EVIDENCE: 06:02, rc 0: 9 отказов до замка — «нет FREEZE.json»; «files: models_v2/s18/wme_walk.py sha изменён»; «files: …/RISKS.md sha изменён»; «closure: models_v2/s18/cm_model.py sha изменён»; «closure: models_v2/s18/a_feat.py sha изменён»; «closure: models_v2/s18/wme_model.py нет в эталоне»; «closure: …/nesushchestvuet.py нет в текущем дереве»; № 192 — «files: models_v2/s18/wme_walk.py sha изменён»; «формат ≠ wme-freeze-1» — каждый без замка и результата; «расхождений с эталоном сразу после записи: 0»; «честный эталон: admit rc 0, замок True, результат True»; «небоевой путь … эталон не требуется»; «боевые FREEZE.json / ADMIT.json / ADMIT.lock до False/False/False, после False/False/False»; `F_FREEZE: ok`. Закрыт.

## F3 — `--freeze`: формат `wme-freeze-1`, files = FILES_FIX и closure раздельно (вкл. a_feat), повтор и запись при ADMIT.* — отказ
CHECK: тот же `f_freeze.py` (функция `freeze` на временном пути; боевой `--freeze` не запускается)
EXPECT: строки «F3 эталон: v wme-freeze-1; files 11 (= FILES_FIX True); … a_feat в замыкании True», «повторный freeze — отказ», «freeze при существующем ADMIT.*: отказ True»
EVIDENCE: 06:02, rc 0: «F3 эталон: v wme-freeze-1; files 11 (= FILES_FIX True); closure 25; a_feat в замыкании True; cm_model True»; «F3 повторный freeze — отказ: FREEZE.json или ADMIT.* уже есть …», эталон после повтора не изменён; «F3 freeze при существующем ADMIT.*: отказ True». Закрыт.

## F4 — `--pre` после правок
CHECK: `OMP_NUM_THREADS=4 python3 -W ignore -m models_v2.s18.wme_chk --pre` (отвязанно, вывод `scratchpad/w12/me/pre_6.txt`)
EXPECT: inputs, nest, indep, grad, pit, scan, reg — ok; «только чтение … равны: True»; `pre: ok`. `--pre` sha файлов с эталоном не сверяет (reg — только `card_sha256` CARD.md, CARD не менялся) — эталон в коде обновлять не нужно
EVIDENCE: 06:02:15–06:03:12, `pre_6.txt`, `pre_6.err` пуст: inputs ok, nest ok, indep ok, grad ok, pit ok (49 с), «scan: … нарушений 0», reg ok (роли main/abl/ctrl), «только чтение … до и после равны: True; 51 с», `pre: ok`. Закрыт.

## F5 — `wme_walk --check`
CHECK: `python3 -W ignore -m models_v2.s18.wme_walk --check` (вывод `scratchpad/w12/me/check_f5.txt`)
EXPECT: ряды W12-ME не записаны — ветка нулевого мира seed 74000; три строки «ок True»; `OK`, rc 0
EVIDENCE: 06:02:15–06:09:52 (отвязанно, `check_f5.txt`, `check_f5.err` пуст): «ряды W12-ME не записаны — нулевой мир seed 74000»; ME1 — активных 75, θ = 0 при включении 54, ок True; ME1a — 75, 37, ок True; ME1u — 75, 0, ок True; `OK`. rc отвязанного процесса не снят: `main` печатает `OK` только при пустом списке и тогда возвращает 0. Ветка записанных рядов на реальных данных не исполнялась (рядов нет) — её покрывает F1. Закрыт.

## F6 — все тесты ME
CHECK: `OMP_NUM_THREADS=4 python3 -W ignore -m pytest tests/test_s18_wme_*.py -q -p no:cacheprovider`
EXPECT: «1 failed» — только `test_check_identical_saved_series_gives_no_alarm` [XPASS(strict)]; остальные passed / xfailed как до правки
EVIDENCE: 06:02:27, `pytest_f6.txt`: «FAILED tests/test_s18_wme_walk.py::test_check_identical_saved_series_gives_no_alarm», «[XPASS(strict)] ДЕФЕКТ wme_walk.py:199 …», «1 failed, 180 passed, 4 skipped in 48.59s» (skipped — медленные тесты под флагом окружения). Тесты допуска (`test_admit_*`, мутанты `ADMIT_MUT`, `test_shas_*`) — passed: проверка эталона включается только на боевом пути `out == ADMIT`. Закрыт.

## F7 — SEEDS.md и RISKS.md
CHECK: `grep -n "74900…74999" SEEDS.md`; `grep -n "wme_syn.py:63–65" RISKS.md`
EXPECT: строка тестов тестировщика 74900…74999 с временем 06:01:04 MSK и пометкой «уже использованы»; риск 10 о мире stress
EVIDENCE: 06:09, `SEEDS.md:29` «| тесты тестировщика (18.11, `tests/test_s18_wme_*.py`): 74900…74999 — записано 18.11.2026 06:01:04 MSK по `date`, **после** использования (фактически уже использованы …)»; `RISKS.md:21` «10. **Мир `stress` зависит от длины ряда** (… `wme_syn.py:63–65`) …». Закрыт.

## Реестр стадии F
закрыто 7 из 7 (F1–F7); pending: 0; ABANDON: 0. Отступления: гейты F записаны после правки кода; `wme_chk.py` 594 → 639 строк (предел 500 превышен и до правки, вынос — вне владения); проверка эталона только на боевом пути `out == ADMIT` (иначе существующий мутант `connected_not_checked` маскируется отказом по эталону). sha после: `wme_walk.py` c7974edfcd49f381…, `wme_chk.py` 75aa36c150a5f6bf…, `SEEDS.md` 6c4b904f893208a2…, `RISKS.md` b03b05e6042b3dbc…; CARD.md без изменений 1eebb2bc7c66f782…. Боевой `--freeze` ещё не запускался — его запускает координатор при фиксации, после последней правки любого файла из `FILES_FIX` (включая этот GATES.md).
