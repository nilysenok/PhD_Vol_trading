# W15-SV — гейты стадии спецификации (вариант 03: раздельное обучение на положительной и отрицательной полудисперсии; Ж-300)

Команда SV (`arhitektor`), 19.11.2026, 16:39 по `date` — гейты записаны до первой строки кода и до первого запуска (mtime первой версии 16:40:02); EVIDENCE дописаны 16:57. Формат `"v": "wsv-gates-1"`. Задание — `docs/zadaniya/2026-11-19_w15_paket.md` (Общее W15, «После этапа 0», раздел 3, указание SV); блок — Ж-300 `docs/zadaniya/2026-11-19_harj_10_proverok_blok.md`, третий пункт. Карта — `W15/KARTA_01_05.md` разд. 03; основа — `W15/OSNOVA.md`.

Стадия: спецификация, доказательство, код, проверки на синтетике и seeds разработки. `--freeze`, `--admit`, `--run` не запускались (фиксацию и допуск делает координатор); новые ряды на реальной RV не считались (ни подгонки, ни QLIKE на 2198 датах). Реальные Y, Y⁺, Y⁻ читались только для тождеств склада и сверки с V2. **Остановка — «спецификация готова к фиксации».**

Seeds — `W15/SV/SEEDS.md` (объявлены 16:40:13, до первого запуска кода команды 16:45:55): разработка 84300…84399, тесты (тестировщик) 85300…85399. Диапазон 95300…95399 (допуск) мне запрещён и не запускался.

Пороги допуска (объявлены здесь до первого запуска синтетики, не подбирались): A-B8 и A-B8w ≤ 0,50 %; A-NZ — доля выигрыша оракула на конечном F ≥ 0,40 и QLIKE(main) < QLIKE(W9) в мире EFF (база, оракул, знаменатель и формула доли — `CARD.md` разд. 8); A-DEN — (q̄_W9 − q̄_orc)/q̄_W9 ≥ 1 %; A-F — F > 0 и конечен.

Выводы прогонов — scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/sv/out/`: итоговые `pre_fin.txt` (16:55:48), `smoke_fin.txt` (16:56:01), `lock-test_fin.txt` (16:56:15), `check_fin.txt` (16:56:18), `wcheck_fin.txt` (16:56:20); первые прогоны разработки — `data_check1.txt` (16:46:21; до него запись склада отказана: перестановка знаков нарушала Y на 1905 датах — исправлено), `data_v2_1.txt`, `data_pit_1.txt` (16:46), `wcheck1.txt` (16:48:46), `pre1.txt` (16:51:44, падение мутанта level на пустом месяце), `pre2.txt` (16:52:13, reg и scan FAIL), `smoke1.txt` (16:52:52), `lock1.txt` (16:53:35, нет RISKS.md), `lock2.txt` (16:54:10). sha на момент закрытия (16:56): `wsv_data.py` f4321738…, `wsv_model.py` f577275f…, `wsv_walk.py` 39df65a6…, `wsv_syn.py` 3101178f…, `wsv_chk.py` b59fe65a…, `wsv_adm.py` 894368a9…, `CARD.md` 04566584…, `DIFF.md` ceee40d0…, `REG.json` b0eb8483…, `RISKS.md` 709404d6…, `SEEDS.md` 9bf592be… (`GATES.md` меняется этой записью).

Реестр: **закрыто 16 из 16** (G16 — исправление дефекта D1, 19.11 17:53–17:56).

## Гейты

G1 — точное отличие (`DIFF.md`): предшественники V2 S1/S3 (`hv2_dec`), склад V2 `m10_daily`, `a_asym` (W12-DX), rs_plus/rs_minus признаков K2/K3; вывод о дубле с доказательством.
CHECK: `grep -n "^## " docs/otchety/harj_struct/W15/SV/DIFF.md` и `grep -n "Вердикт" docs/otchety/harj_struct/W15/SV/DIFF.md`
EXPECT: разделы «Формула», «Свойство», «Леммы», «Предшественники», «Вердикт» есть.
EVIDENCE: 16:56 — `7:## 1. Формула (основной ряд W15-SV1)`, `21:## 2. Свойство среднего множителя на конечном прогнозе (после обрезки)`, `29:## 3. Леммы …`, `39:## 4. Предшественники и чем отличается`, `52:## 5. Тождество склада`, `56:## 6. Контроли`, `61:## Вердикт` («Не точный дубль… Принцип не новый»). Закрыт.

G2 — карточка до кода (`CARD.md`).
CHECK: `grep -n "^## " docs/otchety/harj_struct/W15/SV/CARD.md`; mtime CARD (первая версия) против первого `wsv_*.py`
EXPECT: разделы «Формула», «Входы», «Порядок операций», «Ряды», «Синтетика», «Условия допуска», «Диагностика» есть; CARD раньше кода.
EVIDENCE: 16:56 — `9:## 0. Раскрытие просмотра`, `17:## 2. Формула (3 ряда)` (перечень рядов main/abl/ctrl), `28:## 3. Входы (пути, sha256)`, `39:## 4. Время выпуска, окна, штраф, нейтральная точка`, `45:## 5. Ранние даты и пропуски`, `51:## 6. Фактический порядок операций (нормировка и обрезка)`, `54:## 7. Основное сравнение и контроль механизма`, `60:## 8. Синтетика и условия допуска …` (условия — таблица; «Диагностика (не условия)» — отдельный абзац), `79:## 9. Проверки до фиксации`, `107:## 10. Строки для плана статистика`, `115:## 11. Решения и вопросы`. Первая версия CARD — 16:44:04, первый модуль `wsv_data.py` — 16:45 (запуск 16:45:55). Правка после кода — только уточнение перестановки (r = 0) и разд. 9, записано в шапке CARD. Закрыт.

G3 — `SEEDS.md` до первого запуска; допуск только в объявлении.
CHECK: `grep -rhoE '\b8[45]3[0-9]{2}\b'` по `models_v2/s18`, `tests`, `docs/otchety/harj_struct` (до записи кода); `grep -n "953[0-9][0-9]" models_v2/s18/wsv_*.py`
EXPECT: 84300…85399 — только в своих файлах; 953xx — только `CFG["admit"]` и проверка `_seeds_ok`.
EVIDENCE: 16:40 — вхождения только в `W15/SV/GATES.md`, `SEEDS.md`; 16:56 — `wsv_adm.py:25` (`CFG["admit"]`), `:148` (`_seeds_ok`), `:159` (текст отказа); ни один запуск seeds 953xx не использовал (`--lock-test` проверяет отказ боевого пути при чужих seeds). SEEDS.md 16:40:13 < первый запуск 16:45:55. Закрыт.

G4 — склад Y⁺/Y⁻ на всех сессиях (только scratchpad); тождества.
CHECK: `python3 -W ignore -m models_v2.s18.wsv_data --check` (и шаг `store` в `--pre`)
EXPECT: `OK`, rc 0.
EVIDENCE: 16:46:21 `data_check1.txt` и 16:55:48 `pre_fin.txt`, rc 0 — `склад SV: сессий 3124 (2014-06-02…2026-11-10), баров 165265; Y⁺ + Y⁻ = Y: max отн. 2.65e-16 (допуск 1e-12), побитно на 1924 из 3124; перестановка: max отн. 4.14e-16; баров r = 0: 3325`; `склад scratchpad = пересборке побитно: True`; `rck: пар 2198; дат t⁺ и d вне склада 0; rv склада на t⁺ = rv rck побитно: True`; `OK`. Первая попытка 16:45:55 — запись отказана тождеством (перестановка включала бары с r = 0) — исправлено до проверок. QLIKE не считался. Закрыт.

G5 — сверка с V2/R2T и PIT склада.
CHECK: `python3 -W ignore -m models_v2.s18.wsv_data --check-v2` и `--check-pit`
EXPECT: `OK`.
EVIDENCE: 16:46:32, rc 0 / 0 — `V2: rv ↔ rv на 2944 общих датах: побитно 2944`, `yp ↔ rs_pos … побитно 2944`, `ym ↔ rs_neg … побитно 2944`, `дат склада SV ≤ 2026-02-27 нет в V2: 0; дат V2 нет в складе SV: 0; дат SV после конца V2: 180`; PIT: 4 даты s*, `строки ≤ s* побитно: True; строка s*+1 изменилась: True`. R2T — согласование V2 по схеме T, к S не применялось (S не прошла V13) — `DIFF.md` разд. 4. Закрыт.

G6 — PIT на рабочем пути.
CHECK: `python3 -W ignore -m models_v2.s18.wsv_chk --pre` (шаг `pit`)
EXPECT: `pit: ok`
EVIDENCE: 16:55:48 `pre_fin.txt` — d* 2021-06-08, 2024-01-08, 2026-07-14: `3 ряда ≤ d* побитно при порче будущих целей (5 полей), W9 и x: True`; порча пары пула меняет месяц: Y⁺ (SV1), Y (SV1d), Y⁺_π (SV1p), W9, x — True; `мутант пула «закрыто + 1» отказан сторожем: True` × 3; `pit: ok`. Выбора λ нет (одна точка). Закрыт.

G7 — нейтральное вложение и леммы.
CHECK: `--pre` (шаги `nest`, `lemma`)
EXPECT: `nest: ok`, `lemma: ok`
EVIDENCE: 16:55:48 — NULL и EFF × 3 ряда: `пустой пул → F = W9 побитно True; нулевые наклоны → F = W9 побитно True; Fp + Fm = F, F > 0: True`; `нетождественность SV1 ≠ SV1d: max |Δ ln A| = 0.458`; лемма 1: 4.4e-16 (SV1), 3.3e-16 (SV1p); лемма 2: 2.5e-16; `nest: ok`, `lemma: ok`. Закрыт.

G8 — свойство среднего множителя после обрезки, мутанты, F > 0.
CHECK: `--pre` (шаг `level`)
EXPECT: `level: ok`
EVIDENCE: 16:55:48 — 3 ряда × 2 мира: `max |mean_T A − 1|` ≤ 4.4e-16, `обрезанных строк T 0`; мутанты «нормировка по R» 3.91e-03…4.39e-02, «без нормировки» 1.48e-02…2.85e-02 (> 1e-6); `level: ok`. Закрыт.

G9 — синтетика разработки (`--smoke`, не допуск).
CHECK: `python3 -W ignore -m models_v2.s18.wsv_chk --smoke`
EXPECT: `smoke: ok`, rc 0
EVIDENCE: 16:56:01 `smoke_fin.txt`, rc 0 — `A-B8/A-B8w W15-SV1: B8 (seeds 84310…84314) = 0.032 %; среднее по 50 = 0.070 %; sd 0.096; групп по 5 > 0.50 — 0 из 10 [0.028; 0.118]`; `A-DEN [eff]: … относительный знаменатель 11.444 %`; `A-NZ [eff] W15-SV1: доля оракула 0.786 (sd по повторам 0.190); к W9 -8.99 %`; контроли SV1d / SV1p: доля −0.001 / −0.001; PROP — 0.905 у трёх; `smoke: ok`. Разработка, не D_M. Закрыт.

G10 — черновик ролей и скан команды.
CHECK: `--pre` (шаги `reg`, `scan`)
EXPECT: `reg: ok`, `scan: ok`
EVIDENCE: 16:55:48 — `reg: команда SV, строк 3; роли {'W15-SV1': 'main', 'W15-SV1d': 'abl', 'W15-SV1p': 'ctrl'}; card_sha256 = sha CARD.md: True; разбор регистратора волн: ok`; `scan: w1_guard.team_scan(SV): пусто` (строка W15 в таблице волн уже внесена инженером; откладывать не пришлось). Первые прогоны 16:52 — reg FAIL (card_sha256 не задан), scan FAIL (запись в путь без метки команды, запрещённый литерал в печати) — исправлено. Закрыт.

G11 — замок, эталон, единственность (временные пути).
CHECK: `python3 -W ignore -m models_v2.s18.wsv_chk --lock-test`; `ls docs/otchety/harj_struct/W15/SV/`
EXPECT: `lock-test: ok`, rc 0; нет FREEZE.json и ADMIT.*
EVIDENCE: 16:56:15 `lock-test_fin.txt`, rc 0 — без эталона отказ до замка (замок не записан); `повторный --freeze отказан`; замок до расчёта True; повтор при замке и результате, при одном замке — отказ до расчёта; подменённый sha `wsv_data.py` в эталоне — отказ до замка; исключение в середине — замок остался, повтор отказан; боевой путь с seeds разработки — отказ до замка; `боевые FREEZE.json, ADMIT.* существуют: нет`; `ls` W15/SV: CARD, DIFF, GATES, REG.json, RISKS, SEEDS. Закрыт.

G12 — `wsv_walk --check` до записи рядов.
CHECK: `python3 -W ignore -m models_v2.s18.wsv_walk --check`
EXPECT: `OK`, rc 0
EVIDENCE: 16:56:20 `wcheck_fin.txt`, rc 0 — NULL 84300 и EFF 84301 × 3 ряда: 75 активных месяцев, max |mean_T A − 1| ≤ 4.4e-16, Fp + Fm = F и F > 0: True; `OK`. Также `wsv_chk --check` 16:56:18 — rc 0, `check: ok`. Закрыт.

G13 — форма кода.
CHECK: `wc -l models_v2/s18/wsv_*.py`; `grep -c "__main__" models_v2/s18/wsv_*.py`
EXPECT: все ≤ 500; у модулей с CLI — 1.
EVIDENCE: 16:54 — adm 257, chk 277, data 243, model 81, syn 108, walk 242; `__main__`: chk 1, data 1, walk 1 (adm, model, syn — без CLI, 0). `run` — `w1_reg.require("SV", id)` первой строкой, отказ при существующем выходе; `wsv_data --write` — `require` до записи. Закрыт.

G14 — только чтение; каталог данных W15/SV не создан.
CHECK: печать «только чтение … True»; `ls data/regen/harj_struct/ | grep -c W15`
EXPECT: True везде; 0.
EVIDENCE: 16:56 — `только чтение … до и после равны: True` в pre_fin, smoke_fin, lock-test_fin, check_fin; `grep -c W15` → 0. Чужие файлы W15 (DR, BD, инженер, статистик) не открывались на запись. Закрыт.

G15 — `RISKS.md`.
CHECK: `grep -n "Просмотр\|## Риски" docs/otchety/harj_struct/W15/SV/RISKS.md`
EXPECT: оба раздела.
EVIDENCE: 16:56 — `5:## Просмотр (что из реальных данных читалось до регистрации)`, `17:## Риски (по классам …mutations.md)`. Закрыт.

G16 — дефект D1 (↺ CARD разд. 11): показатели уровня из того же применённого множителя на T; `--pre` level — из прохода. Записан 17:53 до прогонов.
CHECK: `python3 -W ignore -m pytest tests/test_s18_wsv_data.py tests/test_s18_wsv_model.py tests/test_s18_wsv_walk.py tests/test_s18_wsv_run.py tests/test_s18_wsv_adm.py tests/test_s18_wsv_gate_applied.py tests/test_s18_wsv_zz_guard.py -q`; `python3 -W ignore -m models_v2.s18.wsv_chk --pre`; `python3 -W ignore -m models_v2.s18.wsv_walk --check`
EXPECT: XPASS(strict) → failed ровно у 3 бывших xfail `test_s18_wsv_gate_applied.py` (сигнал тестировщику снять метки), остальные passed; `pre: ok` rc 0; `OK` rc 0.
EVIDENCE: 17:54 `pytest_d1.txt` — `3 failed, 80 passed`; все 3 — `[XPASS(strict)]`: `test_run_and_check_gates_see_applied_multiplier_mutant[a_clip_h_minus_mean]`, `[kT_primenen]`, `test_pre_sees_applied_multiplier_mutant[a_clip_h_minus_mean]`. 17:54 `pre_d1.txt`, rc 0 — level: max |mean_T A − 1| ≤ 4.4e-16 (применённый множитель прохода), обрезанных строк T 0; мутант clip(h − mean_T h) 7.19e-05…4.47e-03 (> 1e-6); `pre: ok`, только чтение True. 17:54 `wcheck_d1.txt`, rc 0 — `OK`. После правки CARD и `card_sha256` в REG.json — 17:55 `pre_d1b.txt`, rc 0: `reg: … card_sha256 = sha CARD.md: True`, `pre: ok`. sha: `wsv_walk.py` 946c8220…, `wsv_chk.py` b16847df…, `CARD.md` 071a0c27…. Закрыт.
