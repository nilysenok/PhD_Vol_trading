# W15-HW — гейты стадии спецификации (вариант 04: раздельное обучение на коротких и медленных движениях, Хаар; Ж-300)

Команда HW (`arhitektor`), 19.11.2026, 18:11:37 (mtime первой версии) — гейты записаны до первой строки кода и до первого запуска. Формат `"v": "whw-gates-1"`. Задание — `docs/zadaniya/2026-11-19_w15_paket.md` («Общее W15», «После этапа 0», раздел 3); блок — Ж-300 `docs/zadaniya/2026-11-19_harj_10_proverok_blok.md`, четвёртый пункт. Карта — `W15/KARTA_01_05.md` разд. 04; план — `W15/W15_STAT_PLAN.md` (строка 04: HW1 main, HWd abl kind retrain, HWp ctrl); схема пункта 03 — `W15/SV/CARD.md`, `models_v2/s18/wsv_*.py` (только чтение).

Стадия: спецификация, доказательство, код, проверки на синтетике и seeds разработки. `--freeze`, `--admit`, `--run` не запускаются (фиксацию и допуск делает координатор); новые ряды на реальной RV не считаются (ни подгонки, ни QLIKE на 2198 датах). Реальные энергии групп t⁺ читаются только для тождеств склада. **Остановка — «спецификация готова к фиксации».**

Seeds — `W15/HW/SEEDS.md`: разработка 84400…84499, тесты (тестировщик) 85400…85499. Диапазон 95400…95499 (допуск) мне запрещён и не запускается.

Пороги допуска (объявлены здесь до первого запуска синтетики, не подбираются): A-B8 и A-B8w ≤ 0,50 %; A-NZ — доля выигрыша оракула на конечном F ≥ 0,40 и QLIKE(main) < QLIKE(W9) в мире EFF; A-DEN — (q̄_W9 − q̄_orc)/q̄_W9 ≥ 1 %; A-F — F > 0 и конечен.

Выводы прогонов — scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/hw/out/`: итоговые `pre_fin.txt` (18:23:11), `dry_fin.txt` (18:23:12), `smoke_fin.txt` (18:23:31), `lock-test_fin.txt` (18:23:34), `check_fin.txt` (18:23:36), `wcheck_fin.txt` (18:23:37), `fitcopy_fin.txt` (18:23:38), `data_check-perm_fin.txt` (18:23:40), `data_check-pit_fin.txt` (18:23:45); первые прогоны — `data_write1.txt`, `data_check.1.txt`, `data_check-perm.1.txt`, `data_check-pit.1.txt` (18:16), `data_overlap1.txt` (18:16:30), `wcheck1.txt` (18:18:04), `fitcopy1.txt` (18:21:03), `pre1.txt` (18:21:25; reg FAIL — `card_sha256` ещё не задан, ожидаемо), `smoke1.txt`, `lock1.txt`, `check1.txt` (18:21:4x–18:21:53); `data_write2.txt` (18:22:27) — пересборка склада после переноса импорта `w12dx_feat` наверх (замыкание эталона), содержимое склада то же (`pre_fin` store: scratchpad = пересборке побитно). sha на момент закрытия: `whw_data.py` d4093780…, `whw_model.py` 7f46b5c1…, `whw_walk.py` 212ee36d…, `whw_syn.py` 5ec18b29…, `whw_chk.py` f01716b8…, `whw_adm.py` 4cc153e6…, `CARD.md` 77963bb8…, `DIFF.md` 66f56998…, `REG.json` 0938f5e2…, `SEEDS.md` 640b295f… (`GATES.md`, `RISKS.md` меняются этой записью).

Реестр: **закрыто 17 из 17**.

## Гейты

G1 — точное отличие (`DIFF.md`): предшественники V5 Spectral Energy (DCT, панель без SBER), DX G3 `c_20`, V2 схемы T/P, W1-A, AG; тождество «разбиение Хаара по уровням = RV на грубой сетке»; вывод о дубле.
CHECK: `grep -n "^## " docs/otchety/harj_struct/W15/HW/DIFF.md`
EXPECT: разделы «Формула», «Разложение», «Свойство», «Леммы», «Предшественники», «Вердикт».
EVIDENCE: 18:24 — `7:## 1. Разложение сессии` (тождество E_L = ¼·RV₄₀, E₁ = RV − ½·RV₂₀; почему J = 2), `23:## 2. Формула`, `35:## 3. Свойство среднего множителя…`, `41:## 4. Леммы`, `51:## 5. Предшественники…`, `62:## 6. Тождество склада`, `66:## 7. Контроли`, `71:## Вердикт` («Не точный дубль… Принцип не новый»). Закрыт.

G2 — карточка до кода (`CARD.md`): формула, время выпуска, входы с sha, окна, штраф, нейтральная точка, ранние даты и пропуски, перечень рядов, основное сравнение и контроль, порядок операций нормировки и обрезки, условия допуска и диагностика раздельно.
CHECK: `grep -n "^## " docs/otchety/harj_struct/W15/HW/CARD.md`; `stat -f "%Sm %N"` первой версии CARD и первого `whw_*.py`
EXPECT: все разделы есть; CARD раньше кода.
EVIDENCE: 18:24 — разделы 0–11 (`9:## 0. Раскрытие просмотра` … `118:## 11. Решения и вопросы`): формула и 3 ряда main/abl/ctrl (разд. 2), входы с sha (3), выпуск, окна, штраф, нейтральная точка (4), ранние даты и пропуски (5), порядок операций (6), сравнения (7), синтетика, условия допуска — таблица, диагностика — отдельный абзац (8). Первая версия CARD — mtime 18:14:00 (`stat` 18:14), первый модуль `whw_model.py` создан 18:14:30, первый запуск кода 18:16:02. После кода дописан только разд. 9 (числа) и `card_sha256`. Закрыт.

G3 — `SEEDS.md` до первого запуска; допуск только в объявлении.
CHECK: `grep -rnoE '\b8[45]4[0-9]{2}\b'` по `models_v2/s18`, `tests`, `docs/otchety/harj_struct` (до кода); `grep -n "954[0-9][0-9]" models_v2/s18/whw_*.py`
EXPECT: 84400…85499 — только в своих файлах (прежние вхождения — части дробей); 954xx — только `CFG["admit"]` и `_seeds_ok`.
EVIDENCE: 18:10 (до кода) — вне W15/HW вхождения только `S_AC_POWER.csv:15` (85421 — цифры дроби) и `W9_DX/REPORT.md:43`, `:77` (−2,84402, 0,084467… — цифры дробей); 18:24 — то же (`grep -rlE … | grep -v "W15/HW\|whw_"` → только эти 2 файла); `whw_adm.py:26` (`CFG["admit"]`), `:162` (`_seeds_ok`), `:173` (текст отказа). SEEDS.md 18:11:47 < первый запуск 18:16:02. Ни один запуск seeds 954xx не использовал (`--lock-test` проверяет отказ боевого пути при чужих seeds). ↺ резерв 84499 использован G17 (18:21) до записи назначения в SEEDS.md (дописано 18:21) — `SEEDS.md`. Закрыт.

G4 — склад энергий групп Хаара на всех сессиях (только scratchpad); тождества.
CHECK: `python3 -W ignore -m models_v2.s18.whw_data --check`
EXPECT: `OK`, rc 0: E_S + E_L = RV ≤ 1e-12 отн. на каждой сессии; сумма энергий 7 уровней = RV ≤ 1e-12; E_L = ¼·RV₄₀ ≤ 1e-12; rv склада = rv rck на 2198 t⁺ побитно; склад scratchpad = пересборке побитно.
EVIDENCE: 18:16:10 `data_check.1.txt` rc 0 и 18:23:11 `pre_fin.txt` (шаг store) — `склад HW: сессий 3124 (2014-06-02…2026-11-10), баров 165265; max отн.: E_S + E_L − RV 6.98e-16, Σ уровней − RV 7.00e-16, E_L − ¼RV₄₀ 2.22e-15, перестановка 7.10e-16 (допуск 1e-12); E_S + E_L = RV побитно на 166`; длины сессий 53 — 2888, 52 — 224, 41–49 — 12; `склад scratchpad = пересборке побитно: True`; `rck: пар 2198; дат t⁺ и d вне склада 0; rv склада на t⁺ = rv rck побитно: True`; `OK`. QLIKE не считался. Закрыт.

G5 — контроль перестановки баров в складе и PIT склада.
CHECK: `python3 -W ignore -m models_v2.s18.whw_data --check-perm` и `--check-pit`
EXPECT: `OK`: перестановка сохраняет набор доходностей (отсортированный, побитно) и RV (≤ 1e-12); порча баров после s* не меняет строк ≤ s*, строку s* + 1 меняет.
EVIDENCE: 18:23:40 `data_check-perm_fin.txt` rc 0 — `набор r каждой сессии побитно: True; отсутствующие слоты и дополнение = 0: True; E_S,π + E_L,π = RV: max отн. 7.10e-16; E_L изменена на 1.000 сессий`; `OK`. 18:23:45 `data_check-pit_fin.txt` rc 0 — s* 2019-03-12, 2022-02-24, 2023-05-17, 2026-05-20: `строки ≤ s* побитно: True; строка s*+1 изменилась: True`; `OK`. Закрыт.

G6 — пересечение входа с RV₂₀/RV, W1-A, AG (только входы дня d, цели t⁺ не читаются); сверка c_20 с кодом DX.
CHECK: `python3 -W ignore -m models_v2.s18.whw_data --check-overlap`
EXPECT: `OK`: RV − E₁ = ½·RV₂₀ DX ≤ 1e-12 на всех сессиях; печать R² входа φ на c_20, + W1-A ỹ, + AG ΔH.
EVIDENCE: 18:16:30 `data_overlap1.txt` rc 0 и 18:23:11 `pre_fin.txt` (шаг overlap) — `c_20 DX против ln(2(RV − E₁)/RV): сессий 3124, max |Δ| 2.00e-15`; `дат d 2198 (с ỹ 2198, с активным ΔH 1549); corr(φ, c_20) = 0.598`; R² φ_d: на c_20 0.357, + ỹ W1-A 0.358, + ΔH AG 0.362, только ΔH 0.001, только ỹ 0.003; `overlap: ok`. Цели t⁺ не читались. Закрыт.

G7 — PIT на рабочем пути.
CHECK: `python3 -W ignore -m models_v2.s18.whw_chk --pre` (шаг `pit`)
EXPECT: `pit: ok`
EVIDENCE: 18:23:11 `pre_fin.txt` — d* 2021-06-08, 2024-01-08, 2026-07-14: `3 ряда ≤ d* побитно при порче будущих целей (5 полей), W9 и φ: True`; порча пары пула меняет месяц: Y_L (HW1), Y (HWd), Y_L,π (HWp), W9, φ — True; `мутант пула «закрыто + 1» отказан сторожем: True` × 3; `pit: ok`. Выбора λ нет (одна точка). Закрыт.

G8 — нейтральное вложение и леммы.
CHECK: `--pre` (шаги `nest`, `lemma`)
EXPECT: `nest: ok`, `lemma: ok`
EVIDENCE: 18:23:11 `pre_fin.txt` — NULL и EFF × 3 ряда: `пустой пул → F = W9 побитно True; нулевые наклоны → F = W9 побитно True; Fl + Fs = F, F > 0: True`; `нетождественность HW1 ≠ HWd: max |Δ ln A| = 0.499`; лемма 1: 4.4e-16 (HW1), 3.6e-16 (HWp); лемма 2: 3.1e-16; `nest: ok`, `lemma: ok`. Закрыт.

G9 — свойство среднего применённого множителя после обрезки, мутанты, F > 0.
CHECK: `--pre` (шаг `level`)
EXPECT: `level: ok`
EVIDENCE: 18:23:11 `pre_fin.txt` — 3 ряда × 2 мира: `max |mean_T A − 1|` ≤ 3.3e-16 (применённый множитель прохода, `_applied`), `обрезанных строк T 0`; мутанты «нормировка по R» 4.50e-03…5.27e-02, «без нормировки» 2.84e-02…6.29e-02, clip(h − mean_T h) 4.13e-05…3.53e-03 (> 1e-6); `level: ok`. Закрыт.

G10 — синтетика разработки (`--smoke`, не допуск).
CHECK: `python3 -W ignore -m models_v2.s18.whw_chk --smoke`
EXPECT: `smoke: ok`, rc 0
EVIDENCE: 18:23:31 `smoke_fin.txt`, rc 0 — `A-B8/A-B8w W15-HW1: B8 (seeds 84410…84414) = 0.001 %; среднее по 50 = 0.042 %; sd 0.097; групп по 5 > 0.50 — 0 из 10 [-0.037; 0.098]`; `A-DEN [eff]: … относительный знаменатель 21.406 %`; `A-NZ [eff] W15-HW1: доля оракула 0.775 (sd по повторам 0.161); к W9 -16.58 %`; контроли HWd / HWp: доля 0.337 / 0.339; HW1 − HWd +0.438, HWp − HWd +0.001; PROP — 0.889 у трёх; `smoke: ok`. Совпадает с первым прогоном 18:21:41 `smoke1.txt` (детерминировано). Разработка, не D_M. Закрыт.

G11 — роли REG.json, скан команды и сухой прогон регистратора.
CHECK: `--pre` (шаги `reg`, `scan`); `python3 -W ignore -m models_v2.s18.w1_reg --wave W15 --dry-run HW`
EXPECT: `reg: ok`, `scan: ok`; сухой прогон rc 0.
EVIDENCE: 18:23:11 `pre_fin.txt` — `reg: команда HW, строк 3; роли {'W15-HW1': 'main', 'W15-HWd': 'abl', 'W15-HWp': 'ctrl'}; card_sha256 = sha CARD.md: True; разбор регистратора волн: ok`; `scan: w1_guard.team_scan(HW): пусто` (также `w1_guard --wave W15 --team HW` 18:22 — `team HW: ok`). 18:23:12 `dry_fin.txt` rc 0 — `сухой прогон HW: строк 3; n_base 1061, n_wide_base 3863 -> N 1091, N_wide 3923`; `10 отказов до записи, регистрация на копии, check, подмены; боевые файлы не тронуты: True -> ok`. Первый `--pre` 18:21:25 — reg FAIL (`card_sha256` pending до записи разд. 9). Закрыт.

G12 — замок, эталон, единственность (временные пути).
CHECK: `python3 -W ignore -m models_v2.s18.whw_chk --lock-test`; `ls docs/otchety/harj_struct/W15/HW/`
EXPECT: `lock-test: ok`, rc 0; нет FREEZE.json и ADMIT.*
EVIDENCE: 18:23:34 `lock-test_fin.txt`, rc 0 — без эталона отказ до замка (замок не записан); `повторный --freeze отказан`; замок до расчёта True; повтор при замке и результате, при одном замке — отказ до расчёта; подменённый sha `whw_data.py` в эталоне — отказ до замка; исключение в середине — замок остался, повтор отказан; боевой путь с seeds разработки — отказ до замка; `боевые FREEZE.json, ADMIT.* существуют: нет`; `ls` W15/HW 18:24: CARD, DIFF, GATES, REG.json, RISKS, SEEDS. Закрыт.

G13 — `whw_walk --check` до записи рядов; `whw_chk --check`.
CHECK: `python3 -W ignore -m models_v2.s18.whw_walk --check`; `python3 -W ignore -m models_v2.s18.whw_chk --check`
EXPECT: `OK` rc 0; `check: ok` rc 0
EVIDENCE: 18:23:37 `wcheck_fin.txt`, rc 0 — NULL 84400 и EFF 84401 × 3 ряда: 75 активных месяцев, max |mean_T A − 1| ≤ 3.3e-16, Fl + Fs = F и F > 0: True; `OK`. 18:23:36 `check_fin.txt`, rc 0 — `check: ok`, эталона нет (пишет координатор). Закрыт.

G14 — форма кода.
CHECK: `wc -l models_v2/s18/whw_*.py`; `grep -c "__main__" models_v2/s18/whw_*.py`
EXPECT: все ≤ 500; у модулей с CLI — 1.
EVIDENCE: 18:24 — adm 271, chk 295, data 309, model 78, syn 121, walk 252; `__main__`: chk 1, data 1, walk 1 (adm, model, syn — без CLI, 0). `run` — `w1_reg.require("HW", id)` первой строкой, отказ при существующем выходе; `whw_data --write` — `require` до записи. Закрыт.

G15 — только чтение; каталог данных W15/HW не создан.
CHECK: печать «только чтение … True»; `ls data/regen/harj_struct/W15/`
EXPECT: True везде; HW нет.
EVIDENCE: 18:23 — `только чтение … до и после равны: True` в pre_fin, smoke_fin, lock-test_fin, check_fin; `ls data/regen/harj_struct/W15/` 18:24 → BD, DR, SV (HW нет). Чужие файлы W15 (SV, DR, BD, HR, LB, инженер, статистик) на запись не открывались; таблицы оценки SV не читались. Закрыт.

G16 — `RISKS.md`.
CHECK: `grep -n "Просмотр\|## Риски" docs/otchety/harj_struct/W15/HW/RISKS.md`
EXPECT: оба раздела.
EVIDENCE: 18:24 — `5:## Просмотр (что из реальных данных читалось до регистрации)`, `18:## Риски (по классам …mutations.md)`. Раскрыто: среднее φ по всем сессиям 0,2371 (= средняя доля медленной группы в целях) напечатано `--check-perm` после записи карточки. Закрыт.

G17 — подгонка частей: копия `wsv_model` (импорт `wsv_*` запрещён сканом `w1_guard` — модуль другой команды той же волны) совпадает с ним побитно.
CHECK: `python3 -W ignore scratchpad/w15/hw/fitcopy.py`
EXPECT: fit, combine, split HW = SV побитно на синтетике (3 набора); печать `fitcopy: ok`.
EVIDENCE: 18:23:38 `fitcopy_fin.txt`, rc 0 — наборы (n 700, p 2), (1500, 2), (900, 3): `fit, combine, final, split побитно: True` × 3; `fitcopy: ok`. Скрипт — `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/hw/fitcopy.py` (seed 84499). Закрыт.
