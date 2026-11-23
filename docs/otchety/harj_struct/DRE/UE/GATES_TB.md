# UE, задание Т-Б (тестировщик) — гейты тестов `tests/test_s18_due_syn*.py`

Записано до тестов 23.11.2026 15:2x MSK по `date`; EVIDENCE — 15:5x. Тестировщик Т-Б (не автор); seeds тестов — только 49400…49499; 49500…49694 не используются для данных (мирам, `evaluate`, `syn` они не передаются: сторож проверяется вызовами, которые отказывают до генерации — ловушка на `gen` / `KS` — и чистой функцией `guard`).
Команда: `OMP_NUM_THREADS=1 PYTHONPATH=tests:. python3 -W ignore -m pytest tests/test_s18_due_syn_world.py tests/test_s18_due_syn_stat.py tests/test_s18_due_syn_chk.py tests/test_s18_due_syn_pre.py -q -p no:cacheprovider --disable-warnings`.
Медленный (23 с, не > 60 с, но полного размера) — под `DUE_SLOW=1` (`test_scale_honest_conditions`). Мутанты — копии модулей в scratchpad `ut_b/`; нет якоря — RuntimeError (ошибка теста, не «поймано»). `DUE_DIAG=1` печатает причину поимки каждого мутанта.
Реальная RV не читается: `due_syn_pre.k_inputs` не запускается (читает сохранённые rv), `k_seeds` не запускается (считает мир с seed допуска 49690 при admit=True). Боевые `UE/FREEZE.json`, `ADMIT.*`, `REG.json`, реестр, ключи сверяются снимком до/после (№ 204 г), а не отсутствием.

## G1 — A-FP: неподвижная точка на путях выпуска (классы № 187, 198)
CHECK: `test_s18_due_syn_world.py::test_afp_honest[null|ue|rev|c]`, `::test_honest[truth|path]`
EXPECT: в мирах null, ue, rev, c: DRe^syn = DRe^gen, метка пути = ℓ, x пути = x^gen, RG^syn = RG^gen побитно; A-RG пуст; F конечен; |S| = 1548 и конечных x 1548; DRe мира ≠ архивному DRe (мир не читает архив)
EVIDENCE: 15:52 — все четыре мира True; DRe мира отличается от архивного более чем на 1000 строк (`c_path`); 207 passed

## G2 — истина согласована с путём выпуска и не на архивных параметрах
CHECK: `::test_honest[truth]`, `::test_honest[q]`
EXPECT: Y = μ·exp(−σ²/2 + σξ); μ = RG·exp(β*·x) (x NaN → RG), x (`ref_x`) и метка (`lab_oracle`) — независимые оракулы на пути выпуска; q показателей = QLIKE на S из массивов F, которые вернул `build` (№ 205); q_μ = QLIKE(Y, μ)
EVIDENCE: 15:52 — passed; в мирах ue / rev знак повышения совпадает со знаком β*, строк повышения > 200

## G3 — PIT генератора (треугольность)
CHECK: `::test_honest[pit]`, `::test_honest[state]`
EXPECT: ξ_j (j ≥ m) не меняет Y, μ, DRe^gen, RG^gen, x^gen, ℓ строк < m (μ, x — и строки m) побитно (m = 700, 1500); порча Y строки i не меняет состояние строк ≤ i и двигает x сессии d, пара которой — строка i
EVIDENCE: 15:52 — passed; порча сдвигает x не менее чем в двух из трёх проб (тест не слеп)

## G4 — оракул, доля, цена, B8: известные ответы, знаменатель по сценарию
CHECK: `test_s18_due_syn_stat.py::test_honest[share|null|ue|common|diag]`, `::test_syn_wiring_honest`, `::test_syn_real_worlds_equals_independent_aggregation`
EXPECT: share = (q̄_RG − q̄_x)/(q̄_RG − q̄_μ), знаменатель ≤ 0 → NaN и провал A-NZ; по сценарию, не по повтору (10/9 против среднего долей −0,6); пороги 0,40 / 0,50 (граничные 0,41 / 0,39, 0,49 / 0,51); B8 — первые 5, B8w — все; A-FP, A-RG, A-F, |S| в `_common`; оракул не видит Y; `syn` передаёт `admit`
EVIDENCE: 15:52 — passed (36 тестов файла)

## G5 — A-RG: возвращение к RG побитно; проверка ловит порчу ряда
CHECK: `test_s18_due_syn_world.py::test_arg_honest_and_catches_doctored_series`, `::test_arg_flags_copy_not_bitwise[*]`, `::test_honest_fp_rg`
EXPECT: на честном ряде `rg_bad` пуст; порча одной строки на 1e-12 в UE-x / UE-c / UE-k (вне повышения, вне S, на повышении) ловится; копия RG не побитная (подмена `due_rule.assemble`) попадает в `rg` записи реализации
EVIDENCE: 15:52 — passed

## G6 — сторож seeds и наборы CFG
CHECK: `test_s18_due_syn_chk.py::test_guard_honest`, `::test_cfg_honest`, `::test_guard_mutant_caught[*]`, `::test_cfg_mutant_caught[*]`
EXPECT: world / evaluate / syn отказывают для 49600, 49650, 49699 без `admit=True` до генерации (ловушка на `gen` и `KS` не срабатывает); 49599 и 49700 не отказаны; значение по умолчанию `admit` — False; CFG: допуск 49600…49694 (95), dev ⊂ 49300…49399, без пересечений и без 49400…49599
EVIDENCE: 15:52 — passed; 10 мутантов сторожа и 7 мутантов CFG пойманы

## G7 — `--lock-test` и допуск: замок до расчёта, отказы, единственность
CHECK: `::test_honest_process[*]` (11), `::test_lock_test_honest_on_stubs`, `::test_lock_test_detects_admit_mutant[*]`
EXPECT: отказ без FREEZE до замка; при подмене каждого sha (файл, вход, замыкание, склад, общий ключ по обеим сторонам, ключ в самом FREEZE, новый и пропавший модуль) до замка; замок до первого расчёта; повтор при замке / результате / одном замке — отказ без расчёта; исключение в середине оставляет замок; повторный `--freeze` отказан (и при ADMIT.json, ADMIT.lock); допуск зовёт `syn(..., admit=True)`; провал условий / pre закрывает допуск; запись и новый / удалённый файл в охраняемом наборе снимают `read_only` (объединение ключей, № 204 б); сам `lock_test()` на заглушках пуст и ловит мутанты `admit` / `freeze`
EVIDENCE: 15:52 — passed

## G8 — пути по умолчанию не связаны при определении функции (№ 204 в); боевые артефакты не тронуты (№ 204 г)
CHECK: `::test_honest_state[defaults]`, фикстура `guard` (модульная, autouse) в каждом файле
EXPECT: у `freeze`, `admit`, `frozen_bad`, `lock_test` нет значений по умолчанию, равных боевым FREEZE / ADMIT / LOCK / OUTD; `SCR` вне боевого каталога; снимок REG.json, CARD.md, SEEDS.md, STAT_PLAN.md, реестра, ключей, rck, выходов UE, FREEZE / ADMIT.* до и после модуля равен
EVIDENCE: 15:52 — passed, фикстура не сработала; мутанты `freeze`/`admit` с путями по умолчанию и `SCR = OUTD` пойманы (вызов `freeze()` без аргументов в тестах не делается — проверка через `inspect`)

## G9 — `--pre`: scan, frame, fix, nest, kkt, pit, reg ловят подложенные ошибки; seeds теста
CHECK: `test_s18_due_syn_pre.py`
EXPECT: честные проверки пусты на seeds 49400…49405 (подмена `PRE`); мутанты scan (D["x"]["rv"], `np.roll`, `ffill`, чтение файла, ссылка на W15-DRe / RG-e, генератор зовёт `drg_rule` / `due_rule`, `due_rule` импортирует `due_syn*`, `due_eval*`, `due_doc`, `dre_dx*`, `dre_orc*`, `drg_syn`, `drg_eval*`, динамический импорт) ловятся; мутанты кадра, мира, правила — `k_fix`, `k_pit`, `k_nest`, `k_kkt`, `k_frame`
EVIDENCE: 15:52 — passed (49 тестов файла); KKT на моих seeds в допуске 1e-12

## G10 — обязательные мутанты разд. 9 «синтетика» ловятся названными тестами
CHECK: `test_mutant_caught[*]` и родственные во всех четырёх файлах (таблица в отчёте)
EXPECT: каждый мутант роняет свой тест; честный код проходит той же проверкой
EVIDENCE: 15:52 — около 150 тестов-мутантов, все пойманы; причина каждой поимки просмотрена (`DUE_DIAG=1`): утверждения проверок, отказы сторожей; два мутанта, пойманные случайным KeyError, переписаны (np.asarray), теперь ловятся A-FP

## G11 — изоляция и ресурсы
CHECK: `shasum -a 256 docs/otchety/harj_x1/CHECKPOINT.json docs/otchety/harj_x1/ALL_TRIALS.csv; ls docs/otchety/harj_struct/DRE/UE data/regen/harj_struct/DRE; git status --short models_v2/s18/due_syn* docs/.../UE/REG.json`
EXPECT: нет `FREEZE.json`, `ADMIT.*`, каталога выходов UE; sha CHECKPOINT 92aebbc8…, ALL_TRIALS 2acba7ec… не изменились; код `due_*`, REG.json не правился; ≤ 4 потоков
EVIDENCE: 15:52 — в UE/ нет FREEZE / ADMIT; в `data/regen/harj_struct/DRE/` только RG; sha 92aebbc84da8 / 2acba7ec06b7; мои файлы: 4 теста и помощник (1200 строк), GATES_TB.md; OMP_NUM_THREADS=1

Закрыто 11 из 11 (15:5x).
