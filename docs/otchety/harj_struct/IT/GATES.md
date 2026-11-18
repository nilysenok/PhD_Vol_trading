# GATES — пилот IT, гейты реализации и допуска для листов 2+ (Ж-296; формат `"v": "it-gates-1"`)

Составил архитектор 19.11.2026 (лист 1). Это гейты **следующих** листов, поэтому до их работы все `EVIDENCE: pending`. Карточка — `CARD.md`, seeds — `SEEDS.md`.

**Владение:**
- kodir — `models_v2/s18/wit_core.py`, `wit_syn.py`, `wit_pre.py`, `wit_chk.py`, `wit_run.py`;
- тестировщик (не автор) — `tests/test_s18_wit_*.py`;
- инженер — строка W14 в `w1_reg_w2.WAVE_TEAMS` и перенос тестов «неизвестная волна» на W15 (`CARD.md` разд. 10 ❓ 1);
- статистик — `wit_eval.py`, `wit_doc.py`.

**Не меняются:** `wgt_*`, `GT/*`, `de_e1_state`, `x1_w5_gap`, `v4_ntp_state`, `iv_syn`.

**Правила запуска:**
- из корня, `OMP_NUM_THREADS=2`, один процесс;
- ожидаемый ненулевой код мутанта оборачивается в CHECK (`templates/GATES.md`);
- тесты ходят только на seeds 94400–94499;
- мутанты подкладываются в отдельной копии или через monkeypatch с восстановлением (классы № 43, 52, 110).

## P1 — производные L', L'', KL', KL'', J', J'' кода `wit_core`
CHECK: python3 -W ignore -m pytest -q tests/test_s18_wit_core.py -k "deriv"
EXPECT: passed, 0 failed. Допуски:
- L', KL', J' против центральной разности ≤ 1e-6 отн.;
- L'', KL'', J'' против второй разности ≤ 1e-4 отн.;
- min J'' > 0.

Мутанты ловятся: «KL(q‖p) вместо KL(p‖q)», «знак L'», «κ выброшен из F(p)», «η вместо 1/η при KL».

EVIDENCE: pending

## P2 — решатель против независимого способа (сетка + бисекция по J'(p); чистая бисекция по h(u))
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --pre solver && python3 -W ignore -m pytest -q tests/test_s18_wit_core.py -k "solver"
EXPECT: «solver: ok». Сверка на ≥ 3000 случайных случаях и на всех обработанных парах прохода мира (а) (seed разработки или теста). Допуски:
- |p̂ − p_ref| ≤ 1e-12;
- |û − u_ref| ≤ 1e-10·max(1, |û|);
- η·|J'(p̂)| ≤ 1e-12·max(1, |û|);
- J(p̂) ≤ min_grid J + 1e-15·max(1, |J|);
- итераций ≤ 200;
- û ∈ [min(u_q, u_GT); max(u_q, u_GT)].

Мутанты ловятся: «остановка после первого Ньютона», «старт не u_q», «MAXIT молча возвращает u».

EVIDENCE: pending

## P3 — B = C: только подмешивание
CHECK: python3 -W ignore -m pytest -q tests/test_s18_wit_core.py -k "b_eq_c"
EXPECT: passed. Проверяется:
- `prox_step` при ln C = ln B возвращает u_q побитно, итераций 0;
- проход при C̃ ≡ B̃: π IT = π GT (`wgt_core.pass_`) побитно;
- печать до и после подмешивания совпадает с `CARD.md` разд. 7 P3.

Мутант «ветка B = C идёт в решатель» ловится по счётчику итераций.

EVIDENCE: pending

## P4 — известный ответ: внутренний оптимум, через который явный шаг перескакивает
CHECK: python3 -W ignore -m pytest -q tests/test_s18_wit_core.py -k "overshoot"
EXPECT: passed. Условия: B = 1, C = e, κ = 0, q = ½, Y = e^{0,6}, η = 14,85, α = 0,02. С допуском 1e-6:
- p_GT = 0,82661 (за p° = 0,6);
- p\* = 0,578817 ∈ (½; 0,6);
- J(p\*) < J(p_GT);
- после подмешивания GT 0,82008, IT 0,577241.

Мутант «линейный шаг (F(p) := выпущенный F)» даёт p_GT и ловится.

EVIDENCE: pending

## P5 — PIT рабочего пути (d* = D, класс № 194)
CHECK: python3 -W ignore -m pytest -q tests/test_s18_wit_pit.py && python3 -W ignore -m models_v2.s18.wit_chk --pre pit
EXPECT: passed и «pit: ok». Синтетический Y, три D, включая D, где в день D закрывается пара. Порча Y пар t⁺ > D и B, C, s, κ, η, α дней > D не меняет π, F, u_star, q_eq_pi дней ≤ D побитно. Мутанты ловятся: «закрыто + 1», «Y будущей пары в решателе», «будущий κ».
EVIDENCE: pending

## P6 — вложения: GT, X1, η ≡ 0, η → 0
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --pre nest
EXPECT: «nest: ok». Проверяется:
- синтетика: `wit_core.pass_(step="gt")` = `wgt_core.pass_(signal="g")` побитно (π, π₀, π₁, X, F);
- реальные данные, только ветка dl: π = `rck.pi`, X = `rck.X1_R`, F = `rck.F` побитно;
- сторож: шаг "it" на реальной RV отказан;
- η ≡ 0 ⇒ π ≡ ½ (≤ 1e-15);
- η = 1e-9·η_ctrl: |Δu_IT − Δu_GT| ≤ 1e-6·|Δu_GT| + 1e-15 на всех парах.

EVIDENCE (19.11.2026, автор реализации): `wit_chk --pre nest` rc 0, «nest: ok»: dl на реальных данных max |π − rck.π| = |X − rck.X1_R| = |F − rck.F| = 0,0; синтетика step=gt = wgt_core.pass_ побитно True; dl = E1.run побитно True; η ≡ 0 ⇒ max |π − ½| = 0,0; η = 1e-9·η_ctrl: max(|Δu_IT − Δu_GT| − 1e-6|Δu_GT|) = −3,8e-19 на 2197 парах; сторож «it» на реальной RV отказан. ЗАКРЫТ. (До ↺ 1–2 разд. 10 CARD было 9,9e-13 — найдено этой проверкой.)

## P7 — η и α IT равны контрольным побитно
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --pre eta
EXPECT: «eta: ok». Массивы eta, a0, a1 прохода IT = вывод `E1.run` контроля побитно. Мутант «α из контрфактических проходов IT» ловится.
EVIDENCE (19.11.2026): `wit_chk --pre eta` rc 0: «eta: η, α₀, α₁ прохода IT = выход E1.run контроля побитно: True»; «eta: ok». Мутант — тестировщик. ЗАКРЫТ (часть автора).

## P8 — q против веса при выпуске пары
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --pre qpi
EXPECT: «qpi: ok». Проверяется:
- реальный календарь (d, t⁺, s, без RV): пар с q ≠ π_i — 0 из 2197; у всех задержка i − j = 1;
- проход: `q_eq_pi` = True у всех обработанных пар; печать числа q ≠ π_i;
- |F_i(π_i)/F_issued,i − 1| ≤ 1e-14.

- искусственный календарь из 6 дат с задержанной парой и двумя парами в один день (тест): `q_eq_pi` = False ровно у известных пар; π совпадает с `wgt_core.pass_(signal="g")` при подмене шага на явный.

Мутанты ловятся: «q := π_ctrl», «пары дня в обратном порядке t⁺». Последний — только на искусственном календаре: на D_M дней с двумя парами нет.

EVIDENCE (19.11.2026): `wit_chk --pre qpi` rc 0, «qpi: ok»: реальный календарь — обработано 2197 пар, q ≠ π_i у 0, лаги i − j = {1: 2197}, дней с двумя и более парами 0; проход (мир a, seed 94102): q_eq_pi = True у всех 2197, max |F_i(π_i)/F_issued,i − 1| = 2,2e-16; искусственный календарь из 6 дат: q ≠ π у пар [2, 3] (ожидается [2, 3]), структурно [2, 3], шаг gt = wgt_core.pass_ побитно. Мутанты — тестировщик (тесты не написаны автором). ЗАКРЫТ (часть автора).

## P9 — конечность и отказ решателя
CHECK: python3 -W ignore -m pytest -q tests/test_s18_wit_core.py -k "finite"
EXPECT: passed. Проверяется:
- при Y/F ∈ {1e8, 1e-8, 1e4} (проход) и {1e100, 1e-100} (скаляр) u\*, p\*, π_next конечны, π ∈ [α/2; 1 − α/2];
- NaN во входе — SystemExit с датой (Д4);
- мутант MAXIT = 1 даёт `ITSolverError`; `wit_syn.repeat` записывает её как провал A-F с датой, не молча.

EVIDENCE: pending

## P10 — согласованность синтетики (урок № 187/198); реальная RV не читается
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --pre syn
EXPECT: «syn: ok». Проверяется:
- `wit_syn.repeat(step="gt")` = `wgt_syn.repeat` побитно по всем полям (e, q, eh, c, finite, pi_lo, pi_hi, big, n_diff, dpi, dpi_ctrl);
- миры — `wgt_syn.make` без правки;
- `inputs_syn` без колонки rv.

EVIDENCE (19.11.2026): `wit_chk --pre syn` rc 0, «syn: ok»: `wit_syn.repeat(step=gt)` = `wgt_syn.repeat` побитно по всем полям, миры a и c (seed 94120); миры — `wgt_syn.make` (тот же объект); `inputs_syn` читает 4 parquet явными списками колонок, rv, π, η, α, κ из `rck` не читаются. ЗАКРЫТ.

## P11 — изоляция и только чтение
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --pre iso && python3 -W ignore -m models_v2.s18.w1_guard --wave W14 --team IT
EXPECT: оба rc 0. Проверяется:
- `wit_run.compute` первым действием вызывает `w1_reg.require`;
- `allow_real_it` вызывается только из `wit_run`;
- `inputs_real` вызывается только в `k_nest`;
- main-guard в `wit_chk`, `wit_run` (№ 187, 188);
- `wit_run.check` не пишет;
- sha `wgt_*.py` и `GT/*` до и после `--pre` равны;
- скан команды IT пуст.

EVIDENCE (19.11.2026): `wit_chk --pre iso` rc 0 («iso: ok»: compute первым require True; inputs_real только в k_nest; main-guard; wit_run.check не пишет; sha wgt_*, GT/* не менялись; W14 подключена; team_scan(IT) нарушений 0) и `w1_guard --wave W14 --team IT` rc 0 («team IT: ok»). Дополнительно: `wit_run --write` до регистрации — «W14-IT1: нет в реестре ALL_TRIALS.csv — счёт отказан», rc 1; `wit_run --check` — «FAIL нет W14-IT1.parquet», rc 1. ЗАКРЫТ.

## P12 — REG.json
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --pre reg
EXPECT: «reg: ok»: team = IT, card_sha256 = sha256 `CARD.md`, роли {W14-IT1: main} по правилам `w1_reg_w2.rows_roles`
EVIDENCE (19.11.2026): `wit_chk --pre reg` rc 0: «reg: строки ['W14-IT1']; роли {'W14-IT1': 'main'}», «reg: ok». card_sha256 = f971c11d…c2c74b (CARD.md после правки разд. отступлений и ↺ 4 «защита решателя», 19.11.2026; прежний 0a6400df…0e20b5). После ↺ 4: `wit_chk --pre` rc 0 «pre: ok»; pytest wit_core/pit/syn/chk — 90 passed, 2 XPASS(strict) = тест дефекта решателя (его переводит тестировщик). ЗАКРЫТ. (При любой правке CARD.md sha REG.json обновляется до `--freeze`.)

## P13 — фиксация до допуска (№ 192, 200)
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --freeze && python3 -W ignore -m models_v2.s18.wit_chk --check-freeze
EXPECT: `IT/FREEZE.json` записан один раз. В нём раздельными словарями, без `{**a, **b}`:
- sha256 `IT/CARD.md`, `SEEDS.md`, `GATES.md`, `DUP.md`, `REG.json`, `GT/TUNE.json`, `wit_*.py`;
- замыкание импортов, включая `wgt_*`.

Повторный `--freeze` и `--freeze` при существующем ADMIT.* — отказ. `--check-freeze` — ok.

EVIDENCE: pending

## A1 — единственный допуск: замок до расчёта, seeds и sha
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --admit ; python3 -W ignore -m models_v2.s18.wit_chk --admit ; test $? -ne 0
EXPECT: первый запуск — только координатор, в реестр во время допуска не пишется (№ 202). Порядок:
1. сверка sha с `FREEZE.json` по каждому файлу;
2. проверки (до замка) — seeds ровно 94700–94979 по `SEEDS.md`, `GT/TUNE.json` valid, волна W14 подключена;
3. `ADMIT.lock` — до первого расчёта;
4. `ADMIT.json`.

Повторный запуск отказывает (rc ≠ 0) и ничего не пишет. Исключение в середине оставляет замок.

EVIDENCE: pending

## A2 — A-NZ: доля оракула мира (а) ≥ 0,40
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --check-admit A-NZ
EXPECT: ADMIT.json: share(IT) ≥ 0,40 и ē(IT) < ē(F^½), 100 повторов 94700–94799
EVIDENCE: pending

## A3 — A-PURE: IT лучше лучшего чистого канала в мире (а)
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --check-admit A-PURE
EXPECT: ē(IT) < ē(F^pure)
EVIDENCE: pending

## A4 — A-B8 и A-B8w: нулевой мир (б)
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --check-admit A-B8
EXPECT: среднее c по 94800–94804 ≤ 0,50 % и по 94800–94849 ≤ 0,50 %; группы по 5 — печать
EVIDENCE: pending

## A5 — A-CH: смена качества, мир (в)
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --check-admit A-CH
EXPECT: share(IT) ≥ 0,40 и ē(IT) < ē(F^½), 100 повторов 94850–94949; доли по половинам — печать
EVIDENCE: pending

## A6 — A-F: конечность и сходимость во всех мирах и инъекциях
CHECK: python3 -W ignore -m models_v2.s18.wit_chk --check-admit A-F
EXPECT: F > 0 и конечен, π ∈ [0,005; 0,995] (допуск 1e-12), логиты конечны, `ITSolverError` нет — во всех прогонах (а)–(г), 94700–94979
EVIDENCE: pending

## R1 — регистрация до прогона (только при admitted: true)
CHECK: python3 -W ignore -m models_v2.s18.w1_reg_w2 --check (волна W14, команда IT)
EXPECT: строка W14-IT1 в `ALL_TRIALS.csv`; ключ регистрации своей волны; N из своего ключа (№ 178), история поиска не обнуляется; проверка по id, не по позиции (№ 164); при admitted: false регистрация отказывает
EVIDENCE: pending

## R2 — один расчёт на 2198 датах
CHECK: python3 -W ignore -m models_v2.s18.wit_run --check
EXPECT:
- `data/regen/harj_struct/W14/IT/W14-IT1.parquet` есть, n = 2198;
- d, t_plus, rv = `rck` побитно; pi_ctrl, F_ctrl = `rck.pi`, `rck.F` побитно;
- F > 0 и конечен;
- `q_eq_pi` у всех 2197 обработанных пар;
- повторная запись иным содержимым — отказ.

EVIDENCE: pending

## R3 — независимая проверка (не автор кода и не автор оценки)
CHECK: РУЧНОЙ — проверяющий своим кодом и своим решателем (не `prox_step`) пересчитывает цепочку IT по `CARD.md` разд. 1–4 и сверяет π и F с рядом (≤ 1e-12), а также QLIKE и Δ таблицы оценки; объявляет арифметику и сходимость сверки (№ 201); итог — `VERIFY.md`
EXPECT: расхождений нет или они раскрыты до выводов
EVIDENCE: pending

## Реестр
закрыто 6 из 22 (P6, P7, P8, P10, P11, P12; для P7, P8 мутантная часть — у тестировщика); ABANDON: 0; pending: 16 — P1–P5, P9 (CHECK содержит pytest `tests/test_s18_wit_*.py`, тестов нет; часть `wit_chk --pre` пройдена: deriv, solver, beqc, overshoot, pit, finite — rc 0, вывод в отчёте), P13, A1–A6, R1–R3 (по ходу работы координатора, статистика, проверяющего; `--freeze`/`--admit` автором не запускались)
