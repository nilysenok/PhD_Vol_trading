# GATES — пилот GT, гейты реализации и допуска для листов 2+ (Ж-295; формат `"v": "gt-gates-1"`)

Составил архитектор 18.11.2026 (лист 1). Это гейты **следующих** листов, поэтому до их работы все `EVIDENCE: pending`. Карточка — `CARD.md`, seeds — `SEEDS.md`.
- Владение: kodir — `models_v2/s18/wgt_core.py`, `wgt_syn.py`, `wgt_chk.py`, `wgt_run.py`; тестировщик (не автор) — `tests/test_s18_wgt_*.py`; статистик — `wgt_eval.py`, `wgt_doc.py`.
- Запуск из корня, `OMP_NUM_THREADS=2`, один процесс.
- Ожидаемый ненулевой код мутанта оборачивается в CHECK (`templates/GATES.md`).
- Тесты ходят только на seeds 93400–93499. Мутанты подкладываются в отдельной копии или через monkeypatch с восстановлением (классы № 43, 52, 110).

## P1 — аналитическая производная и знак шага на коде `wgt_core`
CHECK: python3 -W ignore -m pytest -q tests/test_s18_wgt_core.py -k "deriv or sign"
EXPECT: passed, 0 failed. Внутри: ∂ℓ/∂π численная против `signal_g` ≤ 1e-6 отн.; ∂ℓ/∂logit π = π(1 − π)·g; шаг −ηg уменьшает ℓ пары при малом η на всех парах с g ≠ 0; мутанты «знак g перевёрнут», «множитель π(1 − π)», «κ выброшен из F_j» ловятся
EVIDENCE: pending

## P2 — сигнал по ВЫПУЩЕННОМУ F_j, а не по пересчитанному
CHECK: python3 -W ignore -m pytest -q tests/test_s18_wgt_core.py -k "issued"
EXPECT: passed. Известный ответ на 5 датах вручную; мутант «F_j пересчитан текущим π цепочки» и мутант «g по паре дня i, у которой j ≥ i» (отказ) ловятся
EVIDENCE: pending

## P3 — PIT пути выпуска (d* = D, класс № 194)
CHECK: python3 -W ignore -m pytest -q tests/test_s18_wgt_pit.py
EXPECT: passed. Синтетический Y. Порча Y пар с t⁺ > D и B, C, s, κ на днях > D не меняет π, F, g на днях ≤ D побитно при трёх D, включая D, где в день D закрывается пара. Мутанты «закрыто + 1» (доступность = d_j) и «будущий κ» ловятся
EVIDENCE: pending

## P4 — воспроизведение контрольного оператора побитно
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --pre nest
EXPECT: «nest: ok». На реальных данных вызывается только ветка signal="dl": `pass_` с η, α из `E1.run` даёт π = `rck.pi`, X = `rck.X1_R`, F = `rck.F` побитно, max |Δ| = 0. На синтетике `pass_(dl)` = `E1.run` побитно. GT при η ≡ 0 даёт π = ½ с допуском 1e-15. Ветка signal="g" на реальной RV не вызывается (сторож)
EVIDENCE: 18.11 22:07 MSK, `OMP_NUM_THREADS=4 python3 -W ignore -m models_v2.s18.wgt_chk --pre nest` — «nest: ok»: max |pi − rck.pi| = max |X1_R − rck.X1_R| = max |F − rck.F| = 0,0 на 2198 датах; синтетика dl = E1.run побитно; η ≡ 0 ⇒ max |π − ½| = 0,0; сторож — g на реальной RV отказан. Закрыт

## P5 — η и α GT равны контрольным побитно
CHECK: python3 -W ignore -m pytest -q tests/test_s18_wgt_core.py -k "eta_alpha"
EXPECT: passed. Массивы η, a0, a1, поданные в цепочку GT, — объект-копии вывода `E1.run` контроля, равны побитно. Мутанты «η = 1/медиана |g|» и «α из контрфактических проходов GT» ловятся
EVIDENCE: pending

## P6 — известный ответ шага
CHECK: python3 -W ignore -m pytest -q tests/test_s18_wgt_core.py -k "known"
EXPECT: passed. 3 пары, 2 цепочки, ручной расчёт lg после каждого шага и подмешивания совпадает до 1e-15; пара состояния 1 меняет только цепочку 1
EVIDENCE: pending

## P7 — B8 в нулевом мире (б), исходное определение
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --admit (часть A-B8, A-B8w; см. A4)
EXPECT: в ADMIT.json: A-B8 (93800–93804) ≤ 0,50 %, A-B8w (93800–93849) ≤ 0,50 %; группы по 5 — печать
EVIDENCE: pending

## P8 — доля доступного эффекта в мире (а)
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --admit (часть A-NZ, A-PURE; см. A2, A3)
EXPECT: share(GT) ≥ 0,40; ē(GT) < ē(F^½); ē(GT) < ē(F^pure)
EVIDENCE: pending

## P9 — смена относительного качества каналов, мир (в)
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --admit (часть A-CH; см. A5)
EXPECT: share(GT) ≥ 0,40 на всей D_M; ē(GT) < ē(F^½)
EVIDENCE: pending

## P10 — конечность прогнозов и поведение при больших ошибках
CHECK: python3 -W ignore -m pytest -q tests/test_s18_wgt_core.py -k "finite"
EXPECT: passed. При Y/F ∈ {1e8, 1e-8, 1e4} F > 0 и конечен, π ∈ [0,005; 0,995], логит конечен. NaN во входе — SystemExit с датой, без подстановки (Д4). В допуске — A-F (A6)
EVIDENCE: pending

## P11 — согласованность синтетики с рабочим путём выпуска (урок № 187/198); реальная RV не читается
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --pre syn
EXPECT: «syn: ok». Проверяется:
- онлайн-контроль генератора = `E1.run` на сгенерированном Y побитно (π, a0, a1, eta);
- κ^syn = `x1_w5_gap.walk` после генерации побитно;
- F^or = функция выпуска GT при π ≡ π* побитно;
- истина (а) — по независимой формуле ≤ 1e-15;
- в (б) Y_d порождён после F^ctrl_d (порча Z_{>d} не меняет F^ctrl_{≤d});
- выход генератора при rv = NaN во входах побитно тот же;
- k = 1 ⇒ C̃ = C побитно.

Мутанты «истина по реальным π S-RCK», «κ из rck в синтетике», «оракул без κ^syn» ловятся.
EVIDENCE: 18.11 22:07 MSK, `python3 -W ignore -m models_v2.s18.wgt_chk --pre syn` — «syn: ok»: онлайн-контроль (б) = E1.run и walk побитно (π, α₀, α₁, η, β, F*); порча Z дней > D F^ctrl ≤ D не меняет; истина (а) 4,4e-16, F^or 4,4e-16; k = 1 ⇒ C̃ = C; чтения parquet без колонки rv (4 чтения). Закрыт в части `--pre`; мутанты «истина по реальным π», «κ из rck», «оракул без κ^syn» — на тестировщике

## P12 — изоляция и только чтение
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --pre iso && python3 -W ignore -m models_v2.s18.w1_guard --wave W13
EXPECT: оба rc 0. Проверяется:
- `wgt_run.compute` первым действием вызывает `w1_reg.require`;
- в `--pre`, `--tune`, `--check` сигнал "g" на реальной RV не вызывается (сторож с исключением и скан AST);
- `--check` любого модуля не меняет ни одного файла (снимок sha до и после);
- CLI с `if __name__ == "__main__"` (№ 187, 188);
- скан команды GT пуст.
EVIDENCE: 18.11 22:07 MSK, `python3 -W ignore -m models_v2.s18.wgt_chk --pre iso` — «iso: ok»: compute первым require, inputs_real только в k_nest, main-guard в wgt_chk и wgt_run, `wgt_run.check` не пишет, `team_scan("GT")`: 0 нарушений; `python3 -W ignore -m models_v2.s18.w1_guard --wave W13 --team GT` — «team GT: ok», rc 0. Закрыт в части моих проверок; `w1_guard --wave W13` (снимок `--compare`) — лист инфраструктуры (снимка W13 нет)

## P13 — фиксация до допуска (№ 192, 200)
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --freeze && python3 -W ignore -m models_v2.s18.wgt_chk --check-freeze
EXPECT: `FREEZE.json` записан один раз: sha256 `CARD.md`, `SEEDS.md`, `GATES.md`, `TUNE.json` и замыкания импортов `wgt_*` — раздельными словарями, без `{**a, **b}`. Повторный `--freeze` и `--freeze` при существующем ADMIT.* — отказ; `--check-freeze` ok
EVIDENCE: pending

## T1 — настройка мира (а): правило k и пригодность мира (seeds 93600–93639; GT не запускается)
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --tune
EXPECT: `TUNE.json`: k ∈ {1..4} по правилу `CARD.md` разд. 8.4 (или 4 с пометкой «максимум в границах»); ḡ − 1,645·sd/√40 > 0; share(pure) ≤ 0,20. Иначе стоп «мир негоден» до допуска, π*, β*, σ₀ не меняются. Скан: в `--tune` нет вызова цепочки GT
EVIDENCE: 18.11 21:52 MSK, `python3 -W ignore -m models_v2.s18.wgt_chk --tune`, rc 0: k = 2 (ḡ = 2,02e-3 = 1,62 % Q_or; k = 1 — 0,40 % < 0,5 %); ḡ − 1,645·sd/√40 = 2,000e-3 > 0; share(pure) = −0,325 ≤ 0,20; мир пригоден; `TUNE.json` записан (`valid: true`). `repeat(run_gt=False)` — цепочка GT не вызывается. Закрыт

## A1 — единственный допуск: замок до расчёта, seeds и sha
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --admit ; python3 -W ignore -m models_v2.s18.wgt_chk --admit ; test $? -ne 0
EXPECT: первый запуск — только координатор. Порядок: сверка sha с `FREEZE.json` по каждому файлу, затем `ADMIT.lock` (замок) до первого расчёта, затем seeds ровно 93700–93979 по `SEEDS.md`, затем `ADMIT.json`. Повторный запуск отказывает (rc ≠ 0) и ничего не пишет. Исключение в середине оставляет замок
EVIDENCE: pending

## A2 — A-NZ: доля оракула мира (а) ≥ 0,40
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --check-admit A-NZ
EXPECT: ADMIT.json: share(GT) ≥ 0,40 и ē(GT) < ē(F^½), 100 повторов 93700–93799
EVIDENCE: pending

## A3 — A-PURE: GT лучше лучшего чистого канала в мире (а)
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --check-admit A-PURE
EXPECT: ē(GT) < ē(F^pure)
EVIDENCE: pending

## A4 — A-B8 и A-B8w: нулевой мир (б)
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --check-admit A-B8
EXPECT: среднее c по 93800–93804 ≤ 0,50 % и по 93800–93849 ≤ 0,50 %
EVIDENCE: pending

## A5 — A-CH: смена качества, мир (в)
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --check-admit A-CH
EXPECT: share(GT) ≥ 0,40 и ē(GT) < ē(F^½), 100 повторов 93850–93949
EVIDENCE: pending

## A6 — A-F: конечность во всех мирах и инъекциях
CHECK: python3 -W ignore -m models_v2.s18.wgt_chk --check-admit A-F
EXPECT: F > 0 и конечен, π ∈ [0,005; 0,995], логиты конечны во всех прогонах (а)–(г), 93950–93979
EVIDENCE: pending

## R1 — регистрация до прогона (только при admitted: true)
CHECK: python3 -W ignore -m models_v2.s18.w1_reg_w2 --check (волна W13, команда GT)
EXPECT: строка W13-GT1 в `ALL_TRIALS.csv`; ключ регистрации своей волны; N из своего ключа (№ 178); проверка по id, не по позиции (№ 164); при admitted: false регистрация отказывает
EVIDENCE: pending

## R2 — один расчёт на 2198 датах
CHECK: python3 -W ignore -m models_v2.s18.wgt_run --check
EXPECT: `data/regen/harj_struct/W13/GT/W13-GT1.parquet` есть, n = 2198. Колонки d, t_plus, rv = `rck` побитно; pi_ctrl, F_ctrl = `rck.pi`, `rck.F` побитно. F > 0 и конечен. Повторная запись иным содержимым — отказ
EVIDENCE: pending

## R3 — независимая проверка (не автор кода и не автор оценки)
CHECK: РУЧНОЙ — проверяющий своим кодом пересчитывает цепочку GT по `CARD.md` разд. 2 и сверяет π, F с рядом (≤ 1e-12), QLIKE и Δ таблицы оценки; итог — `VERIFY.md`
EXPECT: расхождений нет или они раскрыты до выводов
EVIDENCE: pending

## Реестр
закрыто 0 из 23; ABANDON: 0; pending: 23

## Исправления дефектов тестировщика (19.11.2026, до фиксации; отдельные от гейтов, число гейтов не меняется)
CHECK: OMP_NUM_THREADS=2 python3 -m pytest -q -p no:cacheprovider tests/test_s18_wgt_core.py tests/test_s18_wgt_pit.py tests/test_s18_wgt_syn.py tests/test_s18_wgt_chk.py tests/test_s18_wgt_run.py
EXPECT: три теста xfail(strict) становятся XPASS(strict) = failed (их переведёт тестировщик), остальные passed; `--pre` ok, `--lock-test` ok
EVIDENCE: 19.11 — FAILED только test_finite_nan_alpha_is_refused, test_admit_notices_new_file_created_in_gt_directory, test_check_reports_wrong_n_instead_of_crashing (XPASS strict); `wgt_chk --pre` — «pre: ok (только чтение: True)»; `--lock-test` — «lock-test: ok». `card_sha256` в REG.json пересчитан (ff2eeca0…)
