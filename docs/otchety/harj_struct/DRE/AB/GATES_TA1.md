# GATES — Т-А1: тесты `models_v2/s18/dab_core.py` (пилот AB, Ж-308), kodir-тестировщик, 24.11.2026

Файлы: `tests/s18_dab_helpers.py` (≈ 410 строк), `tests/test_s18_dab_core_{nest,known,grad,fit,pit,mut_norm,mut_est}.py` (каждый ≤ 250 строк; `wc -l` в G14). Seeds только 49900…49999. Колонка rv реальных рядов не читается (`read_cols` отказывает при `rv`). Мутанты — копии `dab_core.py` в scratchpad `ta1/mut/` (в `sys.modules` не попадают). Медленное — `DAB_SLOW=1`. Перезапуск: `python3 -W ignore -m pytest tests/test_s18_dab_core*.py -q`.
Правка плана гейтов (до результатов): файлы мутантов — `mut_norm` (нормировка и форма), `mut_est` (оценка); мутанты «нейтральная точка» — в `nest`, «PIT-мутанты» — в `pit`.

## G1 — помощник: независимая реализация `Ref` (z̃, Q, θ(a), обрезка, m_T, ветки, пары пула по своим месяцам, цель, ω) воспроизводит архив W9-U1n / W15-DRe / RG-e; сторож — снимок до/после; чтение parquet без rv; мутант с отсутствующим якорем — RuntimeError (ошибка теста, не «поймано»)
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_nest.py -q -k helper`
EXPECT: 4 passed
EVIDENCE: 11:3x, rc 0 — 4 passed (helper_no_rv_refused, helper_mutant_anchor_missing…, helper_guard_snapshot…, helper_ref_equals_archive_neutral_bitwise: Ref = архив 1e-13, на деле побитно)

## G2 — нейтральная точка на реальных состояниях: W(0) = W9-U1n, DRe(0, 0) = W15-DRe, F(0, 0) = RG-e побитно 2198/2198; (â, b̂) = (0, 0) по всем активным месяцам = ab=None; неактивный месяц AB игнорирует ab; вне S F = RG копией; строка маски 2022-04-29 — F_A
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_nest.py -q -k "nest_bitwise or a_minus"`
EXPECT: 2 passed
EVIDENCE: 11:3x, rc 0 — «2 passed, 16 deselected» (test_nest_bitwise_and_branches_real, test_a_minus_one_and_b_minus_one_real)

## G3 — включение: 44 месяца AB с 2023-04-03 (|P| 1280, n_inf 630; последний 2192 / 1542, 2026-11-02), S = 918, 75 месяцев W9 / DR (с 2020-08-03), маска W9 — 1 строка (2022-04-29), DR — 0, rv кадров NaN, t⁺ строго возрастает
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_nest.py -q -k "activation or frame"`
EXPECT: 2 passed
EVIDENCE: 11:3x, rc 0 — 2 passed

## G4 — известный ответ вручную (3 строки T, 4 строки R; ветки обрезки «внутри / выше max / ниже min» для W и DRe; a = −1, b = −1; чистый math)
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_known.py -q -k hand`
EXPECT: 1 passed
EVIDENCE: 11:3x, rc 0 — 1 passed (числа покрывают все три ветки — проверяется в самом тесте)

## G5 — известный ответ на коротком ряду (игрушка 172 строки, 8 месяцев, маски W и DR внутри активных месяцев; 4 seeds) и на реальных состояниях (месяцы 62, 80, 105, синтетический Y): months, ln_w, ln_m, path, pair_terms, omega, objective против `Ref`
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_known.py -q`
EXPECT: passed (1 skipped — DAB_SLOW)
EVIDENCE: 11:3x, rc 0 — 12 passed, 1 skipped; с DAB_SLOW=1 — все 44 месяца AB passed

## G6 — градиент: аналитический против центрального численного (h = 1e-6): игрушка (независимая цель, 50 точек × 3 месяца × виды j, a, b, c), реальные состояния (месяцы 62, 85, 105; по 50 точек на вид); излом — односторонние
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_grad.py -q -s`
EXPECT: passed
EVIDENCE: 11:3x, rc 0 — 8 passed; изломов на сетке из 401 точки: 0; среди 200 точек реальных месяцев: 0 / 0 / 0

## G7 — KKT: независимая сверка (односторонние разности независимой цели) на решениях fit в мирах W0 / W-ab / W-ab− игрушки (5 месяцев × 4 вида) и реальных месяцах 62, 80; kkt отвергает нестационарную точку, неверный знак на пределах, градиент ~1e-6 (допуск 1e-8); отказ SystemExit, если ни один старт не прошёл
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_fit.py -q -k "kkt or refuse or nonstationary"`
EXPECT: passed
EVIDENCE: 11:3x, rc 0 — «5 passed, 1 skipped, 9 deselected» (scen_kkt, scen_nonstationary, scen_refuse, real_fit_kkt_independent[62, 80]; skipped — DAB_SLOW); с DAB_SLOW=1 весь прогон 133 passed — в нём KKT во всех 44 месяцах × 4 видов

## G8 — оптимизатор Б10: старты r = 0…4 (r = 0 — нуль; rng(1000 + r) N(0; 0,5), клип), method L-BFGS-B с FTOL 0 / GTOL 1e-12 / maxiter 500 / пределами / jac, ≤ 4 перезапусков из достигнутой точки, ничья 1e-12 → меньший r (строгое улучшение > 1e-12 выигрывает), ω = 0 → параметр 0 точно на всех стартах, пределы a, b ∈ [−1; 1] (истина вне пределов → на пределе), c ∈ [−0,5; 0,5] включая c < 0, глобальность на сетке 21 × 21, константы карточки
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_fit.py -q`
EXPECT: passed (1 skipped — DAB_SLOW)
EVIDENCE: 11:3x, rc 0 — «14 passed, 1 skipped»

## G9 — PIT: пул месяца только t⁺ ≤ D, сторож отказывает при t⁺ > D; порча Y пар вне пула, меток после D, F_A, состояний, масок и коэффициентов месяцев > k не меняет состояния месяцев ≤ k, F строк < b0(k), цель, ω и решение месяца k побитно (игрушка и реальный месяц 70); состояние более позднего дня того же месяца не входит в нормировку
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_pit.py -q`
EXPECT: passed
EVIDENCE: 11:3x, rc 0 — «14 passed» (включая 9 мутантов: 8 параметризованных + реальный месяц 70)

## G10 — мутанты «нейтральная точка и вложения»: сдвиг масштаба a / b (a = b = 0 ≠ RG), неактивный месяц AB не RG, маска в T / не исключена из R (строка 2022-04-29 не F_A), неинформативная строка (маска W / DR внутри активного месяца) не копия RG (a- и b-часть), b-аргумент со сдвигом; эквивалентный «F_A·e⁰ без ветки» напечатан и не засчитан
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_nest.py -q -k "mutant_caught or equivalent"`
EXPECT: 8 мутантов пойманы + 1 эквивалентный
EVIDENCE: 11:3x, rc 0 — «9 passed, 9 deselected»; «эквивалентен: F_A·e^0 без ветки — не засчитан как пойманный»

## G11 — мутанты «нормировка»: границы и m_T от (0, 0) (по отдельности и вместе, W и DRe, значения и вручную), общая нормировка после переключения (mean F/F_A := 1; mean F/RG := 1), s_j пересчитан с a, T по всей выборке и T ∋ дни своего месяца (в G9)
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_mut_norm.py -q -k "mutant_caught and (norm_ or common or sj_)"`
EXPECT: 11 passed
EVIDENCE: 11:3x, rc 0 — «11 passed, 12 deselected»

## G12 — мутанты «форма»: z1-члены не те (столбцы 2, 5; только p1; только p4; все наклоны; вручную), θ̂ DRe зависит от a, hR DRe не масштабирована (1 + b); эквивалентные («(1 + b) только к θ̂₁», «свободный член в Z1», «z̃ пересчитан со шкалой») напечатаны «эквивалентен» и не засчитаны
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_mut_norm.py -q -s -k "(mutant_caught and (z1 or dre)) or equivalent"`
EXPECT: 8 мутантов пойманы; 3 строки «эквивалентен»
EVIDENCE: 11:3x, rc 0 — «11 passed, 12 deselected» (8 + 3); «эквивалентен: b_only_theta1», «…z1_with_intercept», «…z_tilde_recomputed_with_scale»

## G13 — мутанты «оценка»: градиент мимо обрезки (в т. ч. ветки argmax / argmin переставлены), softmax без масштаба, нет штрафа, знак; пределы сняты (a, b), c без пределов, c ≥ 0; λ_L 0 / 0,5; ω от (â, b̂), без нулей, по RV, ω = 0 не закреплён; включение по |P|; «закрыто + 1»; пара пула по коэффициентам текущего месяца (№ 146); старты не Б10 (seed, SD, r = 0, индекс b); FTOL по умолчанию, GTOL, maxiter, перезапуски, перезапуск не из достигнутой точки (№ 201); ничья → больший r, порог ничьей; отказ при KKT снят, KKT без фильтра; kkt принимает нестационарное, знак предела, излом, допуск; AB-c на всех строках
CHECK: `python3 -W ignore -m pytest tests/test_s18_dab_core_mut_est.py -q`
EXPECT: passed
EVIDENCE: 11:3x, rc 0 — 42 passed (40 мутантов + честный прогон + изоляция)

## G14 — изоляция и размер: в `sys.modules` нет мутантов (`ta1_*`), `dab_core.MIN_POOL`, `kkt`, `_lbfgs`, `minimize`, `objective` восстановлены; сторож неизменности CHECKPOINT / ALL_TRIALS / rck / выходов AB / ADMIT / FREEZE — снимок до и после каждого модуля тестов; каждый файл ≤ 500 строк
CHECK: `python3 -m pytest tests/test_s18_dab_core*.py -q -p no:cacheprovider` и `wc -l tests/test_s18_dab_core*.py tests/s18_dab_helpers.py`
EXPECT: passed; строк ≤ 500
EVIDENCE: 11:3x, rc 0 — 131 passed, 2 skipped; max 409 строк (helpers); `git status`: изменены только файлы Т-А1

## G15 — общее время обычного прогона ≤ 5 минут
CHECK: `time python3 -W ignore -m pytest tests/test_s18_dab_core*.py -q`
EXPECT: ≤ 300 с
EVIDENCE: 11:3x — 22,9 с обычный; 60,2 с с DAB_SLOW=1 (133 passed)

## ABANDON
нет

## Реестр
закрыто 15 из 15; ABANDON: 0; pending: 0
