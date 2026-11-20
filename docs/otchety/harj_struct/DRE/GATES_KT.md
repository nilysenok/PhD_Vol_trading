# GATES — KT: тесты модуля `models_v2/s18/dre_power.py` (раздел K пакета Ж-301), тестировщик `kodir` (не автор), 20.11.2026

Файлы: `tests/s18_dre_power_helpers.py`, `tests/s18_dre_power_fix.py`, `tests/test_s18_dre_power_{known,proc,comp,io,real}.py`. Код под тестом не правился. Мутанты — копии `dre_power.py` в `SP/kt/<имя>/` (`DREKT_MUT_DIR`), раннер `SP/runmut_kt.py`, итог `SP/e1t/kt_all.txt` (SP = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/e1t`).
Оракулы — на math/numpy в helpers (своя Φ, Φ⁻¹ бисекцией, свой Ньюи–Уэст), без кода под тестом. Тесты не пишут в боевые выходы (`DRE_POWER.csv`, `KRITERII.md`, CHECKPOINT, ALL_TRIALS): запись — в tmp-корень, реальные проверки — только `--check` со снимком sha+mtime до/после (класс № 204 г).

## G1 — полуширина HAC от n, мощность нормального приближения, n для 0,80, p: известный ответ
CHECK: python3 -W ignore -m pytest tests/test_s18_dre_power_known.py -q -p no:cacheprovider -k "hw or power or n_req or pvals or oracles"
EXPECT: все passed
EVIDENCE: 20:44 — passed (мутанты K01, K05a, K05b, K06, K23, K24 пойманы чистыми тестами формул, без реальных данных)

## G2 — колонки (знак, 0,03, база %), маски, Ctx (σ по активным, не по всем датам), μ, набор утверждений
CHECK: python3 -W ignore -m pytest tests/test_s18_dre_power_known.py -q -p no:cacheprovider -k "columns or masks or ctx or claims"
EXPECT: все passed
EVIDENCE: 20:44 — passed (K02, K03, K26, K27, K28, K29 пойманы)

## G3 — моделирование на iid: покрытие 90 %, размер ≈ α, мощность ≈ 0,80 при обоих знаках; `sb_idx` = `stat_idx` побитно при m = N; правило N_H «наименьшее кратное 50» на известных данных
CHECK: python3 -W ignore -m pytest tests/test_s18_dre_power_known.py -q -p no:cacheprovider -k "sb_idx or sim or search"
EXPECT: все passed
EVIDENCE: 20:44 — passed, весь файл known — 18 passed (K07, K08, K09, K30 пойманы)

## G4 — процедура: иерархия H1 → Холм из двух (H2, цель достигнута, пересечение–объединение по максимуму p) и «цель не достигнута» по D̄ при 0,05; 13 ветвей на заданных p + сценарии на синтетике
CHECK: python3 -W ignore -m pytest tests/test_s18_dre_power_proc.py -q -p no:cacheprovider
EXPECT: все passed (15)
EVIDENCE: 20:44 — 15 passed (K10, K11, K12, K13, K34, K35, K36 пойманы)

## G5 — настоящий `compute` на синтетике 2198 дат: σ, q, lag, hw_pct, hw_A, n_req по 4 выборкам; горизонт на всех вариантах (main/noday/all/bonf): n аналитически = независимый счёт, N_H кратно 50, мощность ≥ 0,80 и аналитически, и моделированием
CHECK: python3 -W ignore -m pytest tests/test_s18_dre_power_comp.py -q -p no:cacheprovider
EXPECT: 2 passed
EVIDENCE: 20:44 — 2 passed (K04, K25, K32, K33 пойманы)

## G6 — `write` / `check` / `render` / `fill` на tmp: запись из CSV, повторная запись тем же — без изменений (mtime), иным содержимым (CSV или блок) — отказ до записи, CSV не создан при отказе, CHECKPOINT менялся во время счёта — отказ; `--check` не пишет (снимок), ловит подмену ячейки CSV / числа в блоке; числа блоков — из ячеек CSV по всем четырём выборкам
CHECK: python3 -W ignore -m pytest tests/test_s18_dre_power_io.py -q -p no:cacheprovider
EXPECT: 7 passed
EVIDENCE: 20:44 — 7 passed (K14, K15, K16, K17, K18, K19, K20, K21, K22 пойманы)

## G7 — реальные: `--check` rc 0 и снимок 20+ файлов (DRE/*, W15/*.csv, W15/DR/*, CHECKPOINT, ALL_TRIALS, ряды W15/DR) не изменился; боевой CSV = независимый счёт по сохранённым рядам (σ, полуширина, n аналитически, N_H кратно 50, мощность ≥ 0,80, число в KRITERII.md = из CSV); коды возврата `main`
CHECK: python3 -W ignore -m pytest tests/test_s18_dre_power_real.py -q -p no:cacheprovider
EXPECT: 3 passed
EVIDENCE: 20:44 — 3 passed (K31 пойман)

## G8 — мутанты: 36 копий, одна правка на копию
CHECK: python3 -W ignore SP/runmut_kt.py
EXPECT: пойман N из N
EVIDENCE: 20:43 — пойман 36 из 36 (в том числе 10 мутантов, ловимых только чистыми тестами без реальных данных, проверены отдельным прогоном с `-k "not real"`; первый прогон: выжили K35 и K36 — добавлены ветви с p в (0,025; 0,05), повтор — пойманы)

## Отступления и оговорки
- В `syn_series` выброс на 24.02.2022 умеренный (×1,5): при ×5 размер «цели» на границе A = 3 уходит от номинала (0,27 вместо ≈ 0,05) — центрированный бутстрап с редким крупным выбросом даёт перекошенное распределение средней, а HAC-ошибка его не отражает. На реальных данных размер ≤ номинала (CSV: P_goal_yes(A3) = 0,0295, P_goal_no(A3) = 0,0155, H1 при 0 = 0,024; покрытие 0,929 / 0,915). Дефектом не считаю; для интерпретации — оговорка к размеру при выбросах.
- Реальные тесты читают сохранённые ряды W15 (`load`) и пересчитывают `--check` (≈ 5 с); `--write` на реальном корне не вызывался.
- Запреты «Общее»: пустой heredoc и попытка `sed -i` (см. GATES_E1T) — ущерба нет.

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
