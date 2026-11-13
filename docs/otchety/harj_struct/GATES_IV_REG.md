# GATES_IV_REG — лист IV-REG/RUN (задание `docs/zadaniya/2026-11-13_iv_reg_kodir.md`; спецификация `S_IV_SPEC.md` разд. 10–11; гейты R.G1–R.G4 в `GATES_IV.md`)

Порядок: df -h (85 ГБ) → iv_reg --register (13.11.2026 02:58:38) → iv_reg --check → iv_run --run all (02:59) → проверки выпуска. QLIKE и сравнения рядов не считались (лист IV-EVAL).

## G1 — регистрация: 5 строк по id, одна registered_at после `S.IV.SYN` (02:55:31), раньше любого `IV/*.parquet`; ключ слиянием; N = n_base + 5
CHECK: python3 -W ignore -m models_v2.s18.iv_reg --check
EXPECT: ok; 5 строк; N 873 / N_wide 3451; код 0
EVIDENCE: «check ok: строк 5; registered_at ['13.11.2026 02:58:38']; parquet в IV: 5; N 873 / N_wide 3451», код 0 (n_base 868 / 3441, допуск True)

## G2 — отказы до первой записи
CHECK: python3 -W ignore -m models_v2.s18.iv_reg --register (повторно)
EXPECT: SystemExit «уже зарегистрированы»
EVIDENCE: «уже зарегистрированы: ['S-IV', 'S-IVC', 'S-IVF', 'S-IVL', 'S-IVP'] — повторная регистрация отказана»; `iv_run --run iv` при существующих выходах: «перезапись отказана». Отказ при нет S.IV.SYN / есть parquet / есть ключ — в коде, ловит тестировщик (39 тестов)

## G3 — прогон 5 рядов × 2198 дат
CHECK: python3 -W ignore -m models_v2.s18.iv_run --run all
EXPECT: IV/{iv,ivc,ivl,ivp,ivf}.parquet; код 0
EVIDENCE: iv 0,4 с (θ≠0 в 46,7 % месяцев); ivc 0,0 с (0 %); ivl 0,4 с (50,7 %); ivp 0,4 с (41,3 %); ivf 0,1 с (100 %); 75 месяцев; guard 0 у всех; min u: 0,830 / 0,936 / 0,856 / 0,811 / 0,687; код 0

## G4 — R.G2: d, t_plus, rv, F0 = rck побитно; до включения F = rck.F; λ* = 0 ⇒ IV = IVC; только чтение
CHECK: python3 -W ignore -m models_v2.s18.iv_run --check
EXPECT: ok; выходы до и после равны; код 0
EVIDENCE: «check ok», код 0; первый выпуск 2020-08-03; λ* = 0 в 833 датах, IV = IVC побитно. Первый запуск дал FAIL на t_plus (единица времени parquet, сравнение по ns — исправлено в iv_run_chk, не подавлено)

## G5 — R.G3: PIT на боевом пути
CHECK: python3 -W ignore -m models_v2.s18.iv_run --check-pit
EXPECT: ok, 3 месяца × 5 рядов; код 0
EVIDENCE: «check-pit ok», месяцы 2021-09-01, 2025-12-01, 2026-05-04; контроль чувствительности (порча пар t⁺ ≤ D меняет выпуск) пройден; код 0

## G6 — размер файлов, компиляция, владение
CHECK: python3 -m py_compile; wc -l
EXPECT: файлы ≤ 200 строк
EVIDENCE: iv_reg 128, iv_run 96, iv_run_chk 104; py_compile 0; вне владения — ничего не менялось

## G7 — R.G4: тесты листа (написал тестировщик, не я)
CHECK: python3 -m pytest tests/test_s18_iv_reg*.py -q
EXPECT: все прошли
EVIDENCE: 39 passed in 1.04s
