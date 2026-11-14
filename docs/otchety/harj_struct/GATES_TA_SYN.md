# GATES_TA_SYN — лист TA-SYN (копия Y.G1–Y.G5 из `GATES_TA.md` с EVIDENCE), кодер, 14.11.2026 09:47 по `date`

Код: `models_v2/s18/ta_syn.py` (истина, план k, повторы, допуск, запись), `ta_syn_rows.py` (строки CSV, части (а)–(в)), `ta_syn_chk.py` (Y.G1, Y.G4), `ta_syn_chk2.py` (Y.G2, Y.G3). Тесты — тестировщик.
Выходы: `S_TA_SYN.csv` (546 строк), ключ `S.TA.SYN` (слиянием). Запись `--write`: 09:39, 191 с стенных, 2 процесса.

## Y.G1 — допуск посчитан и записан; проверка пересчитывает и только читает
CHECK: python3 -W ignore -m models_v2.s18.ta_syn --check
EXPECT: пересчёт по сидам SeedSequence([20261114, 269, r]), r = 0…199, побитно = `S_TA_SYN.csv` и ключу `S.TA.SYN`; `admitted` выведен из частей (а), (б), (в) кодом; sha выходов до и после равны; код 0
EVIDENCE: 09:42 rc = 0; «--check: ok»; пересчёт R = 200, 189 с; k = 4 (k_bound True); (а) True (б) True (в) True; admitted = True; sha до/после равны (9 файлов)

## Y.G2 — правила допуска не тронуты
CHECK: python3 -W ignore -m models_v2.s18.ta_syn --check-rules
EXPECT: k — наименьшее из {1; 2; 3; 4} с mean g_C ≥ 0,5 % Q_or, иначе 4 и `k_bound = True`, посчитан до вызова процедуры; R = 200; пороги 0,15 и −0,15 % — литералы; мутанты ловятся; код 0
EVIDENCE: 09:45 rc = 0; «--check-rules: ok»; g_C % Q_or по k: 0,0116 / 0,0482 / 0,1027 / 0,1715 ⇒ k = 4, k_bound True (как по пробе); пойманы: R = 100, порог 0,13, порог −0,13, THR 0,004, k по выходу процедуры, k = argmax, умолчание R = 100 у run, TA-M14 (проверка мимо ta_syn.run)

## Y.G3 — синтетика не читает реальную RV
CHECK: python3 -W ignore -m models_v2.s18.ta_syn --check-iso
EXPECT: AST и перехват `pd.read_parquet`: колонки `rv` не читаются; Y — единственный вход потерь рекурсии; мутант «Y := реальная RV» ловится; код 0
EVIDENCE: 09:39 rc = 0; «--check-iso: ok»; чтений rv 0; series вызван 5 раз, каждый раз с Y истины; пойманы мутанты inputs(rv=True), Y := реальная RV в истине, series на реальной RV (чтение rv подменяется пустышкой — реальный rv не читался и мутантами)

## Y.G4 — истина в классе и мера верна
CHECK: python3 -W ignore -m models_v2.s18.ta_syn --check-truth
EXPECT: g_1(«нулевой») = 0 точно; F с фиксированным α* на Y = F* побитно для «нулевого», «скорости», «средней скорости»; e(F) ≥ 0; Z = `iv_syn.noise`; мутанты «g с выбранным α», «e со знаком минус» ловятся; код 0
EVIDENCE: 09:46 rc = 0; «--check-truth: ok» (k = 1, 4); пойманы TA-M17: g с выбранным α, e со знаком минус, e(F*) ≠ 0

## Y.G5 — тесты листа
CHECK: python3 -m pytest tests/test_s18_ta_syn*.py -q
EXPECT: все прошли; мутанты TA-M8, M14, M17, M18 — в копии, каждый роняет хотя бы один тест
EVIDENCE: pending — тесты пишет тестировщик (не автор); не запускалось кодером
