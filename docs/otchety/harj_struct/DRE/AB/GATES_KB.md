# GATES — К-Б: `dab_syn.py`, `dab_syn_pre.py`, `dab_syn_chk.py`, `AB/REG.json` (kodir-автор, Ж-308, 24.11.2026; записано до кода, 11:4x по `date`; EVIDENCE — 12:1x)

Все команды — из корня проекта с `PYTHONPATH=.` (`P="env PYTHONPATH=. python3 -W ignore"`). `$S` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/kb`. Реальная колонка rv не читается; seeds только 49800…49899 (допуск 50100…50199, проверяющий 50001…50099 не использовать). Боевые `AB/FREEZE.json`, `AB/ADMIT.*` не создаются.

## G1 — файлы ≤ 500 строк, компиляция
CHECK: `wc -l models_v2/s18/dab_syn.py models_v2/s18/dab_syn_pre.py models_v2/s18/dab_syn_chk.py; python3 -m py_compile models_v2/s18/dab_syn.py models_v2/s18/dab_syn_pre.py models_v2/s18/dab_syn_chk.py`
EXPECT: каждый ≤ 500, rc 0
EVIDENCE: 342 / 468 / 207 строк; py_compile rc 0

## G2 — `--pre` ok (inputs, frame, nest, grad, kkt, norm, fix, pit, seeds, scan, reg), включая A-FP на шести мирах и сторож seeds
CHECK: `$P -m models_v2.s18.dab_syn_chk --pre`
EXPECT: каждая проверка `ok`, последняя строка `pre: ok`, rc 0; «только чтение … равны: True»
EVIDENCE: **FAIL ровно одной проверки — fix, на двух мирах из шести**: wc (seed 49805, месяц 67) и wabm (49806, месяц 97) отказали внутри `dab_core.fit` («ни один старт не выполнил условие оптимальности», max |∇f| 3,8·10⁻⁶ / 7,8·10⁻⁷). Остальные: inputs, frame (S 918, 1548, 44 месяца, «верх» 143), nest, grad (65 точек, 6,6·10⁻⁷, изломов 2), kkt (нарушение 0,00), norm, pit (2 d* + ξ + «закрыто + 1»), seeds, scan, reg — ok; A-FP побитно на w0, wab, wa, wb и на игрушечной Ms (≥ 3 месяца вручную). Причина отказа — дефект `dab_core` (см. отчёт): излом по одной координате, у другой |∂f| = 3,5·10⁻⁸ > TOL_KKT 1e-8. 142 с

## G3 — `--smoke` на seeds разработки: числа печатаются; пороги Δ_co/Δ_av ≥ 0,10, share_j, share_co ≥ 0,40
CHECK: `$P -m models_v2.s18.dab_syn_chk --smoke` (целиком ≈ 12–13 мин — не уместился в 10 мин лимит инструмента; выполнен двумя частями тем же кодом `dab_syn.syn`, `$S/smoke_part.py w0` и `… wab,wa,wb,wc,wabm`)
EXPECT: печать B8 (5), B8w, Δ_co/Δ_av, share_j, share_co, идентифицируемость, время
EVIDENCE: W0 (42 из 50 без отказа): B8 (5) 0,058 %, B8w 0,016 %; W-ab (19 из 20): Δ_co/Δ_av 0,423, share_j 0,553, share_co 0,604 — пороги не нарушены, запас малый; отказов KKT: w0 8 из 50, wab 1 из 20, wa 1 из 5, wb 1 из 5, wc 0, wabm 0 → A-KKT на допуске не пройдёт. Время: 402 с + 300 с

## G4 — результат не зависит от числа процессов (1 и 3 процесса, три реализации, побитно по q, q_μ, оценкам, оракулам)
CHECK: `$P $S/g4_procs.py`
EXPECT: `g4 ok`, rc 0
EVIDENCE: w0 49811, wab 49863, wab 49864 — побитно равны; 97 с (1 процесс) / 44 с (3); `g4 ok`

## G5 — `--lock-test`: отказ без FREEZE до замка; при sha ≠ FREEZE до замка; замок до расчёта; повтор при замке / результате отказан до расчёта; исключение в середине оставляет замок; повторная заморозка отказана; боевых FREEZE / ADMIT.* нет
CHECK: `$P -m models_v2.s18.dab_syn_chk --lock-test; ls docs/otchety/harj_struct/DRE/AB/`
EXPECT: `lock-test: ok`; в каталоге AB нет FREEZE.json, ADMIT.json, ADMIT.lock
EVIDENCE: `lock-test: ok; 40 с`; все отказы выведены; в каталоге AB нет FREEZE.json, ADMIT.json, ADMIT.lock

## G6 — сторож seeds: миры и `evaluate` отказывают для 50100…50199 без `admit=True`; режимы вне 49800…49899 отказывают
CHECK: `$P $S/g6_seeds.py`
EXPECT: `g6 ok`, rc 0
EVIDENCE: `g6 ok` (4 seeds × 6 миров × 2 входа отказаны; допуск 50100…50189, пересечений с разработкой нет)

## G7 — известные ответы: `share`, `price`, `cost`, оракул 1-D на игрушке (μ = F(a*, 0) → a_o = a*, μ = F(0, b*) → b_o = b*)
CHECK: `$P $S/g7_known.py`
EXPECT: `g7 ok`, rc 0
EVIDENCE: `g7 ok` (a_o 0,5000000000000003; b_o 0,2999999999663325)

## G8 — `REG.json`: `"v": "dab-reg-1"`, team AB, четыре строки с ролями, card_sha256 = sha CARD.md, разбор `dab_reg.load_reg`
CHECK: `$P $S/g8_reg.py`
EXPECT: `g8 ok`, rc 0
EVIDENCE: `g8 ok`, замечаний нет (card_sha256 8b2ae208…)

## G9 — в `dab_syn*` нет чтения реальной rv и файлов данных, `np.roll`/`ffill`; генератор не зовёт `dab_core`, `dab_rule`, `drg_rule`
CHECK: входит в `--pre` (проверка scan)
EXPECT: `scan: ... True`
EVIDENCE: `scan: ok` (в `--pre` выше)

Закрыто: 8 из 9; **G2 — не закрыт (красный fix из-за дефекта `dab_core`); G3 закрыт по печати чисел, но условия допуска на seeds разработки показывают A-KKT-отказы**. Боевые FREEZE.json / ADMIT.* не созданы.
