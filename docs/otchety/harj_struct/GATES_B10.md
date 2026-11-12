# GATES — спецификация Б10 до счёта (Ж-260), arhitektor, 12.11.2026

Записан в 16:21 по `date`, после первых прогонов `repro.py` и `nest.py` (16:06–16:10; своя ошибка — первая строка `S_B10_SPEC.md`). EVIDENCE — из повторного прогона после записи (16:21:45–16:21:56), коды возврата 0.
`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/s_b10`. Скрипты только читают сохранённые ряды и код; запуск из корня проекта.

## G1 — п. 1: формула F = B^(1−π)·C^π·e^{βg} при нулевых параметрах воспроизводит W5-G
CHECK: PYTHONPATH=. python3 -W ignore <sp>/repro.py
EXPECT: строка «B_mix^(1-π)·cfg8^π·e^{βg} против w5g.F: max отн. 0.00e+00»
EVIDENCE: «B_mix^(1-π)·cfg8^π·e^{βg} против w5g.F: max отн. 0.00e+00»; rc 0 (16:21)

## G2 — п. 2: π восстановлено по коду — E1.run над cfg8 = x1 побитно; слои над cfg8 = W5-G; слои над rck.C = S-RCK
CHECK: PYTHONPATH=. python3 -W ignore <sp>/repro.py
EXPECT: «E1.run над cfg8: π = x1.pi побитно True | F = x1.F побитно True | a0, a1 побитно True True»; «layers(cfg8): F = w5g.F побитно True | β = w5g.beta побитно True»; «layers(rck.C): F = rck.F побитно True | X1_V = rck.X1_R побитно True | π = rck.pi побитно True | β побитно True»
EVIDENCE: все три строки совпали дословно («… | 0.22 с»; «… | 0.23 с на вызов»); α: a0 = 0,05 в 1548 днях, a1 = 0,05 в 2157; π min 0.0050, max 0.9950; rc 0 (16:21)

## G3 — п. 3: собственное состояние PIT (порча C, b на днях ≥ D и RV пар t⁺ > D не меняет префикс), состояние S-RCK = rck.pi
CHECK: PYTHONPATH=. python3 -W ignore <sp>/nest.py
EXPECT: 6 строк «PIT: … True»; «собственное состояние S-RCK: π^base = rck.pi побитно True»
EVIDENCE: «PIT: порча C и b с 2020-07-02 / 2023-02-01 / 2025-08-01 не меняет π^base, π̃, X1, F, β до D: True (после D π^base изменился: True)»; «PIT: порча RV пар с t⁺ > 2020-07-02 / 2023-02-01 / 2025-08-01 не меняет π^base, β на днях ≤ D: True»; «собственное состояние S-RCK: π^base = rck.pi побитно True; βg_own против архивного βg: max |Δ| 9.46e-04»; rc 0 (16:21)

## G4 — п. 4: четыре сравнения Ж-260 в сводке рядов; основание S-B10C — архивное π S-RCK несовместимо с его выпуском
CHECK: python3 <sp>/spec_chk.py; PYTHONPATH=. python3 -W ignore <sp>/repro.py
EXPECT: «п. 4: (а) (б) (в) (г) в сводке: True»; «S-RCK: первый активный день 2020-08-03; |π_RCK − π_X1| = 0 до него: True; после: max 0.6382, медиана 0.02888»
EVIDENCE: «п. 4: (а) (б) (в) (г) в сводке: True»; «S-RCK: первый активный день 2020-08-03; |π_RCK − π_X1| = 0 до него: True; после: max 0.6382, медиана 0.02888, доля ≠0 0.998»; rc 0 оба (16:21)

## G5 — п. 5: путь калибровки при b ≡ 0 вкладывает прежние слои побитно (cfg8, rck.C, rcd.C); ветка при b = 0 нужна
CHECK: PYTHONPATH=. python3 -W ignore <sp>/nest.py
EXPECT: три строки «layers_b(…, b ≡ 0): F = layers.F True, = сохранённому True; X1 = layers.X1_V True; π = layers.pi True; β True»; «calib(π, s, b = 0) = π побитно: True»; «expit(logit π) ≠ π побитно на 39 из 2198»
EVIDENCE: три строки для cfg8, rck.C, rcd.C — все True; «calib(π, s, b = 0) = π побитно: True»; «expit(logit π) ≠ π побитно на 39 из 2198 дат (max отн. 4.4e-16)»; rc 0 (16:21). Н1–Н4 и Н6 проверяет код листов (гейты M.G1, W.G2): кода ещё нет, до счёта проверяется только прототип пути — это сделано; ABANDON не требуется

## G6 — п. 6: правило COMP и нулевое распределение объявлены с порогами
CHECK: python3 <sp>/spec_chk.py
EXPECT: «п. 6: ρ_PK ≤ −0,5, R_c ≥ 0,5, 0,005, нулевое распределение: True». Полнота содержания (разложение P/K/Bt, меры, устойчивость) — РУЧНОЙ: смысл раздела командой не проверить; проверяющий читает разд. 6
EVIDENCE: «п. 6: ρ_PK ≤ −0,5, R_c ≥ 0,5, 0,005, нулевое распределение: True»; rc 0 (16:21). Ручная часть: тождество разд. 6.1 проверено алгебраически (раскрытие ½(π̃ + π)(ln C − ln cfg8) + (π̃ − π)·½(ln C + ln cfg8) = π̃ ln C − π ln cfg8); численная проверка ≤ 10⁻¹² — гейт E2.G1 листа

## G7 — п. 7: таблица отличий (W6, S-RL1, S-RCD и совместные обучения проекта); строк S-B10* в реестре нет
CHECK: python3 <sp>/spec_chk.py
EXPECT: «п. 7: строк таблицы отличий: ≥ 10 | W6, S-RL1, S-RCD: True»; «ALL_TRIALS: строк с id S-B10*: 0»
EVIDENCE: «п. 7: строк таблицы отличий: 15 | W6, S-RL1, S-RCD: True»; «ALL_TRIALS: строк с id S-B10*: 0 | всего строк: 134»; rc 0 (16:21)

## G8 — п. 8: критерии, пороги этапа S, N 863 / 3431, B10-DEC, пометка «не независимая проверка»
CHECK: python3 <sp>/spec_chk.py
EXPECT: «п. 8: пороги … True | H-B10a, H-B10b, H-B10R, A-B10, B10-DEC: True | пометка «не независимая проверка»: True»
EVIDENCE: «п. 8: пороги 0,415 / 0,50 / 1,00, K = 22, N 863 / 3431: True | H-B10a, H-B10b, H-B10R, A-B10, B10-DEC: True | пометка «не независимая проверка»: True»; rc 0 (16:21)

## G9 — п. 9: D_M неизменен — sha d, t⁺, RV одинаковы у окна M, rcd, rck, w5g
CHECK: PYTHONPATH=. python3 -W ignore <sp>/repro.py
EXPECT: четыре строки «n 2198 sha(d) e2cf130efaa4c1d9 sha(t+) cb083675964ec376 sha(rv) d29d862ecbbc539f»
EVIDENCE: «окно M / rcd / rck / w5g  n 2198 sha(d) e2cf130efaa4c1d9 sha(t+) cb083675964ec376 sha(rv) d29d862ecbbc539f» — четыре одинаковые; t⁺ 2018-01-04…2026-11-10; rc 0 (16:21)

## G10 — п. 10: листы реализации с гейтами и обязательными мутациями (№ 99–103, 123, 144, 145, 146, 164, 174, 178)
CHECK: python3 <sp>/spec_chk.py
EXPECT: «п. 10: обязательные № присутствуют: True | класс «закрыто + 1»: True | нет: []»; «листов: 5»
EVIDENCE: «п. 10: обязательные № присутствуют: True | класс «закрыто + 1»: True | нет: []»; «п. 10: листов: 5 | гейтов листов: 19»; rc 0 (16:21)

## G11 — п. 11: 5 строк реестра; N = max n по S.*.registered + 5
CHECK: python3 <sp>/spec_chk.py
EXPECT: «п. 11: строки реестра: ['S-B10', 'S-B10P', 'S-B10F', 'S-B10C', 'S-B10S']»; «CHECKPOINT: max n 858, max n_wide 3421 -> N 863, N_wide 3431; в тексте: True, True»
EVIDENCE: обе строки совпали дословно; rc 0 (16:21)

## G12 — диагностика до счёта (разд. 2.3, 1.4): ω по пулам и знак балла b в нуле
CHECK: PYTHONPATH=. python3 -W ignore <sp>/nest.py
EXPECT: «ω_s по пулу (PIT): s=0 0.0346…0.0478 …; s=1 0.0454…0.0609 …»; «s=0 > 0 в 75 из 75 мес. …; s=1 > 0 в 0 …»
EVIDENCE: «ω_s по пулу (PIT): s=0 0.0346…0.0478 (медиана 0.0391); s=1 0.0454…0.0609 (медиана 0.0484)»; «балл ∂L_R/∂b_s в нуле (архивное состояние): s=0 > 0 в 75 из 75 мес., медиана 4.61e-04; s=1 > 0 в 0, медиана -1.78e-04»; «активных месяцев R: 75 с 2020-08-03»; rc 0 (16:21)

## G13 — ничего не обучено и не записано: нет B10/, модулей и тестов b10; реестр и CHECKPOINT не изменены
CHECK: python3 <sp>/spec_chk.py; shasum -a 256 docs/otchety/harj_x1/CHECKPOINT.json docs/otchety/harj_x1/ALL_TRIALS.csv
EXPECT: «каталог B10 есть: False | модулей b10_*: 0 | тестов b10: 0»; sha b05a22dd998e14dc…, ffdac1dca051bb4c…
EVIDENCE: «выходов Б10: каталог B10 есть: False | модулей b10_*: 0 | тестов b10: 0»; b05a22dd998e14dc (CHECKPOINT.json), ffdac1dca051bb4c (ALL_TRIALS.csv) — равны sha входов задания; rc 0 (16:21)

## G14 — записаны только файлы владения
CHECK: find docs/otchety models_v2 tests data/regen -newermt "2026-11-12 16:00" -type f
EXPECT: только docs/otchety/harj_struct/S_B10_SPEC.md и docs/otchety/harj_struct/GATES_B10.md
EVIDENCE: «docs/otchety/harj_struct/S_B10_SPEC.md», «docs/otchety/harj_struct/GATES_B10.md»; rc 0 (16:21:56). Скрипты — только в `<sp>`

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 14 из 14; ABANDON: 0; pending: 0
