# GATES_AM_SYN — лист AM-SYN (кодер), 13.11.2026, время по `date` 19:05–19:08

## Y.G1 — проход 4 рядов совпадает с протоколом R
CHECK: python3 -W ignore -m models_v2.s18.am_walk --check
EXPECT: 106 переоценок; 75 активных месяцев с 2020-08-03; decide и blocks — объекты r_walk; n_train равны у четырёх; выходы до и после равны; код 0
EVIDENCE: «переоценок 106»; AM, AMT, AMX, AMP: «активных месяцев 75, с 2020-08-03»; «выходы и входы до и после равны: True»; «--check: ok»; код 0 (≈ 27 с). Подмена `r_walk.decide` меняет проход S-AMX (путь идёт через `r_walk.decide`).

## Y.G2 — PIT прохода боевым путём; AM-M6, AM-M14, AM-M16 ловятся
CHECK: python3 -W ignore -m models_v2.s18.am_walk --check-pit
EXPECT: 3 месяца (seed 0), 4 ряда, через `am_walk.walk`; мутанты ловятся; код 0
EVIDENCE: месяцы D = 2023-11-01, 2024-07-01, 2025-08-01; порча Y пар t⁺ > D не меняет θ, λ*, w, G, c, m, n_train, C до конца месяца D и итог F до первого дня месяца D; walk вызван 12 раз; «мутант AM-M14 … вызовов walk 0 (≠ 12 ⇒ ловится)»; мутанты «закрыто + 1» (S-AM, S-AMX) и «пул только S-AMP короче» (n_train) ловятся; «--check-pit: ok»; код 0 (≈ 170 с).

## Y.G3 — синтетика не читает реальную RV; Z = iv_syn.noise; AM-M15 ловится
CHECK: python3 -W ignore -m models_v2.s18.am_syn --check-iso
EXPECT: NaN вместо rv окна M — выходы побитно те же; Z повторов 0, 1 = iv_syn.noise; мутант «слои над реальной rv» ловится; код 0
EVIDENCE: «Z (повторы 0, 1) = iv_syn.noise; NaN вместо реальной rv — выходы AM, AMX побитно те же; слои над реальной rv — отличаются»; AST: все `W.ctx` с явной rv; «--check-iso: ok»; код 0.

## Y.G4 — допуск записан по правилу разд. 5; k выбран по g_s до прохода
CHECK: python3 -W ignore -m models_v2.s18.am_syn --check
EXPECT: CSV и ключ `S.AM.SYN` согласованы; g_s по сетке и k равны пересчёту; adm (а), (в) выведены с порогами 0,15 и −0,15 %; выходы до и после равны; код 0
EVIDENCE: g_s(k) = 0,00275064 / 0,00234128 / 0,00806075 / 0,0362537 / 0,0882705 (k = 0; 0,5; 1; 2; 3); Q_or 0,232633; k = 0, k_real = 0; (а) share_s 0,137 (< 0,15), Δ(AM−AMT) −0,155 %, Δ(AM−AMP) −0,105 % → НЕ пройден; (в) +0,029 / −0,016 / +0,015 % → пройден; admitted = False; «--check: ok»; код 0. Исправлен знак ln F* в оракуле (19:17): oracle_dq_pct mem/real −4,384 %, level −0,480 %, null −0,525 %; независимый пересчёт Qo = mean(Z − ln Z − 1) на активных днях = ℓ(Y, +ln F*) = 0,232633 = Q_or; прочие 147 строк CSV и все прочие ключи CHECKPOINT побитно те же.

## Y.G5 — тесты листа
CHECK: python3 -m pytest tests/test_s18_am_walk*.py tests/test_s18_am_syn*.py -q
EXPECT: все прошли
EVIDENCE: pending — тесты пишет тестировщик

## Реестр
закрыто 4 из 5 (Y.G5 — тестировщик); ABANDON: 0; pending: 1
