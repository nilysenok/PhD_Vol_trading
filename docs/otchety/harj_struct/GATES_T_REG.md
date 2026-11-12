# GATES — S-T-REG/RUN (регистрация пяти рядов, прогон, W.G2, W.G4), kodir, 12.11.2026

Спецификация: `S_T_SPEC.md` разд. 10, 11.2, 11.3, 12.2. Порядок строгий: регистрация до любого прогноза (registered_at 12.11.2026 22:13:29).

## R.G1 — реестр: 5 строк по id, ключ S.T.registered, до прогноза
CHECK: python3 -W ignore -m models_v2.s18.t_reg --check
EXPECT: check ok; 5 строк; одна registered_at; N = n_base + 5 (C0 истинно); registered_at раньше mtime любого T/{rckt,...}.parquet
EVIDENCE: rc 0 до прогноза (22:13): «check ok: строк 5; registered_at ['12.11.2026 22:13:29']; parquet в T: 0; N 868 / N_wide 3441»; повтор после прогона: «check ok … parquet в T: 5; N 868 / N_wide 3441». Закрыт.

## RUN.G1 — пять parquet по 2198 строк, время каждого ряда
CHECK: python3 -W ignore -m models_v2.s18.t_run --run all
EXPECT: пять файлов T/{rckt,rcktp,rckts,rckt0,rcdt}.parquet по 2198 строк; время ряда < 5 мин (иначе стоп, разд. 12.2)
EVIDENCE: rc 0. rckt 2 с (первый запуск, одиночно), rcktp 2 с, rckts 3 с, rckt0 2 с, rcdt 4 с; во всех «2198 строк». Закрыт.

## W.G2 — PIT-проверка прохода (разд. 11.3)
CHECK: python3 -W ignore -m models_v2.s18.t_walk --check-pit
EXPECT: --check-pit: ok
EVIDENCE: rc 0; 15 строк (3 месяца × 5 рядов), во всех три проверки True; «--check-pit: ok». Закрыт.

## W.G4 — проверка выходов (разд. 11.3)
CHECK: python3 -W ignore -m models_v2.s18.t_walk --check
EXPECT: --check: ok
EVIDENCE: rc 0; все 5 рядов: 2198 строк, 75 активных месяцев с 2020-08-03, d/t_plus/rv/cfg8 = rck; «sha256 выходов до/после равны: True (7 файлов)»; «--check: ok». Закрыт.

## ABANDON
(нет)

## Реестр
закрыто 4 из 4; ABANDON: 0; pending: 0 (R.G2 pytest закрывает дирижёр)
