# GATES_AM_EVAL — лист AM-EVAL (оценка пилота К2, `S_AM_SPEC.md` разд. 6, 10), 13.11.2026 18:54 по date

Владение: `models_v2/s18/am_eval*.py` (7 файлов: `am_eval`, `_cfg`, `_tab`, `_gd`, `_chg`, `_par`, `_chk`), `docs/otchety/harj_struct/S_AM_{TABLE,STATS,GUARD,YEARS,SPA,MCS,POWER,PARAMS,SEL,DEC,CHANGE}.csv`, ключ `S.AM.eval`.
**Статус: код готов, боевой записи нет.** Рядов `AM/{am,amt,amx,amp}.parquet` и ключа `S.AM.registered` ещё нет; ни `S_AM_*.csv`, ни `S.AM.eval` в боевом CHECKPOINT не писались. Проверка — на подставных рядах в scratchpad (копии `rck.parquet` с известным возмущением ln F; пути `rep`, `ckpt`, `amdir` — параметры функций).

## E.G1 — оценка на реальных рядах (после AM-RUN)
CHECK: python3 -W ignore -m models_v2.s18.am_eval --check
EXPECT: d, t_plus, rv всех рядов = rck побитно; Σ вкладов лет = Δ (1e-12); NW-8; B = 10 000; Холм N = 877 / 3459 из `S.AM.registered`, m = 10; `S.AM.eval` записан раньше таблиц с p; AM-DEC выведен по порядку разд. 6.6; DX-LVL и разд. 6.4 посчитаны; выходы до и после равны; код 0
EVIDENCE (случай AM-DEC-0, 13.11 20:02 по date; допуск AM-SYN (а) не пройден, регистрация 20:00:51 со статусом «не запускалось», N = n_base = 873 / 3451, рядов S-AM нет): `am_eval --write-dec0` → «AM-DEC-0 записан», rc 0; `am_eval --check` (режим DEC-0: таблица = `dec0` по `S.AM.SYN`, ключ с хэшем таблицы) → «S-AM eval --check: ok», rc 0. sha256 CHECKPOINT до 5cd4026e… → после записи bb5df2c0… (изменение — только добавленный ключ `S.AM.eval`; остальные 55 ключей равны побитно по сравнению json с копией до записи); после `--check` bb5df2c0… без изменений; `ALL_TRIALS.csv` 05ed6072… до и после; `S_AM_DEC.csv` d9eaa338… = хэш в ключе, не менялся `--check`. В DEC: AM-DEC-0 с числами из `S.AM.SYN` (share_s 0,1371 < 0,15; Δ к S-AMT −0,155 %, к S-AMP −0,1054 %, k = 0; (в) пройден), ответ Ж-268 «нет: AM-DEC-0, скорость памяти на реальных данных не проверялась — допуск не пройден»; решение — владелец. Полный режим (случай допуска пройден, 4 ряда): на подставных рядах — G3 ниже; на реальных не применим (рядов нет и не будет).

## E.G2 — тесты листа (пишет тестировщик, `tests/` не трогаю)
CHECK: python3 -m pytest tests/test_s18_am_eval*.py -q
EXPECT: все прошли
EVIDENCE: pending (тестов нет — лист тестировщика)

## G3 — механика на подставных рядах (самоконтроль кодера; скрипты в scratchpad `am_eval/`: `am_eval_syn.py`, `scen.py`, `dec0.py`)
CHECK: python3 -W ignore <scratchpad>/am_eval/am_eval_syn.py ; python3 -W ignore <scratchpad>/am_eval/scen.py ; python3 -W ignore <scratchpad>/am_eval/am_eval_syn.py mut
EXPECT: известный ответ: ln F_AM = ln F_RCK + 0,02·sign(ln(RV/F)) на активных днях — Δ(S-AM к S-RCK) таблицы = ручной QLIKE; Σ вкладов лет = Δ; с. о. ln(F/F) на активных днях = независимому np.std; пять ветвей AM-DEC выводятся (1, 2, 3, 4, 5) и AM-DEC-0; ответ «да» только при AM-DEC-1; мутации ловятся
EVIDENCE: Δ таблицы −3,362768 % = ручной −3,362768; невязка Σ вкладов 1,3e-14; с. о. активных 0,018769 = независимое 0,018769; сценарии: AM-DEC-1 / -5 / -3 / -4 / -2 получены ожидаемыми подменами рядов (S-AM хуже S-RCK → 5; S-AMX лучше → 3; S-AMP лучше → 4; слой X1_R(S-AM) хуже → 2), `check` = ok во всех; AM-DEC-0: `write_dec0` + `check` = [], подмена кода в таблице ловится. Мутации ловятся `check`: N реестра подменён (N − n_base ≠ 4, N Холма, хэши), подмена qlike в таблице, ключ `S.AM.eval` позже таблиц, ответ «да» вне AM-DEC-1 (таблицы ≠ пересчёту + ключ ≠ DEC). Реальные CHECKPOINT и `docs/otchety/harj_struct` не изменены (проверено ls/grep: нет `S_AM_*.csv`, 0 вхождений `S.AM`).
