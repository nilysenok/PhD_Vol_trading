# GATES_AM_REG — лист AM-REG/RUN (копия R.G1–R.G3 из `GATES_AM.md`, EVIDENCE кодера, 13.11.2026 18:49 по date)

Статус листа: КОД ГОТОВ, ЗАПИСИ НЕТ. `--register` и `--run` не запускались (нет `S.AM.SYN`, нет разрешения дирижёра, нет `am_walk`). R.G1 и R.G2 на боевых файлах — pending. Проверено на копиях реестра и CHECKPOINT в scratchpad (`AM_TRIALS`, `AM_CKPT`, `AM_DIR`).

## R.G1 — реестр: 4 строки одной меткой после `S.AM.SYN` и до любого `AM/{am,amt,amx,amp}.parquet`; мутация AM-M12 ловится
CHECK: python3 -W ignore -m models_v2.s18.am_reg --check
EXPECT: строки S-AM, S-AMT, S-AMX, S-AMP; `S.AM.registered`: n = 877, n_wide = 3459 (или текущее + 4 / + 8), rows = 4, syn, spec_sha256 = sha `S_AM_SPEC.md`; registered_at раньше mtime всех выходов AM; код 0
EVIDENCE: pending на боевых файлах (регистрации не было). На копии (scratchpad `am_reg/`): отказ без `S.AM.SYN` до записи (файлы побайтно те же); после допуска `register` → «n_base = 873, n_wide_base = 3451; N = 877, N_wide = 3459», check: []; повтор отказан («уже зарегистрированы»); выход `am.parquet` с mtime раньше registered_at → check FAIL «registered_at … не раньше mtime». sha боевых ALL_TRIALS (334b817d54d146c1…, = prior_sha256 копии) и CHECKPOINT не менялись.

EVIDENCE БОЕВОЙ (13.11.2026 20:00:51 по date, случай «допуск не пройден», `S.AM.SYN.admitted` = False): `am_reg --register` → «n_base = 873, n_wide_base = 3451; N = 873, N_wide = 3451; допуск False», 4 строки; `am_reg --check` → «check ok: строк 4; registered_at 13.11.2026 20:00:51; прогнозных parquet в AM: 0; N 873 / N_wide 3451», код 0. ALL_TRIALS.csv: 149 → 153 строки, прежние 45406 байт побайтно те же (sha256 334b817d54d146c1… = prior_sha256), в конец добавлены ровно 4 строки; CHECKPOINT: diff — только вставка ключа `S.AM.registered` (rows 4, syn false), прочие ключи те же. sha до/после: ALL_TRIALS 334b817d54d146c1… → 05ed607227692356…, CHECKPOINT bb336aa5f6769bf1… → 5cd4026e0e4b45b4…. Статус строк — «не запускалось: допуск AM-SYN не пройден (Ж-268)» (текст разд. 9 дословно). R.G1 закрыт для случая «допуск не пройден»; формулировка EXPECT n = 877 неприменима (N не растёт).
`am_run --run amt` при admitted = False: «нет пройденного допуска S.AM.SYN — прогон отказан», код 1, `AM/` без прогнозных parquet.

## R.G2 — S-RCK не изменён; S-AMT ≡ S-RCK; мутация AM-M5 ловится
CHECK: python3 -W ignore -m models_v2.s18.am_run --check-nest
EXPECT: sha256 `rck.parquet` = 97d6fff21834f09e…; S-AMT против rck: λ*, w строго равны во всех 106 месяцах, F, C, π ≤ 1e-8 отн.; до 2020-08-03 все 4 ряда = rck.F побитно; код 0. Провал — стоп листа и разбор до причины
EVIDENCE: pending (амт-выхода нет). Проверено на `rck` как «S-AMT»: sha 97d6fff21834f09e, 106 месяцев; идентичная копия → []; F·(1+1e-6), λ·(1+1e-12), w+1e-15, F[неактивный]·(1+1e-12) → ловятся; без `amt.parquet` `--check-nest` → FAIL, код 1. `--run amt` на копии прошёл `gate()` и остановился на отсутствии `am_walk` (ничего не записано).

## R.G3 — тесты листа
CHECK: python3 -m pytest tests/test_s18_am_reg*.py -q
EXPECT: все прошли
EVIDENCE: pending — тесты пишет тестировщик.
