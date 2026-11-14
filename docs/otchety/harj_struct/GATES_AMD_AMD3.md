# GATES — AMD-3 (kodir): `models_v2/s18/amd_run.py`, `data/regen/harj_struct/AMD/reps.parquet`; 14.11.2026, 09:14–09:2x по `date`

### G3.1 — все задачи посчитаны, части согласованы с ключом кода
CHECK: `python3 -W ignore -m models_v2.s18.amd_run --check`
EXPECT: `--check: ok`, код 0
EVIDENCE: `--check: ok`, rc=0 (288 строк = 9 ступеней × 2 сценария × 2 ряда × 8 повторов; ключ кода 7c096b48c95bf7f8; λ_fix = 0,1 = мода λ* L3 «память» AM; READ_LOG без rv)

### G3.2 — реестр и CHECKPOINT не тронуты счётом
CHECK: `shasum -a 256 docs/otchety/harj_x1/CHECKPOINT.json docs/otchety/harj_x1/ALL_TRIALS.csv` до и после `--write`
EXPECT: суммы равны
EVIDENCE: до и после совпали (CHECKPOINT 2e6e616a…fdad, ALL_TRIALS 05ed6072…d9db); diff пуст

## Реестр
закрыто 2 из 2; ABANDON: 0; D-ext реализован (`--write-ext`), не запускался (по заданию).
