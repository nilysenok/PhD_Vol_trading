# GATES — AMD-4 и AMD-5 (kodir): `amd_tab.py`, `AMD_LADDER.csv`, `amd_doc.py`, `AMD_REPORT.md`; 14.11.2026, 09:2x по `date`

### G4.1 — L4 воспроизводит прежний допуск
CHECK: `python3 -W ignore -m models_v2.s18.amd_tab --check-repro`
EXPECT: `--check-repro: ok`, код 0
EVIDENCE: `--check-repro: ok`, rc=0 (23 ключа `S_AM_SYN.csv` побитно, max расхождение 0,0; share_s «память» AM = 0.137061131983525)

### G4.2 — λ_fix, вердикты, тождество телескопа, перестановка выведены кодом по правилу разд. 5
CHECK: `python3 -W ignore -m models_v2.s18.amd_tab --check`
EXPECT: `--check: ok`, код 0
EVIDENCE: `--check: ok`, rc=0 (пересчёт = `AMD_LADDER.csv`, 547 строк; расхождение телескопа 2,2e-16; λ_fix = 0,1 = мода L3 «память» AM; sha256 выходов, CHECKPOINT, ALL_TRIALS до и после равны)

### G5.1 — отчёт выведен из таблицы, первая строка — ответ
CHECK: `python3 -W ignore -m models_v2.s18.amd_doc --check`
EXPECT: `--check: ok`, код 0
EVIDENCE: `--check: ok`, rc=0 (отчёт = генерация из таблицы; все числа отчёта есть в таблице; в генераторе нет float и чисел в текстах; первая строка «**Ответ:…»; sha256 выходов до и после равны)

## Реестр
закрыто 3 из 3; ABANDON: 0. Отступление: `amd_tab.py` 250 строк (> 200), `build` > 40 строк — помечена `# xtask: длинная`.
