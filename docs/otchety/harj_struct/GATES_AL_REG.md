# GATES — листы AL-REG/RUN, AL-EVAL (ветка DEC-0д), AL-DOC (кодер, 14.11.2026)

Гейты — копия `GATES_AL.md` (R.G1, R.G2–R.G4, E.G1–E.G3, O.G1–O.G2) в части, доступной до боевой записи. Боевых записей кодер не делал: все прогоны — на копиях `CHECKPOINT.json`, `ALL_TRIALS.csv`, `S_AL_*.csv` в каталоге сессии через переменные AL_TRIALS, AL_CKPT, AL_DIR, AL_REP.

## R.G1 — регистрация (al_reg)
CHECK: `python3 -W ignore -m models_v2.s18.al_reg --check` (боевой запуск — после `--register` по команде дирижёра)
EXPECT: `check ok`, код 0; ветка «допуск не пройден»: 5 строк «не запускалось: допуск AL-SYN не пройден (Ж-270)», N 877 / N_wide 3459 не выросли
EVIDENCE: на копиях — `--register`: n_base 877 / 3459, N 877 / 3459, ветка syn; `--check`: ok, код 0; повторный `--register`: отказ «уже зарегистрированы». Боевой — pending (до команды дирижёра `check` даёт FAIL: строк 0 из 5)

## R.G2–R.G4 — прогон (al_run)
CHECK: `python3 -W ignore -m models_v2.s18.al_run --run all` при admitted = False
EXPECT: отказ «нет пройденных S.AL.TUNE … и допуска S.AL.SYN (admitted = True)», код ≠ 0, до чтения RV
EVIDENCE: на копиях: отказ, как ожидается. `--check-nest`, `--check`, `--check-repro` для al_run не реализованы: прогона нет (допуск не пройден); при admitted = True — отдельный лист ❓
ABANDON: R.G2, R.G3, R.G4 (не применимы при admitted = False; причина — путь AL-DEC-0д)

## E.G1–E.G3 — оценка (al_eval --write-dec0 / --check)
CHECK: `python3 -W ignore -m models_v2.s18.al_eval --check`
EXPECT: `S-AL eval --check: ok`; таблица DEC = `dec0` по ключам, ключ `S.AL.eval` ↔ sha таблицы, sha CSV = ключам, sha файлов до и после равны
EVIDENCE: на копиях: `--write-dec0` → `--check` ok код 0; повторный `--write-dec0` — отказ. Боевой — pending. E.G1 (Холм, SPA, MCS) и E.G3 (годы) при AL-DEC-0д не применимы — ABANDON: E.G1, E.G3 (нет рядов)

## O.G1–O.G2 — отчёт (al_doc)
CHECK: `python3 -W ignore -m models_v2.s18.al_doc --check`
EXPECT: `S-AL doc --check: ok`, код 0
EVIDENCE: на копиях: `--write` → `--check` ok код 0. Боевой — pending (после `--write-dec0` и появления `S_AL_SYN_VERIFY.md` отчёт пересобрать `--write`)
