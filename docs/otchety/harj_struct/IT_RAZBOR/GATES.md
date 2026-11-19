# GATES — IT_RAZBOR (Ж-298), 19.11.2026

Один процесс за раз, `OMP_NUM_THREADS=1`. Код `scripts/it_razbor/`, данные `data/regen/harj_struct/IT_RAZBOR/`.

G1. sha боевых IT/GT/CHECKPOINT/ALL_TRIALS до и после — без изменений.
CHECK: `shasum -a 256 -c protected_before.txt` (22 файла, scratchpad `it/vosst/`) после всех запусков; `git status` не показал правок `models_v2`, IT, GT.
EXPECT: все OK.
EVIDENCE: `grep -vc ": OK"` → 0 (все 22 OK).

G2. sha кода и замыкания = `IT/ADMIT.json → sha256` (до расчёта).
CHECK: `run.py`.
EXPECT: расхождений 0.
EVIDENCE: «sha: files 11, closure 54, расхождений 0».

G3. Одно воспроизведение 280 прогонов, parquet по миру + манифест.
CHECK: `run.py`; `ls data/regen/harj_struct/IT_RAZBOR`.
EXPECT: 12 parquet + MANIFEST.json.
EVIDENCE: «прогонов 280, 85 с»; 12 parquet + MANIFEST.json в каталоге.

G4. Побитная сверка всех полей `result` и строк stdout.
CHECK: `run.py` → «сверка: …»; `SVERKA.md`.
EXPECT: расхождений 0.
EVIDENCE: «сверка: 117 полей, расхождений 0» (включая per_seed по 50 seeds, groups, share_halves, diag_*, A-F, fail.syn, k, 6+10 строк stdout).

G5. Тождество веса выпуска и π_next; сверка формулы Ж-297.
CHECK: `analyze.py`, раздел «Контроль» `TABLE.md`.
EXPECT: несовпадений 0.
EVIDENCE: π_next ≠ π(i′): 0 в мирах a, b, c; F(π_next) ≠ F выпуска: 0; max |ΔR − формула| ≤ 6,7e-16.

G6. Таблица `TABLE.md/csv` и `RAZBOR_IT.md`.
CHECK: `ls`.
EXPECT: файлы есть, F* помечена оракульной диагностикой.
EVIDENCE: файлы есть, пометка в обоих.

G7. Тест с мутантами.
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_it_razbor.py`
EXPECT: passed.
EVIDENCE: «5 passed in 0.24s» (3 мутанта пойманы).

G8. Повторный запуск отказан без записи; каталог W14/IT не появился.
CHECK: второй запуск `run.py`; `ls data/regen/harj_struct | grep -c W14`.
EXPECT: отказ; 0.
EVIDENCE: «отказ: … уже содержит выход», rc=2; W14: 0.
