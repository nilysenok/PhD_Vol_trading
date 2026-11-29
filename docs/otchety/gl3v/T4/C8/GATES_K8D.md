# GATES_K8D — лист K8-4, код и проверка на синтетике (kodir, автор T4, цикл 8, 29.11.2026; правка кодера)

Файлы: `models_v2/gl3v/t4c8/run.py` (сторож, CLI), `run_calc.py` (счёт и правила карточек), `run_steps.py` (ступени), `run_perm.py` (к2), `run_io.py` (запись и `--check`); тесты `tests/test_gl3v_t4c8_d_{run,perm}.py`.
**Реальный счёт dev не запускался** (порядок канона: мутанты до счёта). Реестр не писался (0 строк `res,T4C8`, 36 `reg,T4C8`). Закрыто 5 из 6; **G6 красный (не закрыт)**: `--dry-run` на реальных входах отказывает — `code_sha` пакета ≠ регистрации.

G1 — свои тесты зелёные (сторож без регистрации и при чужих sha ничего не пишет; повторная запись иным содержимым — отказ; `--check` не пишет и ловит подмены; к2 — 19 перестановок блоками по 22, без `np.roll`, seed 1…19).
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_d_perm.py tests/test_gl3v_t4c8_d_run.py
EXPECT: passed, 0 failed
EVIDENCE: 25 passed

G2 — каждый файл ≤ 300 строк.
CHECK: wc -l models_v2/gl3v/t4c8/run*.py tests/test_gl3v_t4c8_d_*.py
EXPECT: каждый ≤ 300
EVIDENCE: run 148, run_calc 122, run_io 149, run_perm 30, run_steps 109; тесты 114 и 180

G3 — `--check` только читает (реестр и каталог неизменны, mtime те же); без рядов — «ряда ещё нет», rc 0.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c8.run --check
EXPECT: h1/h5/h22: ряда ещё нет; check: ок; rc 0
EVIDENCE: как ожидалось; тест `test_check_writes_nothing_and_passes_on_honest_run`

G4 — неизвестный аргумент / два режима / `--h` вне {1, 5, 22} — отказ до записи.
CHECK: pytest -q tests/test_gl3v_t4c8_d_run.py -k cli_unknown
EXPECT: passed
EVIDENCE: passed (в составе G1)

G5 — потоки: `num_threads` = 2 (`NUM_THREADS`, переменные OMP/BLAS до импорта numpy); процессов ≤ 2 — по одному h на процесс.
CHECK: pytest -q tests/test_gl3v_t4c8_d_run.py -k num_threads
EXPECT: passed
EVIDENCE: passed (в составе G1)

G6 — `--dry-run` на реальных входах: все 36 пар найдены, sha сходятся, rc 0.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c8.run --dry-run
EXPECT: rc 0
EVIDENCE: **ОТКАЗ, rc 1**: «code_sha или params_sha не совпали с регистрацией». Пары найдены (36), `params_sha` сходится, расхождение — `code_sha`: регистрация 5290fc1dc503…, сейчас 5796e0b8bc94…. Причина — `t4c8/lin_full.py` правился в 11:55:29, после регистрации в 11:55:03 (замыкание `reg.code_sha` включает его; файл вне моего владения). С подставленным sha регистрации входной контур зелёный: PIN четырёх единиц и рядов, кадры h1 21454, h5 21386, h22 21097 строк, 17 бумаг. Решает дирижёр: вернуть `lin_full.py` к версии регистрации или перерегистрировать.
