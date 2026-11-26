# GATES — T3-F (LightGBM), исправления цикла 1, 26.11.2026

Задание: `docs/zadaniya/2026-11-26_gl3v_volna5.md`, раздел T3-F. Причины: `mutations.md` № 214, `TEST_C1.md`. Тесты не менялись. Существующие файлы `data/regen/gl3v/T3/` не перезаписываются и не удаляются (снимок sha до работы — в scratchpad `T3F/T3_sha_before.txt`, 901 файл). Гейты написаны до первой правки кода.

Общая команда тестов: `OMP_NUM_THREADS=1 python3 -W ignore -m pytest tests/test_gl3v_t3_*.py -q -p no:cacheprovider -rxX`.

## G1 — ключ кэша `ensure_run` покрывает спецификацию, HP, код (с `post.py`) и данные (Д5)
CHECK: pytest tests/test_gl3v_t3_reg.py -rxX
EXPECT: 4 теста, ранее xfail (`test_cache_key_covers_spec_and_code[spec]`, `[code]`, `test_spec_sha_covers_input_data`, `test_series_meta_code_sha_covers_post_when_k_applied`), дают XPASS(strict); остальные passed
EVIDENCE: 26.11 20:4x: все четыре — XPASS(strict) (в общем прогоне: `7 failed, 90 passed, 1 xfailed`, 7 «failed» = XPASS, список ниже); остальные тесты файла passed

## G2 — `eng.run(save=True)` отказывает при перезаписи ряда
CHECK: pytest tests/test_gl3v_t3_files.py -rxX
EXPECT: `test_second_write_with_other_spec_is_refused_not_overwritten` — XPASS(strict); остальные passed
EVIDENCE: XPASS(strict); остальные passed (общий прогон `pytest2.txt`)

## G3 — граница R2 (б): ровно −5,0 допустимо; соседние мутанты порогов по-прежнему пойманы
CHECK: pytest tests/test_gl3v_t3_rules.py -rxX
EXPECT: `test_r2_worst_year_exactly_minus_five_is_allowed` — XPASS(strict); `test_r2_mutant_caught[worst_5_to_3]`, `[worst_5_to_8]` passed
EVIDENCE: XPASS(strict); оба мутанта passed. Форма `(m["worst_year_pct"] > -5.0 or m["worst_year_pct"] == -5.0)` выбрана, чтобы фрагмент `m["worst_year_pct"] > -5.0`, на котором построены мутанты тестов, остался в файле ровно один раз

## G4 — контроль к1 регистрируется до расчёта (новый id `T3.C1.r2`)
CHECK: pytest tests/test_gl3v_t3_fstage.py -rxX
EXPECT: `test_c1_registered_before_calculation` — XPASS(strict); остальные passed
EVIDENCE: XPASS(strict); остальные 7 passed

## G5 — аудит кэша: спецификация в JSON каждого ряда T3 против спецификации в решениях на момент использования
CHECK: python3 -m models_v2.gl3v.t3.audit (читает JSON рядов, chain_h*.json, decisions_h*.jsonl, REESTR.csv; ничего не пишет)
EXPECT: перечень расхождений по каждому ряду (число рядов, число расхождений); в отчёт — обе версии
EVIDENCE: до правок и после: h=1 116 строк проверки, h=5 125, h=22 121, расхождений 0, рядов без правила 0 (вывод — scratchpad `T3F/audit_before.txt`, `audit_after.txt`). Проверено: spec и k в JSON каждого ряда; params_sha K-рядов; база сравнения «по цепочке» в каждой записи решений. Единственное найденное по ходу: S1e@c на h = 1 считана после S4/K (строка 20 `decisions_h1.jsonl`), поэтому её спецификация — конечная цепочка (pit_nan, P), а не цепочка этапа S1; это порядок запуска, а не устаревший кэш. Три строки «ключ реестра ≠ JSON» (S4a/S4s/S4b) — ключ поиска HP, не ряда: ожидаемо

## G6 — C1 пересчитан новой строкой на h = 1, 5, 22: регистрация раньше файла, прежние файлы `T3.C1.h*.s0.parquet` не тронуты
CHECK: python3 -m models_v2.gl3v.t3.fstage <h> c1 (h = 1, 5, 22); сверка времени `reg` и mtime файла `T3.C1.r2.h<h>.s0.parquet`; sha прежних файлов до/после
EXPECT: `reg` ≤ mtime файла (без допуска 1 с); sha прежних файлов совпали
EVIDENCE: reg 20:44:25 / 20:44:26 / 20:44:28 (h = 1 / 5 / 22); файлы 20:44:25 / 20:44:27 / 20:44:28; `fstage.c1_state`: `T3.C1` — bad (файл старше reg), `T3.C1.r2` — done на всех трёх h. D1 = 0,530224 / 0,536820 / 0,542332 — побитно как у прежней `T3.C1` (файлы идентичны по `cmp`). Прежние файлы: sha не изменились (G10)

## G7 — пересчёт решений при расхождении по G5 (если оно есть) новыми строками
CHECK: по результату G5
EXPECT: либо «расхождений нет», либо новые ряды и решения `…r2` с обеими версиями в отчёте
EVIDENCE: расхождений нет → пересчёт решений не требуется; новых рядов, кроме `T3.C1.r2`, нет. Побитная сверка кода: 13 рядов из четырёх версий eng+core воспроизведены текущим кодом (`T3F/bitwise1.txt`)

## G8 — строка 64 `GATES_C1_h5.md` отражает фактическое состояние
CHECK: чтение строк 50–70 `GATES_C1_h5.md`
EXPECT: «закрыто 7 из 7 …» или иное фактическое состояние, согласованное с G5 того же файла
EVIDENCE: строка 64: «закрыто 7 из 7; ABANDON: 0; pending: 0 (строка исправлена 26.11, T3-F …)»

## G9 — `full.py --h H --dry-run`
CHECK: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.full --h H --hp-ext median --dry-run (H = 1, 5, 22)
EXPECT: печатает спецификацию, число шагов (30), id и rc 0; ничего не считает и не пишет
EVIDENCE: rc 0 на всех трёх h; steps = 30 (10 шагов 2017…2026 × 3 зерна); без `--hp-ext` для h = 1, 5 (в F есть HP по годам S4) — отказ с пояснением. Реестр и каталог рядов dry-run не менял

## G10 — существующие ряды T3 не изменены, реестр только дополнен
CHECK: сравнение sha 901 файлов со снимком `T3_sha_before.txt`; число строк T3 в REESTR.csv
EXPECT: ни одного расхождения; прежние строки без изменений
EVIDENCE: `diff` снимков до/после — только три добавленных файла `T3.C1.r2.h{1,5,22}.s0.parquet`; строк T3 в реестре было 234 (117 reg + 117 res), стало 240 (+3 reg, +3 res `T3.C1.r2`)

## G11 — узкие проверки
CHECK: python3 -m py_compile models_v2/gl3v/t3/*.py; общая команда тестов; python3 -m models_v2.gl3v.common.check --scope-guard
EXPECT: rc 0; тесты — только XPASS(strict) по G1–G4 (7 «failed»), остальных красных 0
EVIDENCE: py_compile ok; тесты `7 failed, 90 passed, 1 xfailed`: 7 failed = XPASS(strict) (`test_second_write…`, `test_c1_registered…`, `test_cache_key…[spec]`, `[code]`, `test_spec_sha_covers_input_data`, `test_series_meta_code_sha…`, `test_r2_worst_year_exactly_minus_five…`); 1 xfailed = `test_real_c1_files_not_older_than_registration` (сверяет прежние файлы `T3.C1.h*`, которые по условию не удаляются, — тест устарел, см. отчёт); scope-guard: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ; файлы t3 ≤ 200 строк

## ABANDON
(пусто)

Закрыто 11 из 11; ABANDON 0; pending 0.
