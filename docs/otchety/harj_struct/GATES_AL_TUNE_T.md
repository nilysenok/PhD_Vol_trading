# GATES_AL_TUNE_T — тесты листа AL-TUNE (тестировщик, 14.11.2026)

Файлы: `tests/test_s18_al_tune_{h,rules,n1,one,mut,out,real,tab}.py`. Код автора (`al_tune.py`, `al_tune_chk.py`) не правился; мутанты — копии в tmp pytest (`H.mutant`), боевые файлы не пишутся.

## T1 — все тесты листа проходят на коде автора
CHECK: `python3 -W ignore -m pytest tests/test_s18_al_tune_*.py -q -p no:cacheprovider`
EXPECT: 0 упавших
EVIDENCE: 87 passed (без `real`) + `test_s18_al_tune_real.py` 3 passed, 1 skipped (AL_SLOW); wc: 809 строк в 8 файлах, каждый ≤ 200; `py_compile` ок

## T2 — AL-M5 (R / порог по проверочному набору или результатам): мутанты падают
CHECK: `pytest tests/test_s18_al_tune_mut.py tests/test_s18_al_tune_one.py -q` (мутации: «порог из результатов» `thr=THR+|d̄|`; ŝd по старой процедуре; ŝd = min; сид `"valid"` вместо `"tune"` — шпион `iv_syn.noise` видит [..., 2, r]; AST-сканер видит `"valid"`/`SEEDS`)
EXPECT: на каждом мутанте падает ровно ловящий тест (`pytest.raises(AssertionError)` проходит)
EVIDENCE: `test_mut.py` 18 passed (мутанты `M5 порог из результатов`, `M5 ŝd по старой`, `M5 ŝd = min`); `test_one.py::test_m5_validation_set_seed_instead_of_tune_is_caught_by_spy`, `::test_ast_*` passed; `test_out.py::test_check_iso_honest_and_m5_validation_seed_mutant_caught` — `check_iso` на мутанте ≠ []

## T3 — AL-M9 (`--check` пишет): пойман
CHECK: `pytest tests/test_s18_al_tune_out.py -q -k m9` (мутанты: `check_rules` дописывает CSV; дописывает CHECKPOINT; `run` без сравнения sha)
EXPECT: независимый sha256 выходов до/после на боевом `--check-rules` равен; мутант — AssertionError
EVIDENCE: 3 passed; боевой CHECKPOINT sha `02e22fcc…` и `S_AL_TUNE.csv` `e8b9e13b…` до и после прогона `out/tab/one` не менялись (`sha256sum`)

## T4 — AL-M17 (мера e против Y / чужого F* / F_fr / без маски активных): пойман
CHECK: `pytest tests/test_s18_al_tune_one.py -q` — `one` на построенных проходах, ответ — независимая формула mean[F*/F − ln(F*/F) − 1]
EXPECT: боевой равен формуле для mem, int, null; 4 мутанта падают
EVIDENCE: 11 passed (3 + 4 мутанта + сиды + AST + контроль силы: e различаются по сценариям и по мерам F / F_fr / Q)

## T5 — AL-M19 (R по прохождению, z ≠ 1,645, порог ≠ 0,075, сетка, √R, флаг)
CHECK: `pytest tests/test_s18_al_tune_mut.py -q`; известный ответ — `test_s18_al_tune_rules.py`
EXPECT: pick_R: sd 0,12→16; 0,19→32; 0,30→64; 0,40→96; 0,45→(96, флаг); R не зависит от прохождения Н.2
EVIDENCE: rules 28 passed; mut 18 passed (z 1,96 и 1,28; порог 0,1 и 0,05; сетка без 32; R=16 при прохождении; R всегда 96; без корня; флаг не ставится; t = 2,131; знак d_r; только d̄ > 0; ddof = 0)

## T6 — Н.2 (знак, t_{0,95;15} = 1,753) и Н.3 на известных ответах и на записанной таблице
CHECK: `pytest tests/test_s18_al_tune_rules.py tests/test_s18_al_tune_tab.py -q`
EXPECT: d̄, lo, hi, ŝd, R пересчитаны независимо (numpy, ddof = 1) = таблице и ключу `S.AL.TUNE`; sha CSV и спецификации = ключу
EVIDENCE: tab 6 passed: d̄ 0,1437, нижняя граница 0,0760 > 0 (Н.2 пройдена), ŝd 0,3491 (S-int), R = 64

## T7 — N.G1: Н.1 на боевом проходе и порядок файлов (№ 185)
CHECK: `python3 -W ignore -m models_v2.s18.al_tune --check`; `pytest tests/test_s18_amd_*.py tests/test_s18_al_*.py` в двух порядках
EXPECT: `--check: ok`; зелёный в обоих порядках
EVIDENCE: `--check: ok` (пересчёт r = 0, 1 по трём сценариям, 94 с). ДЕФЕКТ № 1 (найден тестами, исправлен автором в ходе работы): `n1_check` сравнивал слои X1/W5 (`F`, `X1_R`, `pi`, `beta_gap`) вне ничьих — на реальном r = 0 давал ложное «вне ничьих новая ≠ старой»; тест `test_s18_al_tune_n1.py::test_layer_columns_may_differ…`, `test_s18_al_tune_real.py::test_one_r0_n1_clean…` были красными, после правки зелёные. ДЕФЕКТ № 2 (изоляция, мой, исправлен): кэши `al_world._c` / `amd_world._c` после наших файлов ломали `test_s18_amd_world.py::test_mut_m1a_*` — `TH.reset()` в конце каждого модуля. Оба порядка: `pytest tests/test_s18_amd_*.py tests/test_s18_al_*.py` — 283 passed, 5 skipped; `pytest tests/test_s18_al_*.py tests/test_s18_amd_*.py` — 290 passed, 5 skipped (число различается: кодер добавлял файлы al_* между прогонами), красных 0. Боевые CSV/CHECKPOINT тесты не меняют (sha до/после равны).

## T8 — N.G2, N.G3: CLI
CHECK: `python3 -W ignore -m models_v2.s18.al_tune --check-rules`; `… --check-iso`
EXPECT: `ok`, sha выходов до и после равны
EVIDENCE: `--check-rules: ok`; `--check-iso: ok`

## T9 — 16 повторов боевого прогона (`AL_SLOW=1`)
CHECK: `AL_SLOW=1 pytest tests/test_s18_al_tune_real.py -k slow`
EXPECT: Н.1 без замечаний на 45 повторах (r = 1…15 × 3 сценария), сиды только [20261114, 270, 1, r]
EVIDENCE: `AL_SLOW=1 pytest tests/test_s18_al_tune_real.py -k slow` — 1 passed за 677 с (45 повторов, Н.1 без замечаний, сиды только настроечные)
