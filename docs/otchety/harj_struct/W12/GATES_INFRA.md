# GATES_INFRA — W12, раздел I (инженер данных и изоляции), 17.11.2026

Схема: идентификаторы команд W12 — **AG** (агрегация M10, роль A), **ME** (память, роль B), **RK** (скрытый риск, роль C); префиксы модулей `wag_`, `wme_`, `wrk_`; каталоги `docs/otchety/harj_struct/W12/<id>/`, `data/regen/harj_struct/W12/<id>/`; ключи `S.W12.<id>.registered|eval`. Значение в таблице волн — кортеж `("AG", "ME", "RK")` (у прежних волн — строки одиночных букв, не менялись); сравнение идентификаторов — только точное (`team in tuple(t)`).

## Места, где идентификатор предполагался одной буквой (grep 17.11 16:15)
| # | файл:строка (до правки) | предположение | действие |
|---|---|---|---|
| 1 | `w1_reg_w2.py:16` `LATER_TEAMS = tuple("".join(...))` | значения волн — строки; кортеж W12 ломает join | `tuple(i for … for i in tuple(t))` |
| 2 | `w1_reg_w2.py:78,91` `team in t` (`_list_wave`, `_lists`) | подстрока строки | точное `team in tuple(t)` |
| 3 | `w1_guard.py:74` `_own`: `x in t` | подстрока | точное |
| 4 | `w1_guard.py:120` `re.fullmatch(r"w[%s]_.*"…) and m[1] != x.lower()` | префикс модуля = 1 буква, `.lower()` у кортежа — AttributeError | `startswith("w<o>_")` по остальным командам волны |
| 5 | `w1_eval_cfg.py:88` `len(t) == 1` (разбор `Wk-TEAMS:`) | идентификатор из 1 буквы | файл НЕ правится (его sha в CODE выходов W5/W6/W6_DX, DEPS `w12dx`; правка дала 5 красных `w6dx_real`, откат); новый `w1_eval_ids.py` подменяет `plan_wave` обёрткой; импорт — в `w1_eval.py` и в модулях команд, использующих `w1_eval_cfg` |
| 6 | `w1_queue.py:67` `team in WAVE_TEAMS.get(wave, "")` | подстрока строки; для кортежа точное | не менять (мутанты W5l…W11k привязаны к строке); инвариант «ни один id не подстрока чужого значения» — тестом |
| 7 | `w1_reg_dry.py:23` `team in "GI"` | подстрока | не меняется: «AG/ME/RK» ∉ «GI»; сухой прогон на копиях AG, ME, RK — ok |
| 8 | `w1_reg.py` (`TEAMS = t`, `_team`, ключи) | точное членство в кортеже | не менять (заморожен ADMIT 7×) |
| 9 | тесты `W12` как «неизвестная волна» (`infra_gq/reg/w4/w5/w8/w9/w10/w11`) | W12 неизвестна | → W13 |
| 10 | `wq_ver.frozen_w2_ok/strip_later_waves` (регэксп `"[A-Za-z]+"`) | значение волны — строка букв | допуск кортежа; точные обратимые патчи `w1_reg_w2.py`, `w1_guard.py` (`PATCHES`); `wt_chk.a_frozen` — через `frozen_ok` |

Заморозка (ADMIT.json W6/Q, W8/T): `w1_guard.py` (c668…), `w1_reg.py` (c4cb…), `w1_reg_w2.py` — правка допустима только как точный обратимый патч из `tests/test_s18_wq_ver.py::PATCHES`.

## Гейты
- G1: прежние волны побитно — полная регрессия этапа S после правки без красных. CHECK: `python3 -W ignore -m pytest tests/test_s18_*.py -q -p no:cacheprovider > scratchpad/w12/infra/regress_after2.txt`. EXPECT: 0 failed (до: `scratchpad/w11/regress_s.txt` 16:11 — 6470 passed, 47 skipped, 21 xfailed). EVIDENCE: `regress_after3.txt` (18:31–19:34, 4 идентификатора AG/ME/RK/CL): 6664 passed, 47 skipped, 21 xfailed, 0 failed. Промежуточный прогон 17:48 дал 6 красных (5× w6dx_real из-за правки w1_eval_cfg — откат + w1_eval_ids; 1× am_feat_cli — посторонний файл появился в W12/ME во время теста) — устранено/неповторилось
- G2: W12 подключена (`wave_cfg`, `use_wave`, `key_of`, регистрация на копии, `--check`, guard `--wave W12 --team AG`, очередь, оценочный разбор плана). CHECK: `pytest tests/test_s18_w2_infra_w12.py`. EXPECT: passed. EVIDENCE: 66 passed (17.11 17:5x); сухой прогон `dry_w12.py AG|ME|RK` — «10 отказов до записи, регистрация на копии, check; боевые файлы не тронуты: ok»
- G3: мутанты W12a… пойманы (подстрока вместо точного — W12b, c, d, j; команда старой волны в W12 — W12e, j; префикс — W12f, g, h; …). CHECK: `pytest tests/test_s18_w2_infra_mut.py`. EXPECT: все passed. EVIDENCE: 13 мутантов W12 из 13 пойманы (`scratchpad/w12/infra/mut_run2.txt`: 279 passed; единственный красный W12g — мутант с невозможным идентификатором, заменён и пойман `one_mut.py`; финал — `targeted2.txt`: 1247 passed, 13 xfailed)
- G4: «неизвестная волна» = W13; `a_frozen` допускает строку W12 и обратимые патчи. CHECK: `pytest tests/test_s18_wr_frozen.py tests/test_s18_wq_ver.py tests/test_s18_wt_chk.py`. EXPECT: passed. EVIDENCE: в составе `targeted2.txt` (0 failed)
- G5: идентификаторы глобально уникальны, не подстроки значений прежних волн; префиксы не пересекаются; `w1_eval_cfg.py` не изменён. CHECK: `pytest tests/test_s18_w2_infra_w12.py -k "ids or prefixes or frozen"`. EXPECT: passed. EVIDENCE: в G2
- G6: пропускная способность измерена, правило планировщика записано. CHECK: `W12/RESURSY.md`, разд. 3–4, числа из `scratchpad/w12/infra/bench_results.txt`, `bench_det.txt`. EXPECT: файл есть. EVIDENCE: файл записан
- G7: тест класса № 152 (torch + lightgbm + xgboost). CHECK: `pytest tests/test_s18_w12_omp.py`. EXPECT: passed. EVIDENCE: 6 passed (rc 139 на «бустинги раньше torch, потоки 2» воспроизведён)
- G8: охраняемые файлы (W1…W11, CHECKPOINT, ALL_TRIALS, чужие модули) не изменены мной после правок кода. CHECK: `w1_guard --wave W12 --snapshot` (после правок кода) / `--compare` (после регрессии). EXPECT: compare ok. EVIDENCE: snapshot 18:31 (после правок кода) → compare 19:34: «ok, охраняемые файлы не изменены»
