# GATES — проверка устойчивости HAR-J h22 `UPR8.HJ22.N1` (часть А карточки; 0 обучений), 04.12.2026

Команды — из корня копии `PhD_Vol_trading_gl3v_harj`. Автор и проверяющий не разделены: независимой проверки листа нет (гейты — проверка автора).

G1. Ц0: sha обоих рядов по манифесту, М17 full и dev, 39 488 строк, 17 бумаг, годы 2017–2025.
CHECK: `python3 -m pytest tests/test_gl3v_harj22_real.py -q -k "c0 or other_series"`
EXPECT: passed, rc 0
EVIDENCE: прогон всего файла `tests/test_gl3v_harj22_known.py tests/test_gl3v_harj22_real.py`: «23 passed in 9.72s», rc 0 (Ц0 и мутант «другой ряд / число» — `test_c0_sha_m17_rows_years`, `test_mutation_other_series_or_number_stops`)

G2. Известный ответ на синтетике: два усреднения по годам, LOTO (делитель 16), без года, окна, граница цели; детерминизм и ширина бутстрапа.
CHECK: `python3 -m models_v2.gl3v.harj22 --check-known`
EXPECT: «ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ», rc 0
EVIDENCE: «--check-known: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ», rc 0

G3. Мутанты ловятся: блок 1 вместо 44, выборка бумаг вместо дат, «по годам» выдано за «по бумагам», делитель 17, не тот год, ≥ вместо >, другой seed.
CHECK: `python3 -m pytest tests/test_gl3v_harj22_known.py -q`
EXPECT: все passed, rc 0
EVIDENCE: «12 passed» (часть прогона «23 passed in 9.72s»), rc 0

G4. Числа выходов равны независимому пересчёту из ряда (без `common`), включая год 2019 из ряда.
CHECK: `python3 -m pytest tests/test_gl3v_harj22_real.py -q -k "independent or boot_outputs"`
EXPECT: passed, rc 0
EVIDENCE: часть «23 passed in 9.72s», rc 0

G5. `--check` пересобирает и сверяет, ничего не пишет; неизвестный флаг отказывает без записи; подмена числа или слова делает `--check` красным.
CHECK: `python3 -m models_v2.gl3v.harj22 --check`
EXPECT: «--check: ok (5 файлов совпали с пересборкой)», rc 0
EVIDENCE: «--check: ok (5 файлов совпали с пересборкой)», rc 0; тесты `test_check_writes_nothing_and_unknown_flag_refuses`, `test_mutation_substituted_number_or_flipped_word_makes_check_red` — passed

G6. Изоляция: нет обучения, реестра и записи вне CLI; границы (цель, seed, B, блок, окна) равны карточке, sha карточки в шапке.
CHECK: `python3 -m pytest tests/test_gl3v_harj22_real.py -q -k "no_training or bounds"`
EXPECT: passed, rc 0
EVIDENCE: часть «23 passed in 9.72s», rc 0

G7. Первая строка `USTOYCHIVOST.md` — вывод «цель 0,900 держится / не держится при …», выведенный из чисел.
CHECK: `head -1 docs/plany/harj/H22/USTOYCHIVOST.md`
EXPECT: строка начинается «Вывод: цель 0,900 …»
EVIDENCE: «Вывод: цель 0,900 держится по точке (М17 full 0,8953, запас 0,52 %); не держится при блочном бутстрапе по датам (…); исключении одной бумаги (6 из 17: …); исключении одного года (7 из 9: …); сдвиге окна (5 из 5).»; тест `test_first_line_is_derived_from_numbers` — passed

Реестр гейтов: закрыто 7 из 7. ABANDON: нет. Не сделано по заданию: часть Б карточки (переоценка раз в 24 месяца). Не регистрировалось, N не менялось.
