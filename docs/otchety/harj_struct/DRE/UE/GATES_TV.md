# UE, задание Т-В — гейты (тесты к due_eval_t.py, due_eval.py, due_doc.py)

Записано до тестов 23.11.2026 15:4x MSK по `date`; EVIDENCE дописан 15:58. Формат `"v": "due-gates-tv-1"`. План — `UE/STAT_PLAN.md` разд. 11; карточка — `UE/CARD.md` разд. 11 (Т-В); слова владельца — `docs/zadaniya/2026-11-23_nedoocenka_blok.md` п. 5.
Все тесты — на синтетическом временном корне (ряды UE — `due_rule.build` от синтетического Y, Т-А `world`, seeds 49410…49440); боевые CHECKPOINT / ALL_TRIALS / UE-ряды не пишутся (сверка снимком до/после, № 204 г). Мутанты — копии модулей в scratchpad `tv/`. `w15_bound.TOL_THR = 1e9` — только в контексте `tol()`, утечку ловит `test_s18_due_eval_iso.py`.
Команда (общая, G1–G8): `OMP_NUM_THREADS=1 PYTHONPATH=. python3 -W ignore -m pytest -q tests/test_s18_due_eval*.py tests/test_s18_due_doc*.py`

## G1 — таблица R1–R10: Δ, знак, база, p, Холм 10, N программы, совпадающие ряды, вердикт R1
CHECK: `… -m pytest -q tests/test_s18_due_eval_t_main.py tests/test_s18_due_eval_zero.py`
EXPECT: Δ, Δ % вручную; p DM = собственный Ньюи–Уэст; p_holm10 = собственный Холм 10; p_N = min(1, 1101·p); совпадающие ряды: Δ = 0, [0; 0], p NaN, в Холме p = 1; все ветки verdict_r1 × α; мутанты: обратная строка, p = 1 − p обратной, N = строки / 7000 / 1098 / 1091, Холм по N, N по 10, база % не Q_b, p = 0 / NaN в Холме, 5 мутантов verdict_r1.
EVIDENCE: 15:58 — `22 passed` (t_main 21 + zero 1), мутанты закрыты

## G2 — добавка A_b и A^ue_b
CHECK: `… -m pytest -q tests/test_s18_due_eval_t_bound.py`
EXPECT: независимый пересчёт A_K2/A_K3/A_min/интервалов/2197-колонок/«до +3»; мутанты: знаменатель Q_W9 (точка, интервал), разность округлённых A, знак, «до +3» по K3, 24.02.2022 не выброшена, 10/90 вместо 5/95, N = 4.
EVIDENCE: 15:58 — `11 passed`

## G3 — срабатывания, выходы выше обоих, удачные/ложные, 22 даты Ж-306, z1
CHECK: `… -m pytest -q tests/test_s18_due_eval_t_act.py`
EXPECT: 12 дат вручную; тождества 1e-12 (порча → отказ, 3 вида); мутанты: «удачное» по знаку F, ничья удачной, выход выше только W9 / min, знак разности, 22 даты (дополнение), доля со знаком, без деления на n, снятые тождества (ловит порча), z1 без маски z.
EVIDENCE: 15:58 — `16 passed`

## G4 — годы, 24.02.2022, без 22 лучших
CHECK: `… -m pytest -q tests/test_s18_due_eval_t_years.py`
EXPECT: Σ c_p = Δ; свои 22 лучших; интервалы R1–R3; мутанты: худшие, по |g|, фиксированные даты (как Ж-306), 24.02.2022 не исключена, выброшенная дата, знак ранга.
EVIDENCE: 15:58 — `8 passed`

## G5 — коэффициенты и три ответа
CHECK: `… -m pytest -q tests/test_s18_due_eval_t_ans.py`
EXPECT: ветки 1а–1е (13 случаев), 2а–2г, 3; подмена числа меняет ответ; дубль/отсутствие строки — отказ; β в z и x, пул независимо = n_train; 13 + 5 мутантов.
EVIDENCE: 15:58 — `42 passed`

## G6 — оценщик: ключи, N, запись, `--check`, отказы, CLI
CHECK: `… -m pytest -q tests/test_s18_due_eval_io.py tests/test_s18_due_eval_wr.py tests/test_s18_due_eval_cli.py`
EXPECT: N только из `S.UE.registered` (load на подменённых загрузчиках; ловушки RG 1098, DR 1091, max 7000); ключ `S.UE.eval` обязателен до таблиц (№ 123); запись до отказа — нет; перезапись иным содержимым — отказ; повтор без изменений; `--check` не пишет (снимок) и красный на подмене CSV / отчёта / согласованной подмене таблицы и ключа (№ 182 б); охрана `__main__`.
EVIDENCE: 15:58 — io 27 + wr 20 + cli 5 passed (в общем прогоне)

## G7 — отчёт, сканеры
CHECK: `… -m pytest -q tests/test_s18_due_doc.py`
EXPECT: первая строка R1; первая таблица R1–R3 со статусом (№ 206); `scan_words` все запреты без учёта регистра; `check` ловит подмену числа, знак, «лучше/хуже», «подтверждено», вердикт и ответы без фразы, «численно лучше» при Q ≥ Q_RG / Q_W9, «цель +3» без A_min, статус ≠ реестру; `typed_numbers` пуст, вписанные ловятся; 16 + 2 мутанта.
EVIDENCE: 15:58 — `26 passed, 1 xfailed` (xfail strict — найденный дефект `_head_of`, ниже)

## G8 — изоляция и сторож
CHECK: `… -m pytest -q tests/test_s18_due_eval_iso.py`
EXPECT: `B.TOL_THR == 1e-9` вне `tol()` и после исключения; без подмены пороги отказывают; seeds 49400…49499; боевые артефакты (снимок `s18_due_helpers.guard_snapshot`) неизменны; ряды / выходы UE в репозитории не созданы.
EVIDENCE: 15:58 — `7 passed`; общий прогон: `183 passed, 1 xfailed in 107.48s`; вместе с Т-А `test_s18_due_rule.py`, `test_s18_due_reg.py`: `202 passed, 1 xfailed`

## Найденный дефект (xfail strict)
`due_doc._head_of`: `next()` без значения по умолчанию — `due_doc.check(text, res)` на тексте без строки «# …» (стёртая шапка в файле отчёта) даёт `StopIteration` вместо списка замечаний; `due_eval.check` падает трассировкой, а не сообщением (проверка красная, но не читаема). Тест: `test_s18_due_doc.py::test_check_on_text_without_header_returns_messages_not_crash`. Кодер не правит (не моё владение).
