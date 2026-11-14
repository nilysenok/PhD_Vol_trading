# GATES_TA_EVAL_T — тестировщик листа TA-EVAL (14.11.2026; `S_TA_SPEC.md` разд. 6, 10; `GATES_TA.md` E.G1–E.G3)

Схема: подставной мир `tests/ta_eval_world.py` (2198 дат D_M как в `am_eval_world.calendar`; M, C, s, β, gap синтетические; ряды S-TA/TAC/TAX/TAP построены по формулам разд. 2: π = σ(logit π_RCK + сдвиг·(2h − 1) + шум), X1 = combine(M, C, π), F = X1·e^β при on; всё в tmp, `ta_core.inputs` и `x1_w8_diag_core.load` подменены monkeypatch). Свой независимый счёт — `own_problems` / `own_code` / `lvl` в мире (QLIKE, Δ, Холм N = 877 / 3459, периоды, срезы, DX-LVL по разд. 6.1, наборы А и Б, TA-DEC по порядку 6.6). Мутант — копия исходника модуля автора в tmp (`TA_MUT_DIR` или tmp_path) с точечной заменой (число вхождений проверяется), подключена monkeypatch; тест на мутанте обязан увидеть расхождение (на честном коде — пусто; контроль «нейтральная замена» → 0 замечаний). Боевые CHECKPOINT, `S_TA_*`, `TA/`, реестр не читаются и не пишутся (autouse-фикстура сверяет sha до/после).

## T1 — тесты проходят на коде автора
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_eval.py tests/test_s18_ta_eval_mut.py tests/test_s18_ta_eval_key.py tests/test_s18_ta_eval_dec.py tests/test_s18_ta_eval_dec2.py -q -p no:warnings
EXPECT: все прошли
EVIDENCE: 73 passed in 242.81s (14.11 ~10:50; файлы ≤ 200 строк; `py_compile` ok). Прогон сокращён под лимит стоп-хука 300 с (контроль «перезапись без изменения» — на одной таблице, подмена числа — на 7 таблицах из 10, остальные той же проверкой «таблицы = пересчёту»). Автофикстура «боевое не тронуто» сравнивает S_TA_* и ключи S.TA.eval / S.TA.SYN (прочие ключи CHECKPOINT пишут параллельные листы).

## T2 — TA-M9: Холм N = числу строк (№ 103) / максимум по `S.*.registered` (№ 178) / m ≠ 10
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_eval_mut.py -q -p no:warnings -k "holm or n_max or honest or neutral"
EXPECT: пойманы `holm_n_equals_rows`, `holm_m_not_10` (m = 11: m = 9 код автора отвергает сам, ValueError), `n_max_over_registered_keys` (на мутанте N = 900 / 3500 от чужого `S.IV.registered`, честно 877 / 3459); честный пересчёт — 0 замечаний
EVIDENCE: входит в 75 passed (T1); честные — `test_holm_n_from_own_key_not_rows_not_max`, `test_honest_recount_is_clean`

## T3 — TA-M10: `--check` / `--check-dec` пишут (№ 123); снимок — по файлам, не каталогам
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_eval_key.py -q -p no:warnings -k "readonly or writes"
EXPECT: пойманы три мутанта (перезапись таблицы, новый файл `S_TA_REPORT.md`, правка CHECKPOINT); на мутанте файлы действительно изменены; честные `check` и `check_dec` — снимок sha файлов равен
EVIDENCE: входит в 75 passed (T1)

## T4 — ключ `S.TA.eval` до таблиц с p (№ 30, 145/147) и после регистрации
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_eval_key.py -q -p no:warnings -k "key or late"
EXPECT: честная запись: 10 из 10 таблиц записаны при уже существующем ключе; мутант «ключ после таблиц» пойман; ключ с `written_at` 2030 пойман `--check`; мутант «строка про ключ удалена из проверки» пойман
EVIDENCE: входит в 75 passed (T1)

## T5 — знак Δ / «лучше–хуже» (№ 125), «подтверждено» при p ≥ 0,05 (№ 158), QLIKE как среднее годовых (№ 160), обрезка дат, Σ вкладов лет = Δ
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_eval_mut.py tests/test_s18_ta_eval_dec2.py -q -p no:warnings -k "sign or base_level or dates_cut or annual or years_sum or verdict or confirmed"
EXPECT: пойманы: знак и база Δ в TABLE и в DEC; обрезка 50 дат в QLIKE и в main; среднее годовых; год 2019 выброшен из разложения; «подтверждено» при `or` / без p SPA / без p Холма; Δ < 0 → «лучше» перевёрнуто
EVIDENCE: входит в 75 passed (T1)

## T6 — F_lvl (DX-LVL разд. 6.1): π сдвинут на среднее логит-разности месяца выпуска, β заморожен
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_eval_mut.py tests/test_s18_ta_eval.py -q -p no:warnings -k "lvl"
EXPECT: пойманы: сдвиг по всей выборке; по месяцу года без года; β = 0; формула `F_rck·exp(среднее ln F)` (старая формула К2); мир различает формулы (`test_dx_lvl_is_monthly_logit_shift_with_frozen_beta`)
EVIDENCE: входит в 75 passed (T1)

## T7 — TA-DEC по порядку 6.6 и «да» только при TA-DEC-1; наборы А и Б; У5-S
CHECK: python3 -W ignore -m pytest tests/test_s18_ta_eval_dec.py -q -p no:warnings
EXPECT: шесть миров (d1 → 1, d5 → 5, d3x / d3c / d3l → 3, d4 → 4, d2 → 2) = свой счёт; мутанты: TA-DEC-1 без наборов, без LVL, без H-TA4, без H-TA2/H-TA3, H-TA1 пропущен, «да» при TA-DEC-2, «нет» при TA-DEC-1, «подтверждение» без p Холма / по сырому p / без p SPA — пойманы; `check` ловит мутанта независимым `p_dec`; У5-S без исключения лучшего периода (2023) пойдёт в обратную сторону — поймано
EVIDENCE: входит в 75 passed (T1)

## Остаток / не ловится (честно)
- `check_dec` выводит решение тем же `ta_eval_gd.dec_rows`, что и `compute`: мутант в `ta_eval_gd` подменяет и таблицу, и «вывод» — `--check-dec` его не видит; ловит только независимый `p_dec` в `--check` (тест `test_check_catches_decision_mutant_independently`). Замечание дирижёру: E.G2 в части «выведено кодом из таблиц» ограничен.
- Мутация «в `_conf` убран знак Δ < 0» — эквивалентна: p Холма одностороннего DM при Δ ≥ 0 близок к 1, строки «подтверждение» не отличаются (не подложена).
- Мир — oracle-сдвиги π (знание h = «C лучше M в день»), не реальные ряды: реальное p / плато не проверяются (разработочная синтетика, потолок).

## ABANDON
нет
