# GATES_IV_SYN_T — гейты тестировщика листа IV-SYN (`S_IV_SPEC.md` разд. 5, 6, 11; `GATES_IV.md` Y.G1–Y.G5), 13.11.2026

Тесты: `tests/test_s18_iv_walk*.py` (`_h` — помощники, `_rule`, `_pit`, `_ctl`, `_nest`), `tests/test_s18_iv_syn*.py` (`_known`, `_rule`, `_chk`). Код автора (`iv_walk.py`, `iv_syn.py`, `iv_syn_chk.py`) не правился. В тестах мутанты — подмена функции в памяти, путь исполнения боевой (`iv_walk.walk`); записи — только во временный каталог (№ 145).
Мутации кода автора — в отдельной копии: `<scratchpad>/iv_mut_syn/runmut.py` (копия `models_v2`, `tests`; `data`, `docs` — симлинки на чтение; код возвращается в `finally`).

## T1 — весь набор проходит на честном коде
CHECK: python3 -m pytest tests/test_s18_iv_walk*.py tests/test_s18_iv_syn*.py -q
EXPECT: все прошли
EVIDENCE: 85 passed in 32.96s (13.11, код возврата 0)

## T2 — IV-M13: `decide` = `r_walk.decide(G, "blocks")` на `r_loss.GRID`, 1000 случайных G; мутанты «1 из 3», «ничья — меньший λ», «без θ = 0», «среднее G», «нестрогое G ≤ 0»
CHECK: python3 -m pytest tests/test_s18_iv_walk_rule.py -q
EXPECT: все прошли; в копии мутации «tie_smaller» и «one_of_three» дают падения
EVIDENCE: 8 passed; копия: M13_tie_smaller — 4 падения, M13_one_of_three — 7 падений

## T3 — IV-M2, IV-M4, IV-M10: PIT боевым путём (порча y пар t⁺ > D и φ дней > D; независимый пересчёт месяца через `iv_model` на данных с эффектом и без)
CHECK: python3 -m pytest tests/test_s18_iv_walk_pit.py -q
EXPECT: все прошли; мутации «закрыто + 1», «T_b ∋ V_b», «стандартизация по всей выборке» дают падения в копии
EVIDENCE: 22 passed; копия: M2_closed_plus1 — 16 падений, M4_T_contains_V — 4, M10_std_whole — 6

## T4 — IV-M7, IV-M11: S-IVP — перестановка только φ обучения внутри года пула; Y не тронут; выпуск по реальным φ; воспроизводимость по seed
CHECK: python3 -m pytest tests/test_s18_iv_walk_ctl.py -q
EXPECT: все прошли; мутации «переставлен Y», «за пределами пула», «выпуск по переставленным φ» дают падения в копии
EVIDENCE: 8 passed; копия: M7_y_permuted — 2 падения, M11_outside_pool — 3, M11_issue_permuted — 2

## T5 — вложения: λ* = 0 ⇒ IV = IVC побитно; до включения lnr = 0 (F = F0) побитно; включение при |P| ≥ 630; θ ≡ 0 ⇔ λ* = 0; λ ∈ сетке
CHECK: python3 -m pytest tests/test_s18_iv_walk_nest.py -q
EXPECT: все прошли; в копии «IV ≠ IVC при λ* = 0», «до включения F ≠ F0», «MIN_POOL = 600» дают падения
EVIDENCE: 8 passed; копия: NEST_lam0_not_ivc — 10 падений, NEST_preactive_not_f0 — 12, MIN_POOL_600 — 14

## T6 — синтетика: известный ответ (сильный ⇒ доля оракула > 0,15, IV лучше IVC и IVP; нулевой ⇒ Δ ≥ −0,15 %); правило допуска из таблицы разд. 6 (константы читаются из спецификации); `--check` только читает; ключ `S.IV.SYN` = `S_IV_SYN.csv`
CHECK: python3 -m pytest tests/test_s18_iv_syn_known.py tests/test_s18_iv_syn_rule.py tests/test_s18_iv_syn_chk.py -q
EXPECT: все прошли; в копии подмена порогов, IVP в допуске, знак IVP, запись без слияния ключей, масштаб θ*, шум без калибровки дают падения
EVIDENCE: 11 (known) + 18 (rule) + 6 (chk) passed; копия: SYN_share_005 — 4 падения, SYN_null_050 — 5, SYN_ivp_dropped — 3, SYN_ivp_sign — 7, SYN_write_no_merge — 1, SYN_umin_sign — 1, SYN_noise_uncalibrated — 2

Закрыто 6 из 6. Замечания: (1) на более раннем коде автора `iv_walk --check-ctl` падал: для месяца 2023-12-01 S-IVP дал λ* = 0 (θ = 0, выпуск не зависит от φ), и мутант «выпуск по переставленным φ» неотличим — проверка автора сама выбирала такой месяц; в момент финального прогона T1 проходит (код автора обновлён). (2) `iv_syn --check` в тесте требует `S_IV_SYN.csv` и ключ (теперь есть). (3) Мутация записи `--check` (IV-M9) проверена на обёртке `iv_syn_chk.run` с подменой файла из набора хэшей; сам `--check` читает — хэши CSV/CHECKPOINT и каталога `IV/*` до и после равны.
