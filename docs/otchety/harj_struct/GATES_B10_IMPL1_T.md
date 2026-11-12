# GATES — S-B10-IMPL-1, тесты (kodir-тестировщик), 12.11.2026 (закрыт 16:37 по date)

Тесты: `tests/test_s18_b10_{model,model_h,model_rec,model_mut,layers,layers_h,layers_mut}.py`. Мутации подложены monkeypatch в процессе теста (разрешено заданием; файлы `models_v2/` не правились, копии в scratchpad не понадобились). Мутант «ловится» = тест `test_mut_*` проходит (детектор на мутанте непуст), на честном коде детекторы пусты (`test_honest_detectors_are_clean`).
Префикс CHECK: `cd /Users/nilysenok/Desktop/Старое/PhD_Vol_trading; python3 -W ignore -m pytest tests/test_s18_b10_model_mut.py tests/test_s18_b10_layers_mut.py -q -k "<k>"`.

## T1 — все тесты проходят на реализации автора
CHECK: python3 -W ignore -m pytest tests/test_s18_b10_model*.py tests/test_s18_b10_layers*.py -q
EXPECT: passed, 0 failed
EVIDENCE: 48 passed in 11.26s (rc 0)

## T2 — мутация «b внутри рекурсии» (Н7) ловится
CHECK: … -k "mut_b_in_recursion"
EXPECT: 1 passed
EVIDENCE: 1 passed, 17 deselected

## T3 — «нет ветки при b = 0» (Н5, 39 дат) ловится
CHECK: … -k "mut_no_branch"
EXPECT: 1 passed (внутри: ровно 39 расхождений на реальных π)
EVIDENCE: 1 passed, 17 deselected

## T4 — «ветка torch.where в потере» (градиент по b в нуле) ловится
CHECK: … -k "mut_where_branch"
EXPECT: 1 passed
EVIDENCE: 1 passed, 17 deselected

## T5 — S-B10S: ln F(0,0) и ω по cfg8 вместо rck.C (c0 игнорируется) ловится
CHECK: … -k "mut_b10s_x0"
EXPECT: 1 passed
EVIDENCE: 1 passed, 17 deselected

## T6 — b чужого состояния (s ↔ 1 − s) ловится
CHECK: … -k "mut_foreign_state"
EXPECT: 1 passed
EVIDENCE: 1 passed, 17 deselected

## T7 — состояние дня t⁺ вместо d_j ловится
CHECK: … -k "mut_state_of_day_t"
EXPECT: 1 passed
EVIDENCE: 1 passed, 17 deselected

## T8 — ω = 1 (без масштаба) ловится
CHECK: … -k "mut_omega_one"
EXPECT: 1 passed
EVIDENCE: 1 passed, 17 deselected

## T9 — ω по всем датам, а не по T (не PIT) ловится
CHECK: … -k "mut_omega_over_all"
EXPECT: 1 passed
EVIDENCE: 1 passed, 17 deselected

## T10 — штраф b не передан ловится
CHECK: … -k "mut_penalty_of_b"
EXPECT: 1 passed
EVIDENCE: 1 passed, 17 deselected

## T11 — detach в ветке u > ln κ ловится
CHECK: … -k "mut_detach_in_tail"
EXPECT: 1 passed
EVIDENCE: 1 passed, 17 deselected

## T12 — π дня t⁺ вместо d_j ловится
CHECK: … -k "mut_pi_of_day_t"
EXPECT: 1 passed
EVIDENCE: 1 passed, 17 deselected

## T13 — β на всех днях (в state и в слое W5) ловится
CHECK: … -k "mut_beta_on_all_days"  (два теста) и `-k mut_beta_nan_refit`
EXPECT: passed
EVIDENCE: по отдельности `mut_beta_on_all_days_in_state` 1 passed; `mut_beta_on_all_days_in_layers` 1 passed (после исправления порядка кэша эталона)

## T14 — старты θ ≠ CM._x0("CK", r) (и старты b ≠ rng(1000 + r)) ловятся
CHECK: … -k "mut_starts"
EXPECT: 2 passed
EVIDENCE: `mut_starts_not_cm` 1 passed; `mut_starts_of_b` 1 passed

## Реестр
закрыто 14 из 14; ABANDON: 0; pending: 0
