# GATES_IV_MODEL_T — тестировщик листа IV-MODEL (S-IV, `S_IV_SPEC.md` разд. 2–5, 11; `GATES_IV.md` M.G1–M.G4), 13.11.2026

Тесты: `tests/test_s18_iv_model_{core,fit,prep}.py` (+ помощник `test_s18_iv_model_h.py`). Мутации — копии `iv_model.py` в `<scratchpad>/iv_mut_model/*.py`, подключение переменной `IV_MODEL_PATH`:
`IV_MODEL_PATH=<копия> python3 -m pytest tests/test_s18_iv_model_core.py tests/test_s18_iv_model_fit.py tests/test_s18_iv_model_prep.py -q`. Тесты не пишут в `data/`, `docs/`, реестр, CHECKPOINT.

## T1 — тесты проходят на коде автора
CHECK: python3 -m pytest tests/test_s18_iv_model*.py -q
EXPECT: все прошли
EVIDENCE: 32 passed (код 0)

## T2 — IV-M1: шаг Ньютона/потеря без барьера u > 0 (`m1a_step`)
EXPECT: падает
EVIDENCE: 2 failed (`test_fit_keeps_u_positive_on_every_newton_step_and_reaches_optimum[0.0|0.01]`), 30 passed

## T3 — IV-M1: выпуск без порога 0,25 (`m1b_guard`)
EVIDENCE: 1 failed (`test_guard_floor_025_and_counter_on_issue`)

## T4 — IV-M6: a штрафуется (`m6_pena`)
EVIDENCE: 6 failed (потеря = эталон, условия 1-го порядка, a при λ → ∞, градиент ×2)

## T5 — IV-M12: IV-C не в закрытой форме 1/(1+a) = mean y (`m12_ivc`); θ = 0 ≠ IV-C побитно в predict_lnf (`m12b_pred`)
EVIDENCE: m12_ivc 3 failed; m12b_pred 5 failed

## T6 — градиент/выпуклость: градиент искажён (`grad_sign`)
EVIDENCE: 3 failed (стационарность, FOC)

## T7 — IV-M10: стандартизация по всей выборке (`m10_prep`), ddof = 0 (`m10b_ddof`); подстановка нефинитных (`fill_nan`); неостановка Ньютона возвращает последнюю точку (`maxit_ret`)
EVIDENCE: m10_prep 2 failed; m10b_ddof 1 failed; fill_nan 1 failed; maxit_ret 1 failed

## T8 — IV-M9: `--check-nest/-feas/-grad` — код 0, «nest ok», хэш `data/regen/harj_struct/**` и `iv_model.py` до/после равен
EVIDENCE: прошёл на коде автора (в T1). **Мутант «check пишет файл» не прогнан**: подмена `iv_model_chk` потребовала бы записи вне scratchpad; детектор следит только за `data/regen/harj_struct` и `iv_model.py`. Гейт закрыт частично.

Закрыто 7 из 8 (T8 — частично: мутант IV-M9 не прогнан). Расхождения API: `prep` — `f(S)` у автора за время работы менялся (индексы ↔ матрица); тесты терпимы к обоим (`apply_prep`). `fit` получил необязательный `trace` (используется тестом IV-M1).
