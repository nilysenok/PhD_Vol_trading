# GATES_IV_MODEL — гейты листа IV-MODEL (копия M.G1–M.G4 из GATES_IV.md; кодер, 13.11.2026)

Владение: `models_v2/s18/iv_model.py`, `iv_model_chk.py`. Только синтетика; реальная RV не читалась; ничего не пишется (`--check-*` хэшируют выходы IV, `S_IV_*` и код модуля до и после).
Вход: `S_IV_SPEC.md` sha256[:16] = 08da255f4359261f — совпал с заданием.

## M.G1 — вложение
CHECK: python3 -W ignore -m models_v2.s18.iv_model --check-nest
EXPECT: «nest ok», код 0; IV-C = F0·mean_T(y) (10⁻¹⁴)
EVIDENCE: код 0. «IV-C: |F/F0 / mean y - 1| = 0.00e+00; beta = 0: max|ln F_IVL - ln F_IVC| = 4.16e-17; nest ok». θ = 0 ⇒ IV = IV-C побитно и a = θ = 0 ⇒ F = F0 побитно проверены в самой команде.

## M.G2 — u > 0
CHECK: python3 -W ignore -m models_v2.s18.iv_model --check-feas
EXPECT: min u_T > 0 на каждом шаге; guard = числу дней с u < 0,25; мутант IV-M1 ловится; код 0
EVIDENCE: код 0. «шагов 8, min u_T по шагам: min 0.0391, финал 0.0791; выпуск: u_raw = [1.0, 1.025, 0.15, 2.5, -1.0], guard = 2; мутант IV-M1 (без проверки u > 0) ловится: True; feas ok».

## M.G3 — градиент, выпуклость, a не штрафуется
CHECK: python3 -W ignore -m models_v2.s18.iv_model --check-grad
EXPECT: градиент против центральных разностей ≤ 10⁻⁷ (5 точек, обе связи); гессиан > 0; ∂штраф/∂a = 0; λ → ∞ ⇒ IV-C; код 0
EVIDENCE: код 0. inv 1.93e-10, log 2.86e-10 (градиент и гессиан); штраф при θ = 0: 0, d(штраф)/da = 0; мутант IV-M6 (a штрафуется) ловится: True; λ → ∞: |a − a_C| = 5.55e-17, max|θ| = 7.82e-11; «grad ok».

## M.G4 — тесты листа (пишет тестировщик; кодер только запустил)
CHECK: python3 -m pytest tests/test_s18_iv_model*.py -q
EXPECT: все прошли
EVIDENCE: «32 passed in 0.88s» (на момент 13.11; тесты тестировщика менялись параллельно — дирижёр перезапускает).

Закрыто 4 из 4.

Решения реализации (без отступлений от спецификации):
- `fit` без признаков и с `free_a=True` возвращает закрытую форму `fit_c` (иначе Ньютон останавливается по |∇| < 1e-11, и 1/(1+a) расходится с mean y на ~1e-12).
- `predict_lnf` возвращает `guard` булевым вектором по дням (число — `guard.sum()`); `fit(..., trace=list)` пишет min u на каждом принятом шаге.
- `prep(Phi, T)(S)`: T, S — индексы строк Phi; константный или нефинитный признак — SystemExit.
- Мутации IV-M1 и IV-M6 ловятся подменой `iv_model._feasible` / `_pen` и боевым вызовом `fit` / `loss`.
