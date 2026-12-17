# Bounded synthetic evaluator: результат и стоимость

Добавлены только `per_task_hybrid/learner_objective.py` и `learner_synthetic.py`.
Первый вычисляет original per-task mean QLIKE, analytic gradient и unit-step projected
KKT mapping на supplied fake snapshots. Внутренние donors имеют target<old origin,
receipt≤old issue, старую issue дату и одинаковый branch/version cohort. Outer teacher
требует mature target/receipt строго до cut00. Scales не зависят от trial θ; zero scale
явно означает no-information coordinate. Donor base mass единична. Optimizer отсутствует.

`python3 -W error -m models_v2.gl3v.gibrid.per_task_hybrid.learner_synthetic` — PASS.
Interior finite-difference max absolute gradient discrepancy: 2.30e−11. Проверены
one-sided derivatives на zero feature/pooling и p=1, projected KKT с ненулевым
free gradient на valid bound, zero distance, cold μ=1, собственная метка вне inner
bank, outer-mature-but-inner-late receipt и unknown-row NaN без zero imputation.
Первый pure прогон остановился на small-BLAS matmul warning; contraction заменена
явной `einsum`, формула не менялась. Последние warnings-as-errors и py_compile PASS.

Один objective+gradient проход по всем51 задачам, invented arrays, Python3.9/NumPy:

| Всего строк | Eligible inner pairs | Время, секунд |
|---:|---:|---:|
| 408 | 72 828 | 0.027 |
| 816 | 312 120 | 0.078 |
| 1 632 | 1 290 096 | 0.266 |

Это разовый локальный timing, не performance guarantee. Почти четырёхкратный рост
числа pairs при удвоении rows подтверждает quadratic bottleneck. Измерен ОДИН evaluation,
не число optimizer iterations, cut replays или9-летний запуск. Streaming ограничивает
временные arrays donor rows одного teacher, но не убирает pair count. Малые Ns не
доказывают production budget; full all-peer optimizer сейчас не реализуется.

Fixture constants — только искусственные значения для derivative tests. Не назначены
actual HP/solver/card и не выбраны task policies. Source/closed reads0, optimizer runs0,
actual fits0, quality0. Frozen DYN842 и старые controller/ledger modules не менялись.

Bounded шаг завершён. Если позже потребуется линейная стоимость, можно отдельно описать
ограничение peer channel до causal summary sufficient statistics; это будет другой
estimator с явным изменением формулы, а не скрытая оптимизация этого exact evaluator.
