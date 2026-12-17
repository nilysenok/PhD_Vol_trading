# Finite-rank V2 learner: executable mathematical core

Реализованы только NEW `per_task_hybrid/learner_data.py`, `learner_stats.py`,
`learner_core.py`, `learner_optimize.py`, `learner_optimizer_synthetic.py`.
Это supplied-snapshot API/optimizer, не actual source adapter, не обученный
на рынке51-task hybrid и не production/source/quality permission.
Frozen842 и ранее проверенные learner_objective/learner_synthetic не изменены.

## Минимальный путь API

- `issued_basis(chi,rms,past_count)`: использует ДАННЫЙ causal ownpast RMS;
  empty history→None, known RMS0→нулевые arms. Не оценивает scaler по cut.
- `Row`: immutable tuple basis и ratio/receipt/cohort snapshot. Ratio означает
  Y/ТОГО САМОГО issued H152. Caller обязан предоставить квалифицированные
  denominator/version/units/clock; tuple/cohort tag сами этого не доказывают.
- `prepare(rows,task,cut,cohort,width)`: cut00 mature teachers, их original
  per-task weights и source-compatible donor events. None basis остаётся
  permanently ineligible donor; cold teacher даёт constant μ1 loss, не drop.
- `Replay`: фиксированные α/δ/κ, finite per-donor moments, monotone queries,
  append новых receipts, semantic dedup и запрет retroactive append. Activation
  max(known,target+1 I09); query LATE включает известные к нему events.
- `evaluate`: original V2 J/analytic gradient. `predict`: те же moments,
  но без teacher label/optimizer; simplex проверяется. `fit`: один canonical
  SLSQP. `fit51`: exact51 task keys; каждую задачу оценивает отдельно.

При отсутствии own history или хоть одного qualified inner-bank query —
COLD, не fake prior-only learned map. Failed fit не считается usable только
из-за меньшего J. Actual controller/source/OOF/uncertainty integration здесь нет.
Source-фильтр future данных должен предшествовать созданию Row в будущем
adapter; данный pure API работает с уже supplied records, не с файлами.

## Та же V2 математика без stale-age underflow

Для каждого receiving j/donor k выбирается latest ELIGIBLE target reference r.
C(d)=exp(−δ(d−r)) Z, Z=Σexp(−δ(r−target_q)). Общий factor сокращается
в S/C. Хранятся normalized basis/ratio moments, их δ-derivatives, logZ,
∂logZ/∂δ и count. No-receipt passage оставляет normalized mean неизменным,
как требует V2; это не прежний cumulative-count estimator.

При вставке — stable old/new log-mass mixture. Для доли p старого bank:
p'=p(1−p)(∂logZ_old−∂logw_new); Anew=pAold+(1−p)φ,
Anew'=pAold'+p'(Aold−φ). Это quotient C' в другой численной форме.
Поздний receipt использует TARGET age; будущие rows не активируются раньше.
Неизобразимый component weight/mean/gradient даёт numerical failure, не
"empty history", floor, clip или silent model change. Huge stale query gaps
сами по себе не обнуляют непустой bank. Полный numerical budget ещё не доказан.

Непересекающиеся donor groups и κ-simplex сохранены; group multiplicity
не нормируется скрыто. μ остаётся convex combination {1,past ratios}.
Одно replay имеет линейную в ledger стоимость; состояние O(51M) на j,
O(51²M) для всех j, кроме immutable event ledger и результата fit.
Каждый trial δ переигрывает events; старые contexts/quotes не меняются.

## Цель и сертификат

J=(Σ[r/μ+ln μ]+P)/n, P=½||θ−(e0,0,uniformκ)||²+Σnewα.
Scalar fsum и analytic μ/δ/α/κ gradients, без иного loss/row reweight.
KKT — unit projected-gradient mapping на orthant×simplex; отдельно primal
feasibility≤min(gtol,1e−10). Требуются scipy success И этот сертификат.
Global/local minimum, unique parameters и optimal51 НЕ объявляются.

Численные solver options задаются явно caller. В manufactured fixture только:
maxiter500, gtol2e−6, ftol1e−13; один start, никакого grid/restart/polish.
Это не выбранные по реальным результатам settings/model card.

## Проверки и сохранённый отрицательный claim

Команда correctness:
`python3 -W error -m models_v2.gl3v.gibrid.per_task_hybrid.learner_optimizer_synthetic`

PASS: literal pairwise means, finite-difference μ/J gradients, future receipt
poison, immutable unknown basis/no backfill, empty history, stale gaps,
exact51 API (2 fitted/49 cold), independent boundary/simplex KKT conditions.
AFLT/h1 восстановила нужную положительную coordinate; две задачи получили
разные α/κ. Это nontrivial recovery, НЕ полное восстановление двух истинных карт.

Первый strict recovery claim **FAILED**: ALRS/h5 выбрала stationary peer-only
constant вместо relevant coordinate. V2 prior/start/120-row fixture/solver
НЕ менялись для получения прохода. Correctness/KKT и recovery — разные claims.
В stdout явно `STRICT_TWO_TASK_RECOVERY_CLAIM=False`. Воспроизвести именно
сохранённый отрицательный claim можно с `--require-two-task-recovery`:
он всё ещё завершает assertion failure. См. STOP0, FIRST_RECOVERY.json и
STRICT_RECOVERY_REPLAY.txt. Это не переименованный общий PASS.

Исправлена также моя ошибка namespace: первоначально я перезаписал старый
tracked learner_synthetic.py. Свой тест перенесён в NEW optimizer_synthetic;
оригинал восстановлен exact HEAD. git diff старых двух modules пуст.
Никакие real fit, forecasts, quality или baseline counters не запускались.

Остаются будущими: qualified H152-issued bridge, source/clock adapter,
controller/uncertainty contract именно для learned weights, независимая
проверка optimizer и prospective DEV всей процедуры. Данный слой не должен
выдавать свои retrospective fitted means за действительно issued OOF quotes.
