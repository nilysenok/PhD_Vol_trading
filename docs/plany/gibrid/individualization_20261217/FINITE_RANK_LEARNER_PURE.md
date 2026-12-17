# Один bounded pure шаг V2

После math ACK выполнен только manufactured replay в
`models_v2/gl3v/gibrid/per_task_hybrid/finite_rank_synthetic.py` (106 строк).
Это не optimizer, learner fit, source adapter или production runner.
V1/design и V2/choice сохранены отдельно; DYN842 не менялся.

Команда `python3 -W error -m models_v2.gl3v.gibrid.per_task_hybrid.finite_rank_synthetic`
завершилась PASS. Проверены:

- Literal pairwise new-kernel sums против lazy per-donor S/Sy/C и δ-derivatives:
  5 canonical donors, все4 groups,26 query dates; max gradient difference1.06e−15.
- Analytic μ-gradient против finite differences, включая quotient C': maxabs7.18e−11.
- Late receipt, target=origin exclusion, zero/kernel/cold cases; неизвестный RMS не0.
- V1 peer-only data-gradient trap и V2 canonical positive-start escape:
  μ=7/6, tangent QLIKE derivative−20/49. Это один пример, не global-fit гарантия.
- Simplex projection/KKT и sum-loss+P divided-by-current-n algebra.
- Constant-flow ratio2 при history lengths5/40/120 даёт μ1.2 во всех случаях;
  после паузы без receipts mass не гасится, как явно заявлено в V2.

Basis sign arms действительно неотрицательны и mutually exclusive для одной
координаты; issued basis/scales не зависят от trial parameters. Полное оптимизационное
objective/preprocessor обучение и production timing здесь не реализованы. Аналитическая
линейная стоимость sufficient replay не равна доказанному полному9-летнему бюджету.

Source/closed reads0, optimizer runs0, actual fits0, quality0, HP-grid0.
Следующий stage отдельно требует решения root; bounded шаг завершён.
