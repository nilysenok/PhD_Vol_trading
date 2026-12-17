# Сохранённые первые pure FAIL и collision

Источник — manufactured120-row/two-task learner prototype, не actual market fit.
Исходный запуск остановился на duplicate issue: future-poison fixture имела тот же
semantic(task,origin,cohort), что существующий donor. Проверка корректно отвергла
fixture; изменён только уникальный origin этого искусственного poison record.

Следующий запуск с неизменными V2 prior/start/dataset и SLSQP options остановился:
`assert point['J']<point['initial_J'] and point['theta'][coordinate+1]>.05`.
AFLT/h1 прошла, ALRS/h5 не восстановила заранее объявленную relevant feature.
Обе точки при последующей инспекции удовлетворяли stationarity; ALRS выбрала
peer-only constant. Это сохранённый провал recovery claim, не ошибка критерия KKT
и не доказательство глобального optimum. Prior/start/120row data/solver settings
ради прохода НЕ меняются. Корректность алгоритма и этот claim оцениваются отдельно.

Также обнаружена ошибка namespace reviewer: новый тест был записан в существующий
tracked learner_synthetic.py. Собственный текст перенесён в NEW
learner_optimizer_synthetic.py; оригинал restored exactHEAD bytes. Другой tracked
learner_objective.py не изменялся. Это исправление собственного overwrite,
а не замена прежнего verified proof. Никаких actual/source/quality reads.
