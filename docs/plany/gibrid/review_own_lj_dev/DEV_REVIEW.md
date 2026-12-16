# Own-L_J DEV replay: независимая фактическая сверка PASS

После root seal baa94dd92 и полного primary export выполнен отдельный
checker. Область — только S01 dev endpoints 2016/2018 и 54 исходных
ключа; никакого нового кандидата, benchmark/DM или оценочных метрик.

## Фактический результат

Все 216 выбранных матриц B/XP/T0/L_J, 308040 прогнозных значений,
совпали с прежними dev oracle matrices. Отдельно проверены hashes
canonical little-endian float64: **216 из 216 совпали побайтно**.
Максимальные абсолютное и относительное отклонения — оба 0.
Oracle использовался только в конце независимого сравнения, никогда
не входил в primary raw replay, параметры или teacher bank.

## Что проверено независимо от primary wiring

- Отдельный filtered parquet reader с ровно двумя dev endpoints,
  schema/source SHA по каждой бумаге и собственным путём к S01.
- Собственные raw B и личные h1/h5/h22 target dates/Y, включая границы
  кварталов и IRAO invalid target mask.
- Независимые variogram, NNLS pooling и state parameters на date<cut;
  скалярный posterior/filter с Gauss–Hermite quadrature и XP forecast.
  Все экспортированные state paths/parameters/stats/rates совпали.
- T0 и L_J issue заново из frozen beta, centers/scales и query design;
  градиенты проверены отдельно, без повторного вызова primary solver.
- Полные bank16/bank19 по прошлым immutable issued denominators,
  sourceblock и denominator SHA; личные clocks и permanent cross-quarter
  discard. Внешние годы training archive не дополняют.
- Training masks/teacher targets и сравнение каждой выбранной матрицы
  на каждом из 54 dev ключей. Primary outputs не изменялись.

Часть feature/solver kernels в primary общая с историческим кодом;
независимая сверка не объявляется новой с нуля реализацией всех 19
признаков или оптимизатора. XP и raw clocks/teacher/issue проверены
отдельными формулами, а historical forecasts — отдельными oracle файлами.

## Остановка и исправление checker

Первый исторический запуск checker отказал на преобразовании сохранённой
0D ndarray даты в pandas.Timestamp. Полный вывод STOP_CHECKER0.txt
сохранён. Исправлена только scalar extraction в независимом checker;
модель, primary code/lock и primary outputs не менялись. Следующий
проход завершён exit0. Затем по отдельному запросу research добавлен
точный счётчик bitwise hashes; повтор тоже exit0 и подтвердил 216/216.
Первичный replay, по отчёту и его manifest, выполнен без перезапусков.

## Воспроизведение и предел вывода

`python3 -W error -m docs.plany.gibrid.review_own_lj_dev.verify`
EVIDENCE: DEV_EQUALITY.json, passed=true; 54/216/308040; hashes216/216;
metrics_computed=0; final_panels_read=0.

Это технический PASS собственной абсолютной dev L_J chain. Он не
подтверждает прогнозную полезность NFCI кандидата, не выполняет планки
Г006 и не открывает annual production/final readers. Последующие
производственные граф/расписание и новый 6/6 кандидат требуют своих
карточек, guard и независимой приёмки.
