# Статический допуск own-L_J DEV replay

Scope: только прямые S01 dev endpoints 2016-12-31 и 2018-12-31,
54 ключа, без новых метрик, final/OOS и кэшей как входов модели.
READ_AUTH до подписи оставался false; actual raw reads при этом review 0.

## Проверенный call graph и часы

CLI вызывает metadata preflight раньше импорта source/core. Gate требует
свою ветвь/копию, committed code/auth/passport, точные hashes 52 locked
files, фиксированные endpoints и запреты metrics/final/oracle-input.
Независимый verdict теперь привязан к SOURCE_CODE_LOCK SHA256:
34af0a6852b3524922ce6357feb52716bf6fdbeed6bf466729f2ea49f7253109.
Первичный недостаток scope-only привязки исправлен до raw read: новый
код/lock больше не может использовать старую независимую подпись.

Core вызывает query/state/feature/fit kernels, не recover/cache readers.
Source-функция допускает только два dev endpoints и проверяет групповые
source SHA. State fit берёт date<cut; subsequent replay path выбирается
строго до origin. Для начала/конца блока первичный код отдельно сравнивает
физически обрезанный panel. Cut/end и query s сохраняются в экспортах.

На каждом h сначала выдаётся XP, затем T0 и L_J. Только после issue
получаются Y/v. Teacher банк получает неизменённые исторические denominators:
XP/O/T0/R для bank16 и T0 для bank19. h1/h5/h22 не смешиваются. Внешние
2016/2018 не пополняют training bank. Внутренние кварталы сохраняют
только цели своей квартальной панели; исключённые cross-quarter пары
позже не пересоздаются. Дополнительно eligible требует s<v<cut.

Предложенное усиление экспорта реализовано до seal: явные denominator
матрицы, sourceblock и denominator SHA; текущие O/R сохраняются вместе
с выбранными B/XP/T0/L_J. Это позволяет checker подтвердить teacher
immutability, а не только правильность относительных потерь.

## Выполненные чистые проверки

- `python3 -W error -m models_v2.gl3v.gibrid.own_lj_dev --self-test`:
  PASS, including pure-import IO denial, gate-first sentinel, physical
  prefixes, cold/horizon sentinels, target session dates и strict maturity.
- Отдельный свежий процесс импортировал screen591 при запрете
  pd.read_parquet/read_csv, np.load, Path.read_text/read_bytes: PASS,
  транзитивный source import не открыл исторических значений.
- `python3 -W error -m docs.plany.gibrid.review_own_lj_dev.static_synthetic`:
  независимая synthetic chronology/teacher проверка PASS. Проход изменяет
  anchor между блоками и горизонтами, восстанавливает bank по собственной
  целевой оси и подтверждает permanent discard/immutable denominators.
- Все 52 hashes source lock совпали; AUTH всё ещё false в момент подписи.

## Что именно разрешает подпись

SOURCE_REVIEW.json разрешает root запечатать и выполнить только этот DEV
replay после commit code/lock/review и отдельного изменения READ_AUTH.
До root seal никакого чтения source этой подписью автоматически не было.
Она не является подтверждением фактического равенства 216 матриц.

Независимый checker подготовлен в verify.py. После seal он отдельно
читает filtered dev parquet с собственным reader и source-SHA проверкой,
проверяет B и личные target dates/Y, masks, issue из замороженных beta,
bank teachers/denominator SHA/sourceblock и permanent history, затем
сравнивает все B/XP/T0/L_J с прежними dev oracle matrices по 54 ключам.
Oracle открывается только в checker после собственной выдачи primary;
его значения никогда не возвращаются в primary или параметры.

Часть pure XP/feature/solver kernels общая с историческим конвейером.
Фактическая parity проверит их wiring, cut и прогнозы; она не называется
независимой с нуля реализацией всех численных функций. Новый checker
имеет отдельные raw-query, target, issue и bank формулы. Никаких QLIKE,
RMSE/MAE, benchmark/DM или оценочных раскрытий он не рассчитывает.
Actual DEV_EQUALITY остаётся PENDING до разрешённого исторического запуска.

После первичной статической подписи независимый checker дополнен
state_reference.py: собственные variogram/NNLS pooling, скалярный
posterior/filter и XP forecast, без вызова state592/revisions596.
На искусственной панели с IRAO break он независимо сравнен с primary:
stats/parameters/state paths прошли, максимальное отклонение состояния 0.
Это чистая синтетика; реальные source/forecast values до root seal
не читались. Реальная проверка запланирована только после полного
primary export 54 ключей и manifest, а не на незавершённых выходах.
