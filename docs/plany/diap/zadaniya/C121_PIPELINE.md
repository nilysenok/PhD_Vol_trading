# C121 synthetic implementation

После FINAL и согласования API. Независимая роль пишет только
c121_independent_*.py, tests/diap/test_c121_pipeline.py,
state/c121_pipeline_check_GATES.md и krugi/c121_pipeline_check_verdict.md.
Автор ведёт остальные новые модули, аудит архива, proof и stage.
Старые файлы не трогать. История только после двух проверок,
заморозки кода, commit и отдельного GO. Никакого V.

Обе роли экспортируют в своих c121_pipeline/c121_independent_pipeline
SourceCache, callbacks(full,standard,original,descriptors),
score_result, central_result(market,name,*,cache=None,years=None,offset=0)
по API C120. Последняя функция обслуживает также B0 и ROLL,
но не CTRL. Строгий int offset −1,0,1 по возрастанию параметра,
у диагностик только 0. Названия из карточки. 12 callback
CTRL-S5/S6, B0-S5/S6, ROLL-S5/S6, затем CENTRES в порядке C120.
У CTRL прежние четыре views. У B0 primary и half, второй путь
получается применением множителя .5 к ledger, позициям и комиссии,
не повтором source/clock. У прочих только primary. У всех кроме
CTRL metadata policy_id, offset, policy_years и доказательства
входов как C120. Финансы на новых позициях, новые дробные проверки,
обход бинарного guard старых модулей через подмену запрещён.

Сохранить у каждого нового view всё как C120 кроме evening и orders.
events = все C110 EVENT_COLUMNS, через c110_source.generate у автора
и c112_independent_source.generate у второй роли. Включая прогрев,
до окна и отказы. Источник идентифицируется как B0|..., его L_star
не пересчитывается после входа. На повреждении c121_partial
как C120, частичная хронология до известной границы.

## Дополнительные таблицы вместо evening и orders

- decisions для каждого source, поля ticker source_id bar
  decision_time reason selected. bar исходный, время signal_time,
  selected bool. Приоритет warmup (до 2015), window/NO_FEATURE
  из события, occupied (в позиции либо уже был полный выход в дату),
  selected. Последнее означает отправленную заявку независимо
  от будущего fill. Новая заявка после закрытий до opens T.
- ledger только фактические изменения, включая частичные.
  ticker source_id bar timestamp old_x x fee price reason.
  bar и timestamp открытия. reason entry/add/renew/reduce/restore/exit.
  renew — фактический частичный выход Б или ROLL.
  reduce/restore только В. Полный выход всегда exit.
- actions все фактически принятые управляющие решения и отмены.
  ticker source_id timestamp action. По одному add при первом
  достижении у А, renew при решении Б или ROLL в T0, div при
  отмене положительного изменения на открытии и expired для
  неисполненного входа ровно в 18:00. Никаких иных строк.
  На правом краю pending определяется по selected, actions,
  ledger, modes и календарному сроку. Все управляющие решения
  записываются при их принятии, даже если итоговый open пропущен.
- modes у В только на фактической смене режима, включая reset
  при пустой книге. На остальных всегда пустая. timestamp mode
  active below above. mode строка RED либо NORMAL после смены,
  три целых счётчика m,b,g, при reset все три нуля.
  Голосуют до открытий T, после публикации всех закрытий T.
  Время T должно иметь хотя бы одно закрытие, включая v0.
- Порядок полей точный. Сортировка перед сравнением. Времена
  Timestamp без tz, размеры/комиссии/цены float, индексы int.
  Даже пустые таблицы имеют указанные колонки.

Обязательные границы и исполнение из карточки, ошибки открытия и
закрытия вплоть до partial, бинарный guard старых модулей неизменен.
Проверить комиссии, календарь и одну сделку на всю кампанию.
Две полные синтетики (реальные входы/выходы и cash) по 12 вызовов
в каждой роли и 20 views, 340 массивов, допуск по деньгам 2e−12.
Сделать содержательные сценарии add, renew и RED/restore/reset
на обе стратегии, помимо тестов дат/равенств/запретов/дыр.
Маркеры C121_BOTH_POSITIVE_PASS и C121_BOTH_CASH_PASS по разу.
CHECK через c121_proof.py, свой каталог на роль.
