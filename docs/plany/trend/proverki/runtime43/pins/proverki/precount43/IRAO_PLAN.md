# Предложение одного bounded data-only вызова — запуск только после GO

Цель: разрешить конкретную неопределённость единиц IRAO около известной
консолидации2015, не считать доходность/TR/стратегию и не менять источник.

Ровно один pd.read_parquet старого HOURLY source из PRECOUNT43 result:

```python
columns=['ticker','datetime','open','high','low','close']
filters=[('datetime','>=',Timestamp('2014-12-01')),
         ('datetime','<',Timestamp('2015-02-01')),
         ('ticker','in',['IRAO','SBER'])]
```

IRAO и контрольный SBER читаются в одном узком диапазоне: у SBER
в сохранённом parent precount missing_global_days=0, поэтому его даты
задают здесь прежний общий календарь. Для SBER используются только
timestamp/presence; OHLC не выводятся и не анализируются. Один IRAO
сам не доказывает пропуски относительно рынка. Arrow фильтр до reader.
Никаких иных parquet
или CSV источников, новых данных, политик очистки, outlier thresholds.

Проверки: path/stat/schema и frozen harness before/after, upper bound,
finite positive OHLC, unique ticker/timestamp, O/C внутри H/L. Только
последние H1 close каждого дня в прежних часах10…18 и source presence.
Вывести absolute OHLC последнего наблюдения IRAO до20.01 и первого
наблюдения после, список наблюдённых/пропущенных global days и valid
endpoint flags по прежнему правилу. Факт масштаба можно описать абсолютными
ценами рядом с существующим factor100; не вычислять рыночную доходность,
TR, benchmark, excess, торговую прибыль, Sharpe или новые параметры.

Проверить: пересекает ли известную границу unit jump хоть один VALID
общий adjacent interval. Если до/после разделены missing global day,
оба endpoints-интервала unknown и никакого "сшивания" через gap нет.
Если граница внутри valid interval или единицы остаются неясными,
whole43 blocked, только новый parent decision; auto-adjust запрещён.

Выходы только /tmp/trend43_irao_dataonly/result/{result.json,log}, raw source
не переписывать. В результате указать один read, source stat, bounded
frame SHA и даты. Новых моделей/attempts0. Не переходить автоматически
к full reference или smoke. Этот план — предложение, не разрешение.
