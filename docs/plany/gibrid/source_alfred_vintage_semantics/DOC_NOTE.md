# ALFRED vintage semantics: documentary finding, anomaly unexplained

17.12.2026. Только сохранённые method/probe plans и официальная документация.
Public web/docs/PDF читались; data endpoints, quotes, Y, модельные файлы,
новые probes и numeric audit не запускались. Gates и старые артефакты не
менялись. Исходный сообщённый case: observation 08.10.2018 под vintage
05/06/07.10.2018 обеих VIXCLS/VXVCLS. Это metadata контекст поручения,
не результат нового самостоятельного просмотра значений.

## Документированные факты

**F1 — observation и vintage являются разными временными осями.**
ALFRED Download Help определяет observation как период измерения, vintage
как состояние данных на историческую дату. Full snapshot должен содержать
известные тогда observations. В interval output realtime_start/end задают
период действительности конкретной ревизии; current end может быть missing.
Это не обещание, что все observation dates обязательно равны vintage.
[Download Data Help](https://alfred.stlouisfed.org/help/downloaddata)

**F2 — vintage не является timestamp физического скачивания в ALFRED.**
Help описывает приоритет датирования: дата источника, затем data provider,
затем первая доступность в FRED, когда более точной даты нет. Добавление
после выпуска обычно происходит в течение рабочего дня; слово «обычно»
не задаёт максимальную задержку. Проверка vintage по первичному источнику
выполняется при возможности, иначе используются third-party services.
[ALFRED Help](https://alfred.stlouisfed.org/help)

**F3 — официальный исторический workflow прямо считает future observation
ошибкой загрузки, а не нормальной интерпретацией vintage.**
Help до сих пор ссылается на legacy manual Populating an ALFRED-type
Database. Step 9A, PDF page 22 (printed page 21), перечисляет constraint
`fred_obs_ped_lteq_vsd`: последняя observation имеет дату позже release,
которому её назначают. Процесс требует исправить ошибки до публикации.
Step 8B отдельно преобразует archive dates в release dates. Это старый
процесс, не доказательство нынешнего backend и не диагноз VIX2018.
[Официальный manual](https://alfred.stlouisfed.org/docs/populating_alfred.pdf#page=22)

**F4 — realtime interval содержит границы включительно и не даёт clock часа.**
Общий API описывает date-based закрытый интервал известности. Сам YYYY-MM-DD
не удостоверяет получение до 09:00 Moscow и не задаёт точную intraday latency.
[Real-Time Periods](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html)

**F5 — release calendar не является гарантией website delivery.**
Документация release/dates прямо различает даты источника и доступность
на FRED/ALFRED. Ни endpoint, ни API key в этой работе не запрашивались.
[Release Dates documentation](https://fred.stlouisfed.org/docs/api/fred/release_dates.html)

## Что эти факты объясняют — и чего не объясняют

Source-assigned historical release date может отличаться от времени
физического добавления/скачивания. Поэтому нынешний receipt UTC сам по себе
не заменяет vintage и не опровергает легитимную историческую реконструкцию.
Официальные caveats также исключают превращение D+2 calendar lag в доказанный
универсальный bound доставки. Это был явно условный clock, а не SLA.

Но эти caveats НЕ делают будущий daily close доступным раньше его даты.
В сохранённой method evidence обе серии обозначены Daily, Close. Не найден
официальный источник, который разрешает именно их observation_date>vintage
как особую корректную convention. Source release dating — возможная зона
ошибки/реконструкции metadata, а не доказанная причина конкретных шести cells.
Общий ALFRED допускает разные временные смыслы рядов; это не автоматическое
разрешение применять смысл прогнозного ряда к этим closing indices.

Гипотезы о holiday/calendar processing, batch assignment, source metadata
error или endpoint-specific expansion остаются гипотезами. Документы не
устанавливают ни одну для октября2018. Совпадение case у двух серий не
доказывает общий upstream bug. Новый лаг, timezone correction, перенос
дат, численное совпадение с будущим close или удаление cells не выбираются.

Чистая арифметика прежнего D=origin−2 не спасает case целиком:

| D | origin=D+2 | observation=08.10 относительно origin |
|---|---|---|
| 05.10.2018 | 07.10.2018 | observation>origin |
| 06.10.2018 | 08.10.2018 | observation=origin, не strict past dailybar |
| 07.10.2018 | 09.10.2018 | observation<origin, но всё ещё >D |

Последняя строка совместима только с более слабой проверкой даты origin;
это не восстановление исходной as-of-D semantics. Таблица не устанавливает
intraday publication clock, не выбирает новый lag и не ослабляет gate.

## Что могут и не могут установить уже подготовленные bounded probes

Normal solo window coed=D не позволит увидеть ряд с датой>D по конструкции
запроса. Его отсутствие в таком ответе не объясняет anomaly и не доказывает
PIT. Extended end 08.10 при том же vintage позволяет отличить поведение
solo от bulk; проверка raw date/missing-kind/hash не требует читать quotes.
Совпадение normal и bulk на prefix<=D способно подтвердить только точную
prefix-equivalence двух интерфейсов, не историческую публикацию этих данных.
Возврат future nonmissing и в solo сузит диагноз до archive/semantics path,
но не установит точный источник ошибочной release assignment.

Даже date clipping obs<=D — необходимое ограничение прямого future-close
доступа, но недостаточный proof честности остальных ревизий: backdated
revision могла изменить и старые observation dates. Поэтому clipped prefix
не становится автоматически уже допущенным LAST_FINITE21_V1. Семантический
verdict, independent finite/prefix audit и root scope decision нужны отдельно;
старый failed future-cell gate не заменяется новым PASS задним числом.

## Оставшаяся граница usable API

При принятом conditional ALFRED archive contract API может утверждать лишь
«selected finite state из данного archive column под данным vintage» с
original dates/ages/receipt provenance. Это пока не stronger claim «цитата
была действительно опубликована и получена до historical Moscow morning».
Потенциальное возобновление источника требует явного scope/quality verdict
после probes; этот документ его не выдаёт и не меняет модель/лаг/маски.

Документированный итог: есть причина осторожно трактовать reconstructed
release dates; нет найденного официального объяснения или численного bound,
который оправдывает именно эти future cells. Сохраняется semantic STOP.
