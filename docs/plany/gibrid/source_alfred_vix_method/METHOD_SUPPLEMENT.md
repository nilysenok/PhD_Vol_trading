# Дополнение метода ALFRED VIX/VXV: полные первичные тела сохранены

Подписанный source_alfred_vix_pilot не менялся. Здесь только новые
официальные document тела и bounded future collection plan.

## Полученные тела и первое ограничение

Ровно 4 HTTP attempts,259035 байт в сумме, timeout30s, без auth,
редиректов, UA/cookies overrides, JS исполнения и CSV запросов.

| Тело | HTTP | Байты | Тип/статус |
|---|---:|---:|---|
| ALFRED VIXCLS attempt1 |502|235|HTML gateway, не metadata|
| ALFRED VXVCLS |200|64860|Полная официальная HTML metadata|
| Cboe IC14-075 |200|128718|Полный PDF,1 страница|
| ALFRED VIXCLS attempt2 |200|65222|Полная официальная HTML metadata|

Requested/final URLs и body SHA256 в manifest.json,
manifest_remaining2.json, manifest_vix_retry.json. First502 не заменён.
VIX retry отдельно разрешён root после успешного VXV с того же хоста
и диагностики gateway без auth/429. Retry тот же URL после>=60s;
attempt2 содержит previous_failure_sha256. Больше запросов нет.
HTTP headers с Set-Cookie/2 сохраняются только локально; publication
manifests их исключают. Полные тела остаются неизменными.

## Что теперь можно проверить offline

ALFRED VIXCLS HTML хранит Units history: Percent с 22.11.2010
по 16.04.2014; Index с 17.04.2014. Daily Close, NSA. VXVCLS HTML
хранит Index/Daily Close/NSA и Title/Release history с 17.04.2014.
Это точные metadata labels, не доказательство преобразования единиц.
В проверенном pilot VIX overlap до/после метки не менялся, но это
локальное наблюдение, не доказательство всех исторических пересчётов.

Cboe circular IC14-075 от 22.09.2014 описывает spot VIX как 30-day
expected volatility SPX и объявляет включение SPX Weeklys с 06.10.2014.
Он отдельно отличает spot метод от exercise/final settlement. PDF
не меняет VXV в CFE futures и не удостоверяет всю формулу 3-month ряда.
VXV constant3-month object подтверждается официальным title metadata;
полная формула во всех vintage и её неизменность остаются за этим scope.

Повторно проверен уже подписанный historical FAQ835 от 08.04.2014:
метод sqrt×100 в percent прямо относится к VVIX. Ссылка «same method»
не использована как самостоятельное прямое доказательство VIX units.
Новые ALFRED тела закрывают именно этот offline metadata gap.

## Историческая применимость и время публикации

Сохранённые HTML получены сейчас: их hash удостоверяет нынешнюю версию
официального retrospective metadata history, а не тело, полученное в 2014.
Описывать смешанную историю индекса/единицы в отчёте можно как текущую
официальную ретроспективную атрибуцию. Нельзя объявить, что этот HTML
публично существовал в каждом указанном historical interval.

Dated circular даёт историческое объявление/effective date внутри текста,
но HTTP receipt сегодня не доказывает first publication 22.09.2014.
Чтобы методический regime flag влиял на прогноз утренней даты,
понадобится отдельное доказательство публикации/доступности до того origin.
Такой flag здесь не вводится и назад не переносится.

Числовые snapshots допускаются лишь по собственному ALFRED day-level
as-of contract и exact vintage header, не по нынешнему HTML либо PDF.
Условный D+2 civil-day clock наследует прежнюю подписанную ALFRED
semantics NFCI; новое точное historical receipt время не заявлено.
Горизонт VIX 30d и VXV 3m не равен горизонту российской дневной RV.
Прямой прогноз RV через VIX², масштабирование и калибровка не строились.

## Результат и следующий gate

CHECK: python3 docs/plany/gibrid/source_alfred_vix_method/check_final.py
Проверены 4body hashes,3 полных официальных тела, retry lineage,
VIX/VXV Units labels и circular text. Сводка validation_final.json.
Это offline authentication gap, а не model/source-model admission.
First historical publication timestamps по-прежнему не доказаны.
Dense as-of coverage предложен в DENSE_PLAN.md, не запускался.
Source-model/predictor admission=false; RussianY/fit/scoring reads=0.
