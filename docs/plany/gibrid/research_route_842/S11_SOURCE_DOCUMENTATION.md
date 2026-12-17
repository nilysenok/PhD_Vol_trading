# S11: документационная разведка канала первоначального годового плана FOMC

Статус: DOCUMENTATION_EVIDENCE_ONLY / SOURCE_PENDING. Поручение — не более шести официальных исторических страниц, без корпуса, цен/RV/Y, fit, потерь, HP и карточки. Сначала использован существующий [паспорт S11](../g006/sources/S11.md), затем одним web.open прочитаны ровно шесть указанных в нём annual-plan release pages. Поиск, переходы по ссылкам, PDF, API, другие HTTP и сбор календарного ряда не выполнялись. 841 не изменён.

## Что непосредственно подтверждено

На каждой странице есть датированный пресс-релиз **предварительного** плана следующего года, перечень будущих двухдневных интервалов заседаний и январская встреча следующего за ним года. Это текст о намерении, доступность которого нужно датировать отдельно от будущего события. Документы позволяют рассматривать конкретный старый план как несовершенный известный predictor; они не устанавливают окончательный фактический календарь.

| ID | Год плана / первичная страница | Дата шапки и инструкция распространения, как прочитано | UTC / Москва для указанного часа инструкции |
|---|---|---|---|
| R1 | [План 2014](https://www.federalreserve.gov/newsevents/pressreleases/monetary20130405a.htm) | 05.04.2013; «For immediate release». Числового часа и его зоны нет | UNKNOWN; не подставлять ни 14:00 ET, ни полночь |
| R2 | [План 2015](https://www.federalreserve.gov/newsevents/pressreleases/monetary20140605b.htm) | 05.06.2014; «For release at 2:00 p.m. EDT» | 05.06.2014 18:00 UTC / 22:00 Europe/Moscow (UTC+4) |
| R3 | [План 2016](https://www.federalreserve.gov/newsevents/pressreleases/monetary20150511a.htm) | 11.05.2015; «For immediate release». Числового часа и его зоны нет | UNKNOWN; немедленный выпуск не является timestamp доставки |
| R4 | [План 2017](https://www.federalreserve.gov/newsevents/pressreleases/monetary20160628a.htm) | 28.06.2016; «For release at 2:00 p.m. EDT» | 28.06.2016 18:00 UTC / 21:00 Europe/Moscow (UTC+3) |
| R5 | [План 2018](https://www.federalreserve.gov/newsevents/pressreleases/monetary20170511b.htm) | 11.05.2017; «For release at 2:00 p.m. EDT» | 11.05.2017 18:00 UTC / 21:00 Europe/Moscow (UTC+3) |
| R6 | [План 2019](https://www.federalreserve.gov/newsevents/pressreleases/monetary20180525a.htm) | 25.05.2018; «For release at 12:00 p.m. EDT» | 25.05.2018 16:00 UTC / 19:00 Europe/Moscow (UTC+3) |

Переводы часов вычислены локальным Python datetime/zoneinfo: America/New_York → UTC → Europe/Moscow на каждой указанной дате. Это преобразование **написанной инструкции**, не доказательство момента первой публичной доставки. Фиксированный московский сдвиг неверен: в таблице он меняется. Date-only записи R1/R3 не получили придуманного часа или нового availability lag.

Важное разделение: час в шапке относится к выпуску **годового плана**, а не к будущему решению FOMC. Эти шесть документов сами по себе не назначают будущему statement час 14:00 ET. В старом S11 есть ссылка на отдельный документ о регламенте; в этот лимит он не открывался и заново не проверен. Без отдельно квалифицированного регламента future_event_time имеет только planned meeting interval/day, а не точный timestamp решения.

Детали, показывающие, почему нельзя заменить текст финальным календарём: [план 2015](https://www.federalreserve.gov/newsevents/pressreleases/monetary20140605b.htm) сразу содержит сентябрьскую пару среда–четверг; [план 2017](https://www.federalreserve.gov/newsevents/pressreleases/monetary20160628a.htm) содержит переход января в февраль; [план 2018](https://www.federalreserve.gov/newsevents/pressreleases/monetary20170511b.htm) содержит ноябрьскую пару среда–четверг. Это заявленные заранее интервалы, а не найденные нами поздние переносы. [План 2019](https://www.federalreserve.gov/newsevents/pressreleases/monetary20180525a.htm) в прочитанной копии обещает квартальные пресс-конференции; сохранять именно это as-announced содержание, не исправлять по известной поздней практике. Поздние изменения и фактические заседания здесь не открывались.

## Что могло быть известно к issue, и чего разведка не удостоверяет

Для каждого релиза раздельны: stated_publication_date; release_instruction_time (EDT либо UNKNOWN); planned_event_interval; тип события; версия/URL; available_from. Последнее поле пока **не присвоено**. Если отдельно принят документированный clock по заголовку или есть квалифицированное свидетельство доступности не позже issue, содержание этого конкретного плана могло входить в F_s последующих утр. В частности, опубликованный до начала планового года план способен нести долгий lead time; будущее число в нём не является измеренным будущим рыночным исходом. Но одно чтение текущей страницы не превращает условное утверждение в подписанный historical-ingestion/PIT допуск.

У текущих шести страниц Last Update совпадает с датой релиза. Это видимая metadata, не byte-exact proof исторической версии. В ответах web указано Crawled: today; точные HTTP status/headers, исходные bytes и historical capture отсутствуют. SHA тела или first-print time не придуманы. Современный site chrome также нельзя выдавать за исходные байты года релиза.

Канал **initial-plan-as-recorded** может быть правомерно слабее omniscient latest-plan: заранее выбрать конкретную квалифицированную версию годового анонса и сохранять её неизменной, даже если позже был перенос. Все её признаки остаются известными величинами; модель учит условный риск относительно объявленного намерения, включая возможную ненадёжность плана. Не требуется реконструировать все последующие исправления, чтобы использовать старый план как таковой. Однако тогда запрещены заявления «это последняя доступная редакция», «событие точно произойдёт» и «вне плана нет других заседаний». Выбор frozen initial version должен предшествовать признакам/поддержке/fit; это не выбор удобной версии после результатов.

Нужны отдельные квалификационные решения: (1) точный корпус и неизменные bytes/extraction/version IDs; (2) available_from либо явно названная условная dated-header семантика с её пределами; (3) заранее заданное получение/выбор версии и UNKNOWN при недоказанной известности; (4) календарные зоны и только реально объявленная точность future interval; (5) домен initial-plan и запрет трактовать отсутствие строки как отсутствие фактического события; (6) самостоятельный закон personal-session target и его measurement window из MATH_DISCUSSION. Нового numerical HP/lag/support и source grant здесь нет.

## Точный журнал запросов и цели

Client date разведки: 17.12.2026. Один вызов web.run/open с шестью элементами, порядок R1–R6. Во всех ref_id был полный URL из соответствующей ссылки таблицы выше; возвращённый canonical URL совпал с запросом. Все ответы — распарсенные официальные text/html страницы. Точное UTC время запроса и HTTP status инструмент не предоставил: UNKNOWN, не HTTP200 по предположению.

| Порядок | Операция и точный URL path на https://www.federalreserve.gov | Цель | Прочитанный диапазон основного документа |
|---|---|---|---|
| R1 | open `/newsevents/pressreleases/monetary20130405a.htm` | Перепроверить stated publication и будущий annual plan 2014 | Шапка, tentative intervals, conference wording, Last Update; web lines 6–24 |
| R2 | open `/newsevents/pressreleases/monetary20140605b.htm` | То же, plan 2015; не путать release-hour с event-hour | web lines 6–36 |
| R3 | open `/newsevents/pressreleases/monetary20150511a.htm` | То же, plan 2016; сохранить date-only час | web lines 6–34 |
| R4 | open `/newsevents/pressreleases/monetary20160628a.htm` | То же, plan 2017; сохранить cross-month interval | web lines 6–34 |
| R5 | open `/newsevents/pressreleases/monetary20170511b.htm` | То же, plan 2018; сохранить as-announced weekday | web lines 6–33 |
| R6 | open `/newsevents/pressreleases/monetary20180525a.htm` | То же, plan 2019; сохранить original conference wording | web lines 6–33 |

Лимит использован полностью: 6/6 новых официальных документов, 0 дополнительных web search/click/open/retrieval. Машиночитаемый календарь, полная таблица meeting dates, source-state API и collection manifest не создавались. Подтверждена документационная возможность старого initial-plan канала; не доказаны model benefit, календарная полнота, фактическое исполнение или source admission.
