# Факты: пересмотры индексов MSCI, февраль 2015 — февраль 2022 (Z31, пакет М)

Дата проверки: 2026-12-09 (по часам Мака). Таблица: `MSCI_DATY.csv` (29 пересмотров).

## Как собрано
- Первичный источник — пресс-релизы MSCI «MSCI Equity Indexes <месяц год> Index Review» на msci.com (`https://www.msci.com/eqb/pressreleases/archive/MSCI_<Mon><YY>_QIRPR.pdf`; май 2018 — `..._SAIRPR.pdf`; ноябрь 2020 — `MSCI_Nov20_QIRPR.pdf`). Из каждого взяты: дата в шапке («<город> – <дата> – MSCI Inc. … announced today the results of …») и фраза «All changes will be implemented as of the close of <дата>».
- Текст PDF извлечён GET-запросом к публичному конвертеру `https://r.jina.ai/<адрес PDF на msci.com>` (адрес документа — только msci.com; Python и локальные конвертеры не запускались). Исходные PDF на msci.com открываются, но Read/WebFetch их не разбирают (поэтому конвертер). Это отступление от «чистого curl на страницу» — записываю явно.
- Вторая фиксация даты объявления — список «Quarterly Index Review» на msci.com в копии Internet Archive: `http://web.archive.org/web/20191112160917/https://www.msci.com/quarterly-index-review` (2015–2019) и `http://web.archive.org/web/20220519184228/https://www.msci.com/quarterly-index-review` (2020 – февраль 2022). Даты объявления в списке и в шапках релизов совпали во всех 29 случаях. Это та же организация, поэтому `podtv=1` держится на первичном источнике (пресс-релиз эмитента индекса), а не на «двух независимых».
- Запись дня вступления: изменения вступают на закрытии дня X — записан X («as of the close of X»).
- Тип: февраль и август — Quarterly Index Review (квартальный); май и ноябрь — Semi-Annual Index Review (полугодовой) — как названо в первом абзаце каждого релиза.

## Таблица (дата объявления → закрытие дня вступления)
| Пересмотр | Объявление | Вступление (закрытие) |
|---|---|---|
| 2015-02 кв | 2015-02-11 | 2015-02-27 |
| 2015-05 полуг | 2015-05-12 | 2015-05-29 |
| 2015-08 кв | 2015-08-13 | 2015-08-31 |
| 2015-11 полуг | 2015-11-12 | 2015-11-30 |
| 2016-02 кв | 2016-02-11 | 2016-02-29 |
| 2016-05 полуг | 2016-05-12 | 2016-05-31 |
| 2016-08 кв | 2016-08-11 | 2016-08-31 |
| 2016-11 полуг | 2016-11-14 | 2016-11-30 |
| 2017-02 кв | 2017-02-09 | 2017-02-28 |
| 2017-05 полуг | 2017-05-15 | 2017-05-31 |
| 2017-08 кв | 2017-08-10 | 2017-08-31 |
| 2017-11 полуг | 2017-11-13 | 2017-11-30 |
| 2018-02 кв | 2018-02-12 | 2018-02-28 |
| 2018-05 полуг | 2018-05-14 | 2018-05-31 |
| 2018-08 кв | 2018-08-13 | 2018-08-31 |
| 2018-11 полуг | 2018-11-13 | 2018-11-30 |
| 2019-02 кв | 2019-02-11 | 2019-02-28 |
| 2019-05 полуг | 2019-05-13 | 2019-05-28 |
| 2019-08 кв | 2019-08-07 | 2019-08-27 |
| 2019-11 полуг | 2019-11-07 | 2019-11-26 |
| 2020-02 кв | 2020-02-12 | 2020-02-28 |
| 2020-05 полуг | 2020-05-12 | 2020-05-29 |
| 2020-08 кв | 2020-08-12 | 2020-08-31 |
| 2020-11 полуг | 2020-11-10 | 2020-11-30 |
| 2021-02 кв | 2021-02-09 | 2021-02-26 |
| 2021-05 полуг | 2021-05-11 | 2021-05-27 |
| 2021-08 кв | 2021-08-11 | 2021-08-31 |
| 2021-11 полуг | 2021-11-11 | 2021-11-30 |
| 2022-02 кв | 2022-02-09 | 2022-02-28 |

Замечания к датам:
- Вступление не всегда в последний рабочий день месяца: в мае, августе и ноябре 2019 (28 мая, 27 августа, 26 ноября) и в мае 2021 (27 мая) оно раньше. Причина в релизах не названа. Что 31 мая/30 августа/29 ноября 2019 и 28 мая 2021 — рабочие дни, — мой расчёт по календарю, не источник. Поэтому «последний рабочий день» как правило использовать нельзя — только даты из релизов.
- Метаданные PDF («Published Time») у двух релизов расходятся с датой в тексте: ноябрь 2015 (метаданные 2015-11-13, текст и список на сайте 2015-11-12); февраль 2018 (метаданные 2018-02-09, текст и список 2018-02-12). Взята дата в тексте и в списке.
- Время суток публикации в релизах 2015–2022 не указано. В предобъявлении (2021-11-04, «MSCI November Semi-Annual Index Review Announcement Scheduled for November 11, 2021», `https://www.msci.com/documents/10199/0884d589-e735-c448-08b1-b64a4278159c`) сказано: «MSCI will post the list of additions to and deletions from the indexes … on its web site … shortly after 11:00 p.m. Central European Time (CET) on November 11, 2021». То есть «дата объявления» — дата по CET; 23:00 CET = 01:00 MSK следующих суток зимой и 00:00 MSK летом (CEST). Для 2015–2020 текст предобъявлений не открывался (только заголовки и даты в списке Press room, см. ниже); время суток за эти годы не подтверждено.

## Правило расписания: за какой срок публикуются даты
1. Найдено: предобъявление за 7 дней. На странице «Press room» MSCI (копии Internet Archive) перед каждым обзором стоит релиз «MSCI <месяц> … Index Review Announcement Scheduled for <дата>»: 2018-11-06 → 2018-11-13 (`http://web.archive.org/web/20190125085111/https://www.msci.com/press-room`); 2019-10-31 → 2019-11-07 (`http://web.archive.org/web/20191209150159/https://www.msci.com/press-room`); 2020-08-05 → 2020-08-12 (`http://web.archive.org/web/20200809180228/https://www.msci.com/press-room`); 2021-11-04 → 2021-11-11 (`http://web.archive.org/web/20211130172858/https://www.msci.com/press-room`). Те же 7 дней — в текущей практике: «MSCI November Index Review Announcement Scheduled for November 11, 2026», выпущено 2026-11-04, также называет дату вступления «as of the close of November 30, 2026» (`https://www.msci.com/downloads/documents/press-releases/media-room/MSCI_Nov_2026_IR_Pre-Ann_PR_Doc.pdf`). Предобъявления есть не для всех 29 пересмотров (проверены 4 из 29 снимков страницы, остальные — не проверялись): полнота не подтверждена.
2. Методология (MSCI Global Investable Market Indexes Methodology, март 2022, раздел 3.4 «Announcement Policy», `https://www.msci.com/eqb/methodology/meth_docs/MSCI_GIMIMethodology_Mar2022.pdf`): «The results of the SAIRs are announced at least two weeks in advance of their effective implementation dates as of the close of the last business day of May and November.» и «The results of the QIRs are announced at least two weeks in advance of their effective implementation dates as of the close of the last business day of February and August.» Фактический лаг объявление → закрытие вступления по таблице выше (счёт вручную по датам из релизов) — от 15 календарных дней (2019-05-13 → 2019-05-28) до 21 (2017-08-10 → 2017-08-31); то есть не меньше двух недель, как в методологии.
3. Не найдено: правило «даты будущих пересмотров публикуются за N месяцев вперёд» (годовой календарь). Искал: страница msci.com/index-review-announcement-dates (на живом сайте — 404), страницы «Index review», «Quarterly index review», «Index announcements» (копии 2019–2022), методология GIMI (поиск по «calendar», «in advance», «announcement dates») — календаря на будущее нет. Адреса `msci.com/index-review-dates`, `/index-announcement-calendar`, `/index-calendar`, `/index-review-calendar` в Internet Archive не сохранены. Вывод: известно только то, что дата вступления привязана к последнему рабочему дню месяца (с отклонениями выше), а дата объявления публикуется предобъявлением за 7 дней. Заранее на год вперёд — не подтверждено документацией. Историческая справка (не в окне 2015–2022): в 2007 году MSCI публиковал пары дат за 2–3 месяца («July 31, 2007 — MSCI Barra August and November Index Review Announcements are Scheduled for August 16 and November 5, 2007», заголовок в списке страницы QIR).

## Исключение России из индексов MSCI, 2022
- Объявление: 2022-03-02, пресс-релиз «MSCI to Reclassify the MSCI Russia Indexes from Emerging Markets to Standalone Markets Status» (`https://www.msci.com/eqb/pressreleases/archive/PR_Russia_Classification.pdf`; датировка «New York – March 02, 2022»; метаданные PDF — 2022-03-02 21:26 GMT). Цитата: «The reclassification decision will be implemented in one step across all MSCI Indexes, including standard, custom and derived indexes, at a price that is effectively zero and as of the close of March 9, 2022.»
- Вступление: закрытие 2022-03-09, цена «effectively zero» (в одну стадию).
- Консультация: «On February 28, 2022, MSCI launched a consultation with international institutional investors on the accessibility and investability of the Russian equity market.» Отдельный релиз о запуске консультации не искался и не найден.
- Вторая независимая публикация (Рейтер и др.) не открылась (Reuters недоступен в этом инструменте; поиск DuckDuckGo потребовал капчу — не обходил). Дата подтверждена одним первичным источником (сам релиз MSCI).
- Не проверено: последующие корректировки (например, ex Russia индексы и удаление ГДР) — отдельных документов после 2022-03-09 не искал.

## Попутно: российские бумаги в отдельных пересмотрах
Только то, что упомянуто в тексте релиза (в релизах названы лишь три крупнейших добавления в индекс; полных списков по России в PDF нет):
- 2016-05 (объявлено 2016-05-12): среди трёх крупнейших добавлений в MSCI Emerging Markets Index — Phosagro GDR (Russia).
- 2016-11 (2016-11-14): среди трёх крупнейших добавлений в MSCI ACWI Islamic Index — Novatek GDR (Russia).
- 2017-05 (2017-05-15): среди трёх крупнейших добавлений в MSCI EM — Novolipetsk Steel (Russia).
- 2017-11 (2017-11-13): среди трёх крупнейших добавлений в MSCI EM — Polyus (Russia).
- 2020-08 (2020-08-12): среди трёх крупнейших добавлений в MSCI EM — Yandex A (Russia).
- В остальных 24 релизах слово «Russia» отсутствует (проверено поиском по тексту всех 29 релизов; нулевое совпадение не означает отсутствия изменений по российским бумагам — списки изменений составов в PDF не приведены).

## Что не найдено / не подтверждено
- Годовой календарь будущих дат пересмотров (за сколько месяцев) — не подтверждено документацией.
- Время суток публикации итогов в 2015–2020 — не найдено (для 2021 и 2026 — «shortly after 11:00 p.m. CET»).
- Причина досрочного вступления в мае/августе/ноябре 2019 и мае 2021 — не найдена.
- Предобъявления для всех 29 пересмотров — проверены 4 снимка Press room; полная сверка не делалась.
- Независимый второй источник даты исключения России — не открылся.
- Страница msci.com/index-review-announcement-dates — на живом сайте 404; msci.com/indexes/index-resources/market-classification отдаёт защитную проверку (не обходил).

## Служебное
- Сеть: curl GET (msci.com, archive.org, r.jina.ai как конвертер текста PDF); WebFetch для страницы Media Room. Сведения о проекте и владельце в запросы не включались.
- Скачанные страницы и тексты — в каталоге сессии (scratchpad), в проект не копировались.
