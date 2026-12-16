# Метод и версии источника

Первоисточник индексов Cboe, распространитель исторических day-level версий
ALFRED FRB St.Louis. Это implied volatility SPX options, не российская RV,
не CFE futures settlement и не VVIX volatility-of-volatility.

ALFRED series metadata: VIXCLS Daily Close, NSA. История поля Units
Percent по 16.04.2014, Index с 17.04.2014. VXVCLS Daily Close, NSA, Index,
metadata Release Dates с 17.04.2014. Это label/version metadata; смена
слова сама не доказывает масштабирование. VIX измеряет 30-day риск,
VXV constant 3-month, как подтверждает Cboe filing 2007. Точная историческая
формула 3-month во все годы здесь не считается полностью проверенной.

[Cboe IC14-075](https://cdn.cboe.com/resources/regulation/circulars/general/IC-CBOE-2014-075.pdf)
от 22.09.2014 объявляет включение SPX Weeklys в spot VIX с 06.10.2014.
Это изменение набора опционов, отдельное от апрельского ALFRED Units label.
Его нельзя переносить назад либо считать той же схемой futures settlement.
[Cboe filing SR-CBOE-2007-82](https://www.sec.gov/files/rules/sro/cboe/2007/34-56632.pdf)
описывает VXV как constant 3-month implied volatility, взвешенную из
опционов со сроками по обе стороны трёхмесячной границы. Не daily future.

[ALFRED VIXCLS metadata](https://alfred.stlouisfed.org/series?seid=VIXCLS)
и [VXVCLS metadata](https://alfred.stlouisfed.org/series?seid=VXVCLS)
показывают release-date начало 22.11.2010 и 17.04.2014 соответственно.
Это не утверждение, что любые requested vintage до этих дат дадут пустоту.
Пилот непосредственно обнаружил current-header fallback до первой VXV
metadata даты; поэтому exact-header gate обязателен при каждом ответе.
Первые доступные observation dates индекса и oldest vintage разные вещи.

[Официальный ALFRED download contract](https://alfred.stlouisfed.org/help/downloaddata)
определяет vintage как состояние информации на исторический день.
Доверие этой semantics условно; observation date не даёт receipt clock.
При неизвестном часовом поясе vintage консервативный конец civil date D
ограничен D+1T12UTC, исходя из UTC−12…UTC+14. Moscow origin>=D+2 имеет
строго более раннюю локальную дату этой границы. Это математический bound
при доверии day-label, не измеренная задержка ingestion и не first release.

Никакой backfill прошлых revisions в ранние origin, zero/missing не путать.
Для будущего narrow state только фактически подтверждённая last snapshot,
с observation age и vintage age. Ежедневная доставка на весь период здесь
не доказана двумя окнами. VIX/VXV ratio или term-structure signal не строится:
сначала понадобятся независимые синхронные as-of версии и source review.
Source-model и predictor admission false независимо от pilot PASS.
