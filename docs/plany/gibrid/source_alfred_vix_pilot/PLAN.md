# Ограниченный ALFRED VIXCLS/VXVCLS pilot

Dupcheck: старый К 26/29/32 VIXCLS выгружен текущим FRED fredgraph.csv
без vintage_date; это не admitted PIT daily source. S14 относится к CFE
futures, S24/VVIX — иной индекс, source_pit_vxv — редкие captures pending.
В проверенных source passports/MECHANISMS отдельный admitted ALFRED daily
VIX/VXV не найден. Новый рычаг — дневная as-of версия, не новое имя VIX.

До CSV запросов официальная ALFRED metadata указывает: VIXCLS Release
Dates с 22.11.2010; VXVCLS с 17.04.2014. Для VIX единицы метки Percent
до 16.04.2014 и Index с 17.04.2014; это ещё не доказательство рескалирования.

Пилот: две фиксированные группы as-of дат 16/17/18.04.2014 и
03/04/05.01.2018 ×single-series VIXCLS/VXVCLS = максимум 12 запросов.
Окно наблюдений каждого запроса [vintage−21days,vintage] <=62 дней.
2014 группа проверяет конкретную первую metadata границу VXV и unit label;
2018 — обычные последовательные обновления. Даты не выбраны по метрикам.

Две concurrent, timeout30s, <=8000 байт/ответ и<=100000 байт совокупно.
Точные single-series headers/vintage/date bounds обязательны. Бюджет
включает ошибочные ответы. Ни paired, ни автоматических retry. На ошибке
стоп после текущей пары, сохранить статус/body/hash/metadata для разбора.
Pre-first VXV16.04 может быть header-only/empty; это ожидаемая гипотеза,
но HTTP отказ требует отдельной диагностики до следующей пары.
Set-Cookie не выводить, в publication-safe metadata не включать; оригинальные
headers локально сохраняются отдельно. Current history не запрашивается.

Проверить даты/дубликаты/finite/positive/NA/old-row revisions/new rows,
фактический age и vintage label. Доверять только ALFRED historical-day
semantics; Moscow earliest_origin=D+2 — условная conservative civil-day
bound, не точное историческое время ingestion. Никакой daily delivery
просто из observation date; никаких VXV/VIX slopes до синхронизации.
Source-model/predictor admission по умолчанию false, model/Russian Y/fit
и scoring не читаются. Расширение вне 12 запросов не разрешено этим планом.
