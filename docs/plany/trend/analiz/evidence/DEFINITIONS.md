# Т-010: определения ДО расчёта

SOURCE-only, 131 S3/S4; MAIN03.01.2022–03.02.2026 и TRAIN05.01.2015–30.12.2021.
Только точные saved daily P/G_close/G_next/C/E/scale по17бумагам; Arrow-фильтр
периода до materialization. Нет RAW/новых моделей/отложенной/BCD/ROOTwrites.
TRAIN S3=FULL154.sources.D.dv; S4=G50A-a2+dv. MAIN=S3/S4.parquet A2.
Дополнение родителя: MAIN S4_128 — saved128 SOURCE A.dv (не переоценка).

1. Денежная единица — доля фиксированного капитала стратегии. Вкладбумаги
   g=G/17,c=C/17,n=(G−C)/17; портфель суммы17. Это savednet безRF. Отдельно
   oldcashbridge+RF и Sharpe — толькоиззакрытых RF snapshot, не смешиватьсnet.
   Никакого нового распределения капитала между S3 и S4.
2. Полнота: unique(date,ticker), конечные поля,17 точныхимён, сортировкадат;
   отсутствующая paper/date ячейка=структурная0 какWide, не нулеваякотировка.
   Явные missing-values в существующейстроке — ошибка. Матрицаpresence вCSV.
3. Время: год/квартал/месяц/weekday, все17 и каждыйticker. Суммыgross/fee/net,
   win-days, exposure, weightedentrymass. Временные таблицы описательные.
4. Режимы НЕ рыночные: собственная историяпортфеля. vol20=sampleSTD прошлых
   20net дней*sqrt252, shift1; low≤10%,mid≤20%,high>20% annual. trend63=
   sum прошлых63net, shift1, positive>0 иначеnonpositive. Недостатокистории=
   UNKNOWN. Фиксированныеграницы, не MAIN/TRAIN-fit. MAIN продолжает TRAIN
   rollinghistory; режимы и TRAIN тоже используюттолькоt−1. Дляjointтаблиц
   референс — режимфиксированнойS3, а не новый смешанныйпортфель.
5. Просадки: legacy additive cumulativeΣnet БЕЗ синтетическойнулевойточки.
   Последнийдень равного runningmaximum — peak. Episodeначинается приниже
   peak; первыйминимум — trough; первыйденьcum≥peak — recovery. Незакрытый
   episode заканчивается концомвыборки, recoveryUNKNOWN. Attributionpeak→
   trough=(peak,trough] stocknet sums; сумма точноравнаdrawdown. Всеepisodes
   вCSV; вreport10глубочайших. PortfolioDD не равен целевойmean-tickerDD.
6. Синхронно: оба net<0 (нольнеубыток), same innerdates; countsconditional,
   corr/cov, 17×17 crosscovariance и jointloss sessionstreaks. NoRF. Экспозиция
   sumabsP/17 — средняя дневная, не barmaximum; dailyactivecount не barcap.
7. Размер/комиссии: observed dailyexposure bins [0,.25,.5,.75,inf), lag1
   bins отдельно; stockriskcov(net_i,net_port)/var(net_port). E — взвешенная
   масса входов. Physicaltrades/ихwinrate/длительность UNKNOWN, dailyP/E не
   разделяетсделки/счета. Active-spells толькопомеченныйproxy, не сделки.
8. Лучшие5%дней: ceil(.05*T) всегофиксированногокалендаря, сортировкаnet↓,
   приравенстве date↑. Доля net и положительнойприбыли отдельно, возможны
   >100% net. Worst5% такжевCSV. Это ex-post, не режим/сигнал. Отдельный
   stress zerotopnet наисходномкалендаре — математическаячувствительность,
   не торговое правило; никаких утвержденийпро5%физическихсделок.
9. Устойчивость: TRAINvsMAIN, каждыйгод, leave-one-year/ticker, savednext
   (G_next−C), fee×2, zerotop5%net. Всё диагностическое, не новыйотбор/цель.
10. Выигрыш WR S4_131−128 по17: active=absP>0; win=(G−C)>0 наactive;
    primary=mean17(round(100*wins/active,1)), inactive0. Common/added/removed
    dates и2×2 profitlabels наcommon. Sequential: заменитьcommonlabels при
    OLDdenominator→removeold-only→addnew-only. Raw rates иrounded0.1stages
    отдельно; ихсуммывоспроизводят exactΔ иprimaryΔ, roundingresidualявный.
    Это наблюдаемаядневнаядекомпозиция, не восстановленная причинностьсделок.

Сверки: суммыstock/day/period; EPS толькоаудит1e−10, нецели/знаки.
Counts/date/sign/labels exact. Обязателенfuture-mutation test режимов.
Новые критерии успеха, бюджеты/параметры/рыночныеданные не вводятся.
