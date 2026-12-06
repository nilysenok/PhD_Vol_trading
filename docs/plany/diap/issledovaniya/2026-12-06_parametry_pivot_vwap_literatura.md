# Параметры «из литературы» для Pivot Points (S5) и VWAP (S6) — внутридневная постановка

Статус: справка исследователя, 06.12.2026 (время по `date` Мака, ~15:48–16:05 MSK). Лист Ц0и (`docs/plany/diap/zadaniya/C0i_literatura.md`). Данных проекта не читал, код не писал. Все обращения к сети — GET без ключей и без регистрации. Величины — в процентах. Дата обращения у всех строк — 06.12.2026.

## 0. Отступления и ограничения (до выводов)

1. Полные тексты PDF (Osler 2000, Faber 2007, Zarattini & Aziz 2023, Zarattini–Barbon–Aziz 2024) не прочитаны: в среде нет извлекателя текста из PDF, а SSRN отдаёт 403. Вместо них — аннотации, взятые у издателя через Crossref API (`api.crossref.org/works/<DOI>`), IDEAS/RePEc и страницу FRBNY. Параметры правил Zarattini & Aziz (время входа, выхода, комиссия на акцию) — **не подтверждено документацией**: в аннотации их нет.
2. Книги (Person 2007; Shannon 2023; Wilder 1978; Kaufman; Murphy) не открывались: только библиографическое подтверждение существования (Open Library) и пересказ на страницах StockCharts/Wikipedia. Всё, что от них, помечено «вторичный пересказ».
3. Поисковики блокируют скрипты (DuckDuckGo — капча), Google Books — квота. Поиск шёл по Crossref, OpenAlex, IDEAS, прямым URL. Русскоязычные источники (диссертации, РИНЦ, статьи) отдельно не искались; по OpenAlex русскоязычных работ по Pivot/VWAP на акциях МосБиржи не найдено.
4. Faber (2007) использует не 200-дневную, а **10-месячную** простую среднюю (месячные данные); автор сам называет её ближайшим аналогом 200-дневной (см. G1). Уточнение к формулировке листа.
5. Источники 2026 года (Delgado, Zenodo, SSRN 6454659) — рабочие материалы без рецензии; «со слов автора, не проверено».
6. Страницы StockCharts и TradingView — вендорные учебные материалы (вторичные). Ни один из Pivot-источников в таблице не даёт стопов и целей в долях ATR для уровней Pivot — см. раздел 3.

## 1. Таблица «параметр — значение — источник — цитата — уверенность»

Уверенность: «первоисточник» = рецензируемая статья или оригинальная работа авторов (тип указан); «вторичный пересказ» = учебник/вендор/энциклопедия/пересказ.

### 1.1 Pivot Points (S5)

| № | Параметр | Значение из литературы | Источник (URL; обращение 06.12.2026) | Цитата / страница | Уверенность |
|---|---|---|---|---|---|
| P1 | Опорный уровень P | P = (H + L + C)/3 предыдущего периода | StockCharts ChartSchool «Pivot Points», https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/pivot-points | «Pivot Point (P) = (High + Low + Close)/3»; «Pivot Points use the prior period's high, low, and close to estimate future support and resistance levels.» | вторичный пересказ (вендор) |
| P2 | S1 / R1 (классика) | S1 = 2P − H; R1 = 2P − L | там же; то же у TradingView https://www.tradingview.com/support/solutions/43000521824-pivot-points-standard/ | «Support 1 (S1) = (P x 2) - High»; «Resistance 1 (R1) = (P x 2) - Low» | вторичный пересказ; два независимых вендора совпали |
| P3 | S2 / R2 (классика) | S2 = P − (H − L); R2 = P + (H − L) | StockCharts (https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/pivot-points); TradingView (https://www.tradingview.com/support/solutions/43000521824-pivot-points-standard/) | «Support 2 (S2) = P - (High - Low)»; «Resistance 2 (R2) = P + (High - Low)» | вторичный пересказ |
| P4 | S3 / R3 «Traditional» | R3 = 2P + (H − 2L); S3 = 2P − (2H − L) | TradingView, https://www.tradingview.com/support/solutions/43000521824-pivot-points-standard/ | «R3 = P * 2 + (prevHigh - 2 * prevLow)»; «S3 = P * 2 - (2 * prevHigh - prevLow)» (на странице StockCharts для Standard S3/R3 нет) | вторичный пересказ |
| P5 | Фибоначчи | P та же; R1/S1 = P ± 0,382·(H−L); R2/S2 = P ± 0,618·(H−L); R3/S3 = P ± 1,0·(H−L) | StockCharts (https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/pivot-points); TradingView (https://www.tradingview.com/support/solutions/43000521824-pivot-points-standard/) | «R1 and S1 are based on 38.2%, R2 and S2 are based on 61.8%, and R3 and S3 are based on 100%.» | вторичный пересказ |
| P6 | Вуди (Woodie) | P = (H + L + 2·Open текущего периода)/4; R1 = 2P − L; S1 = 2P − H; R2 = P + (H−L); S2 = P − (H−L) | TradingView (https://www.tradingview.com/support/solutions/43000521824-pivot-points-standard/) | «P = (prevHigh + prevLow + 2 * currOpen) / 4» | вторичный пересказ (одна вендорная страница; первоисточник не найден). Замечание: берёт цену открытия **текущего** периода — известна на открытии, при исполнении на следующем баре заглядывания нет, но P меняется ежедневно после открытия |
| P7 | Камарилья | R1/S1 = C ± 1,1·(H−L)/12; R2/S2 = C ± 1,1·(H−L)/6; R3/S3 = C ± 1,1·(H−L)/4; R4/S4 = C ± 1,1·(H−L)/2 | TradingView (https://www.tradingview.com/support/solutions/43000521824-pivot-points-standard/) | «R1 = prevClose + 1.1 * (prevHigh - prevLow) / 12» … «R4 = prevClose + 1.1 * (prevHigh - prevLow) / 2» | вторичный пересказ (первоисточник — не найден) |
| P8 | ДеМарк (DeMark) | X = H + 2L + C, если C < O; X = 2H + L + C, если C > O; X = H + L + 2C, если C = O; P = X/4; S1 = X/2 − H; R1 = X/2 − L; уровней S2/R2 нет | StockCharts (https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/pivot-points) | «If Close < Open, then X = High + (2 x Low) + Close» … «Support 1 (S1) = X/2 - High» | вторичный пересказ |
| P9 | Период расчёта для внутридневных баров | Бары 1–15 мин: H, L, C **предыдущего дня**; бары 30–120 мин: H, L, C **предыдущей недели**; дневные бары: предыдущего месяца; уровни после расчёта не меняются до конца периода | StockCharts (https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/pivot-points) | «Pivot Points for 1-, 5-, 10-, and 15-minute charts use the prior day's high, low, and close.» / «Pivot Points for 30-, 60-, and 120-minute charts use the prior week's high, low, and close.» / «Once Pivot Points are set, they do not change and remain in play throughout the day.» | вторичный пересказ. Важно для S5: для часовых баров вендор берёт **неделю**, не день |
| P10 | Правило отскока от S/R | Покупка у поддержки после «теста и отскока»; продажа у сопротивления после «неудачи пробить»; подтверждение — бычий/медвежий паттерн свечей или сигнал индикатора (RSI, MACD). Число баров подтверждения и закрытие бара как условие — не названы | StockCharts (https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/pivot-points) | «If prices decline to support and then firm, traders can look for a successful test and bounce off support. It often helps to look for a bullish chart pattern or indicator signal to confirm an upturn from support.» | вторичный пересказ; численных параметров нет |
| P11 | Роль S2/R2 и пробой | Пробой S2/R2 вендор трактует как силу/слабость и одновременно как перекупленность/перепроданность с возможным откатом | StockCharts (https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/pivot-points) | «A move above the second resistance level would show strength but also indicate an overbought situation that could lead to a pullback.» | вторичный пересказ; правила пробоя с числами не даны |
| P12 | Позиция относительно P | Выше P — бычье, ниже P — медвежье настроение следующего периода | Wikipedia «Pivot point (technical analysis)», https://en.wikipedia.org/wiki/Pivot_point_(technical_analysis) (ссылается на Person 2007, Achelis 2006) | «If the market in the following period trades above the pivot point it is usually evaluated as a bullish sentiment, whereas trading below the pivot point is seen as bearish.» | вторичный пересказ (энциклопедия; страница в книгах не указана — в статье стоит пометка «pageneeded») |
| P13 | Как используются S/R: цели, а не входы | S/R «могут быть точками выхода, редко — сигналами входа»; при пробое P первый уровень сопротивления — «хорошая цель» | Wikipedia (https://en.wikipedia.org/wiki/Pivot_point_(technical_analysis)) | «The support and resistance levels calculated from the pivot point and the previous market width may be used as exit points of trades, but are rarely used as entry signals.» | вторичный пересказ; в тексте Wikipedia — без сноски на страницу. Первоисточник Person 2007 (ISBN 978-0-471-98022-3) подтверждён библиографически (https://openlibrary.org/books/OL7632143M), содержание не читал |
| P14 | Эмпирика: предсказывают ли опубликованные уровни S/R развороты внутри дня | Да, предсказательная сила есть, но различается по валютам и по фирмам-источникам уровней (валюта, 6 фирм, внутридневные данные) | Osler (2000), FRBNY Economic Policy Review 6(2), июль 2000, https://www.newyorkfed.org/research/epr/00v06n2/0007osle.html | «The author offers strong evidence that the levels help to predict intraday trend interruptions. However, the levels' predictive power is found to vary across the exchange rates and firms examined.» | первоисточник (публикация ФРБ Нью-Йорка); доходность после издержек в аннотации не оценена — **не подтверждено документацией** (полный текст не прочитан) |
| P15 | Эмпирика: прибыльность Pivot по правилам «как в учебниках» | Три валютные пары: «нет подтверждения» традиционному применению; прибыльно «наоборот» (инверсия) на двух парах из трёх | Johnsson & Frykmer (2019), дипломная работа, Lund University, http://lup.lub.lu.se/student-papers/record/8979805 | «we find no support for the hypothesis that pivot points reveal useful information in their traditional way about intraday price patterns in the FX market. Instead, our findings show that the technique can be profitable if it is implemented inversely for two of the pairs.» | студенческая работа (не рецензируемая); комиссии/спреды в аннотации не указаны |
| P16 | Эмпирика: автоматическая торговля по Pivot | Часовые бары (валюта), параметры оптимизировались понедельно; по прибыльности PIVOT — второй из трёх систем (MACD > PIVOT > SMA) | Vezeris & Schinas (2018), Int. J. of Trade, Economics and Finance 9(4), https://doi.org/10.18178/ijtef.2018.9.4.609 | «In terms of profitability, the adaptive MACD trading system was the most effective one, followed by PIVOT trading system and the SMA was ranked as the least profitable trading system.» | первоисточник (журнал); результат получен подбором параметров на тех же данных — подгонка; издержки в аннотации не указаны |
| P17 | Почему S/R могут работать (механизм) | Тейк-профит-заявки кластеризуются у круглых чисел (объясняет развороты у уровней); стоп-лоссы — сразу за ними (объясняет быстрое движение после пробоя) | Osler (2003), J. of Finance 58(5), https://doi.org/10.1111/1540-6261.00588 | «Take-profit orders cluster particularly strongly at round numbers, which could explain the first prediction. Stop-loss orders cluster strongly just beyond round numbers, which could explain the second prediction.» | первоисточник (рецензируемая статья; валюта) |
| P18 | Почему S/R могут работать (механизм, лимитная книга) | Уровни поддержки/сопротивления совпадают с пиками глубины лимитной книги | Kavajecz & Odders-White (2004), Review of Financial Studies 17(4), 1043–1071, https://ideas.repec.org/a/oup/rfinst/v17y2004i4p1043-1071.html | «We demonstrate that support and resistance levels coincide with peaks in depth on the limit order book» | первоисточник (рецензируемая статья); рынок и период в аннотации не названы |

### 1.2 VWAP и ATR (S6) и общие параметры

| № | Параметр | Значение из литературы | Источник (URL; обращение 06.12.2026) | Цитата / страница | Уверенность |
|---|---|---|---|---|---|
| V1 | Формула VWAP | VWAP = накопленная сумма (объём × типичная цена) / накопленный объём; типичная цена = (H+L+C)/3; первое значение за день равно типичной цене | StockCharts «Volume-Weighted Average Price (VWAP)», https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/volume-weighted-average-price-vwap | «Cumulative(Volume x Typical Price)/Cumulative(Volume)»; «The first VWAP value is always the typical price» | вторичный пересказ (вендор). TradingView — источник по умолчанию hlc3, второй вариант hl2 (https://www.tradingview.com/support/solutions/43000502018-volume-weighted-average-price-vwap/): «By default, the source is hlc3, but hl2 is another common option.» |
| V2 | Сброс (якорь) дневного VWAP | Каждую торговую сессию с первой сделки дня до закрытия | StockCharts (https://www.tradingview.com/support/solutions/43000502018-volume-weighted-average-price-vwap/ (для StockCharts — https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/volume-weighted-average-price-vwap)) | «The VWAP overlay is calculated using intraday data from a single market day, starting when trading opens and ending when it closes.» | вторичный пересказ |
| V3 | Недельный / месячный / якорный VWAP | Варианты периода сброса: сессия, неделя, месяц, квартал, год, события (отчётность, дивиденды, сплиты). Якорный VWAP — от выбранного бара (значимый максимум/минимум, отчётность, гэп) до последнего | TradingView (https://www.tradingview.com/support/solutions/43000502018-volume-weighted-average-price-vwap/ (для StockCharts — https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/volume-weighted-average-price-vwap)); StockCharts «Anchored VWAP», https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/anchored-vwap | TV: «Possible values: Session, Week, Month, Quarter, Year, Decade, Century, Earnings (reset on earnings), Dividends (reset on dividends), Splits (reset on splits).» SC: «This can be a significant high or low, an earnings announcement, a gap, or any point of interest.» | вторичный пересказ. Книга Brian Shannon «Maximum Trading Gains with Anchored VWAP» (Alphatrends, 2023) подтверждена только библиографически (Open Library, https://openlibrary.org/search.json?q=maximum+trading+gains+with+anchored+VWAP); правила Шеннона из книги **не подтверждены** — не читал |
| V4 | Полосы отклонения от VWAP | Полосы = стандартное отклонение, умноженное на три настраиваемых множителя (#1–3); в процентном режиме множитель 1 = 1 %. Значения множителей по умолчанию в документации **не указаны** | TradingView (https://www.tradingview.com/support/solutions/43000502018-volume-weighted-average-price-vwap/ (для StockCharts — https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/volume-weighted-average-price-vwap)) | «If selected, the indicator will calculate the Standard Deviations of the all VWAP values since the last anchor. The Standard Deviation bands will be multiplied by the corresponding values before being plotted on the chart.» | вторичный пересказ. Замечание: это СКО ряда значений VWAP с якоря, а не СКО цены относительно VWAP |
| V5 | Множители ATR для полос (1, 2, 3) | Каналы на 1, 2 и 3 ATR от скользящей средней (канал Кельтнера); стандартный канал — 2,0 ATR(10) вокруг EMA(20) | StockCharts «Keltner Channels», https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/keltner-channels | «three Keltner Channels set at 1, 2, and 3 ATRs away from the central moving average»; «(20,2.0,10)» — EMA 20, множитель 2,0, ATR 10 | вторичный пересказ (вендор, ссылка на Kerry Lovvorn и Linda Raschke) |
| V6 | ATR Уайлдера | ATR(14); первый ATR — среднее первых 14 TR; далее ATR = (ATR_пред × 13 + TR)/14 | StockCharts «ATR», https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/average-true-range-atr-and-average-true-range-percent-atrp | «Typically, the Average True Range (ATR) is based on 14 periods»; «Current ATR = [(Prior ATR x 13) + Current TR] / 14»; «Wilder features ATR in his 1978 book» | вторичный пересказ; первоисточник Wilder (1978) «New Concepts in Technical Trading Systems» — не открывал. На той же странице: «In his work, Wilder often used an 8-period ATR.» |
| V7 | Стоп в ATR: Chandelier Exit | Трейлинг-стоп = максимум 22 дней − 3 × ATR(22) (для длинной позиции) | StockCharts «Chandelier Exit», https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/chandelier-exit | «Chandelier Exit (long) = 22-day High - ATR(22) x 3» | вторичный пересказ (автор — Charles Le Beau, по Elder) |
| V8 | Стоп в ATR: ATR Trailing Stops | ATR(21), множитель 3 по умолчанию; допустимы 2×, 3× и выше | StockCharts «ATR Trailing Stops», https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/atr-trailing-stops | «By default, the ATR Trailing Stops are calculated using a 21-period ATR.»; «By default, the multiplier is set to 3.» | вторичный пересказ |
| V9 | Цель в ATR | Указано только «кратное ATR выше цены входа»; число не названо | StockCharts «ATR Bands», https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/atr-bands | «take-profit levels can be set using a multiple of the ATR above the entry price to align profit targets with market volatility» | вторичный пересказ; численное значение цели в ATR — **не подтверждено документацией** |
| V10 | Правило VWAP «следовать» (тренд) | Длинная позиция, когда цена выше VWAP, короткая — ниже; QQQ и TQQQ, 02.01.2018–28.09.2023; после комиссий QQQ: +671 % за период, макс. просадка 9,4 %, Шарп 2,1; buy-and-hold QQQ: +126 %, просадка 37 %, Шарп 0,7 | Zarattini & Aziz (2023), SSRN, https://doi.org/10.2139/ssrn.4631351 (текст аннотации — https://api.crossref.org/works/10.2139/ssrn.4631351; SSRN-страница отдаёт 403) | «initiates long positions when price is above the VWAP and short positions when it falls below the VWAP»; «net of commissions»; «Although we do not regard it as a fully developed trading system» | первоисточник (рабочая работа, не рецензируемая); частота баров, время выхода, комиссия на акцию, плечо — **не подтверждено документацией** (PDF не прочитан); ETF США, не акции МосБиржи |
| V11 | Правила стопов у внутридневного моментума | Динамические трейлинг-стопы; учтены комиссии и проскальзывание; SPY, 2007 – начало 2024: +1985 % (после издержек), 19,6 % годовых, Шарп 1,33 | Zarattini, Barbon, Aziz (2024) «Beat the Market…», SSRN, https://doi.org/10.2139/ssrn.4824172 | «we introduce the use of dynamic trailing stops to mitigate downside risks»; «we also assess the impact of commissions and slippage on the overall profitability of the strategy» | первоисточник (рабочая работа); числовые параметры стопа — не подтверждено (PDF не прочитан) |
| V12 | Устойчивость VWAP/моментум-правила после публикации | Независимое воспроизведение (1-минутный SPY, 2000 – авг. 2026): исходный результат воспроизведён (1989 %, Шарп 1,317), но с 02.09.2025 по 14.08.2026 — −8,1 %, Шарп −0,461 | Delgado (2026), SSRN, https://doi.org/10.2139/ssrn.7323419 | «the original result is reproduced almost exactly: 1,989% total return and a Sharpe Ratio of 1.317»; «returns -8.1% with Sharpe -0.461» | рабочая работа 2026, без рецензии; со слов автора, не проверено; уточняет: VWAP по типичной цене и подтверждение VWAP при входе — часть эталонного кода авторов |
| V13 | Фильтр «акции в игре» (объём) | Торговать только акции с аномально высокой активностью в день (новости); топ-20 «Stocks in Play»: +1600 % чистыми, Шарп 2,81 (США, 7000+ акций, 2016–2023, ORB 5 минут). Порог относительного объёма (например, к 14/20-дневному среднему) — **не подтверждено документацией** | Zarattini, Barbon, Aziz (2024), SSRN, https://doi.org/10.2139/ssrn.4729284 | «Our results showed a significant benefit in limiting day trading only to those Stocks in Play (even after considering transaction costs).» | первоисточник (рабочая работа); определение порога в аннотации нет, PDF не прочитан |
| V14 | Фильтр долгого тренда | Модель тайминга по 10-месячной простой скользящей средней (≈ 200-дневной); параметр не подгонялся: «broad parameter stability across many different moving average lengths» | Faber (2007), J. of Wealth Management, https://doi.org/10.3905/jwm.2007.674809 (аннотация); FAQ автора https://mebfaber.com/timing-model/ | «A moving-average timing model is tested in-sample on the United States equity market and out-of-sample on more than twenty additional domestic and foreign markets.» FAQ: «it also corresponds closest to the 200 day moving average» | первоисточник по статье (аннотация); формулировка «выше/ниже средней» в извлечённых текстах (аннотация, FAQ) дословно не подтверждена — только «moving-average timing model» и соответствие 200-дневной; месячные, не внутридневные данные |
| V15 | Направление и часы: внутридневный моментум | Доходность за первые полчаса (от закрытия предыдущего дня) предсказывает доходность последних 30 минут; сильнее в волатильные дни, дни с большим объёмом, в рецессии и в дни макроновостей; S&P 500 ETF, 1993–2013, плюс 10 других ETF | Gao, Han, Li, Zhou (2018), J. of Financial Economics 129(2), 394–414, https://ideas.repec.org/a/eee/jfinec/v129y2018i2p394-414.html | «the first half-hour return on the market as measured from the previous day's market close predicts the last half-hour return» | первоисточник (рецензируемая статья); индекс/ETF, не отдельные акции |
| V16 | Направление и часы: внутридневная закономерность по бумагам | Продолжение доходности на получасовых интервалах, кратных торговому дню (не менее 40 дней); краткосрочный разворот — из-за временных дисбалансов ликвидности короче часа и отскока bid-ask | Heston, Korajczyk, Sadka (2010), J. of Finance 65(4), 1369–1407, https://doi.org/10.1111/j.1540-6261.2010.01573.x | «return continuation at half-hour intervals that are exact multiples of a trading day»; «short-term return reversal is driven by temporary liquidity imbalances lasting less than an hour and bid-ask bounce» | первоисточник (рецензируемая статья); США, текст аннотации через Crossref |
| V17 | VWAP как эталон исполнения и издержки | VWAP за день — менее смещённая мера издержек, чем одиночная цена; средние полные издержки на NYSE (комиссия + рыночное воздействие) 0,23 %, из них комиссия 0,18 %, воздействие 0,05 % (стороны не уточнены в аннотации; выборка >14 000 сделок, 1988) | Berkowitz, Logue, Noser (1988), J. of Finance 43(1), 97–112, https://doi.org/10.1111/j.1540-6261.1988.tb02591.x | «The measure is the volume-weighted average price over the trading day.»; «total transaction costs, commission plus market impact costs, average twenty-three basis points of principal value» | первоисточник (рецензируемая статья); цифры 1988 года, к МосБирже 2022+ не переносятся |

### 1.3 Россия (МосБиржа)

| № | Параметр | Значение из литературы | Источник (URL; обращение 06.12.2026) | Цитата / страница | Уверенность |
|---|---|---|---|---|---|
| R1 | Эффективность МосБиржи | Эффективность низкая в большинстве месяцев 2012–2021 (18 акций); авторы называют это сигналом возможности прибыльных стратегий «net of transaction costs»; конкретные правила Pivot/VWAP не проверялись | Efficiency of the Moscow Stock Exchange before 2022, Entropy 24(9), 2022, https://doi.org/10.3390/e24091184 | «The inefficiency of the Moscow Stock Exchange that we have detected is a signal of the possibility of devising profitable strategies, net of transaction costs.» | первоисточник (рецензируемая статья); не торговая проверка |
| R2 | Технические правила и издержки (23 развитых, 18 развивающихся рынков, 6406 правил) | Предсказуемость падает со временем, очень чувствительна к умеренным издержкам; вне выборки лучшие правила не сохраняются | The predictive ability of technical trading rules…, Financial Markets and Portfolio Management, 2023, https://doi.org/10.1007/s11408-023-00433-2 | «the results are very sensitive to the introduction of moderate transaction costs»; «performance of technical rules is not persistent» | первоисточник (рецензируемая статья); рынки индексов, не внутридневные акции; наличие России в выборке не проверялось |
| R3 | Монетизация сигналов на МосБирже | Сигналы потока заявок (5-минутные данные AlgoPack, 100 ликвидных акций): композитный сигнал не лучше бесплатного 12-месячного моментума; шорт — медианная плата брокера за заём 25,0 % годовых (диапазон 20,0–125,0 % по 72 бумагам) оставляет книгу ниже ключевой ставки | Sidorkin (по метаданным Zenodo), «Predictability Without Monetization…», версия 2 от 10.11.2026, https://zenodo.org/records/24111519 | «the order-flow composite is not worth more than a free 12-month momentum rank, and the short-borrow fee, now measured at the broker (median 25.0% a year across 72 names, range 20.0–125.0%), leaves the book below the policy rate at every realistic rate.» | препринт на Zenodo, без рецензии; со слов автора, не проверено. Прямо о шортах на МосБирже и об издержках |

## 2. Чего не нашлось (значений не выдумывал)

Источники, по которым искал, указаны: если «страница читана» — текст страницы выше.

| Что искали | Результат | Где смотрел (URL; 06.12.2026) |
|---|---|---|
| Стоп и цель для сделок от уровней Pivot в долях ATR | Не найдено. Pivot-источники называют «следующий уровень» только как цель (Wikipedia, P13), без чисел | https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/pivot-points; https://en.wikipedia.org/wiki/Pivot_point_(technical_analysis) |
| Правило закрытия бара для подтверждения пробоя/отскока от Pivot (число баров) | Не найдено; StockCharts даёт только «паттерн или индикатор» | там же |
| Время выхода по Pivot («закрыть в конце дня») | Явного правила не найдено; уровни «остаются в игре до конца дня» (P9) | там же |
| Параметры Zarattini & Aziz (2023): частота баров, часы, комиссия на акцию | Не подтверждено документацией: PDF не читается, SSRN 403 | https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4631351; https://concretumgroup.com/volume-weighted-average-price-vwap-the-holy-grail-for-day-trading-systems/ |
| Значение «фильтр объёма: отношение к 20-дневному среднему» из литературы | Не найдено. Ближайшее — «Stocks in Play» (V13), порог неизвестен | https://doi.org/10.2139/ssrn.4729284 |
| Madhavan (2002) «VWAP strategies» | Не найдено в открытых источниках (Crossref, OpenAlex) | https://api.crossref.org/works?query.bibliographic=Madhavan+VWAP+Strategies |
| Правила и множители Brian Shannon (якорный VWAP) из книги | Не читал; только страница StockCharts (V3) и библиографические данные | https://openlibrary.org/search.json?q=maximum+trading+gains+with+anchored+VWAP |
| Стопы и цели Kaufman, Chande, Murphy в долях ATR | Не найдено (книги не открывались); найдены только значения по умолчанию индикаторов (V5, V7, V8) | https://chartschool.stockcharts.com/ (страницы V5–V9) |
| Внутридневные стратегии Pivot/VWAP на акциях МосБиржи с комиссией | Не найдено. Найдены только R1–R3 (эффективность, технические правила в целом, монетизация сигналов книги заявок) | https://api.openalex.org/works?search=intraday+momentum+Russian+stock+market+MOEX |
| Результаты Pivot на акциях (не валюте) после издержек в рецензируемых журналах | Не найдено; найдены только валютные работы (P14–P16) | https://api.openalex.org/works?search=pivot+points+trading+profitability |
| Пивоты Person «A Complete Guide to Technical Trading Tactics» | Только упоминание в «Recommended Books» на странице StockCharts; содержание не читал | https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/pivot-points |

## 3. Что в литературе говорит о направлении эффекта

### 3.1 Pivot: отскок или пробой

За отскок (разворот у уровня):
- Osler (2000): опубликованные уровни S/R помогают предсказывать прерывания внутридневного тренда (валюта; разброс по парам и фирмам). https://www.newyorkfed.org/research/epr/00v06n2/0007osle.html
- Osler (2003): кластеры тейк-профит-заявок у круглых чисел объясняют развороты у уровней. https://doi.org/10.1111/1540-6261.00588
- Kavajecz & Odders-White (2004): S/R совпадают с пиками глубины лимитной книги. https://ideas.repec.org/a/oup/rfinst/v17y2004i4p1043-1071.html
- StockCharts: стратегия «отскок от поддержки / отказ у сопротивления» с подтверждением. (P10)

За пробой (продолжение после уровня):
- Osler (2003): стоп-лоссы лежат сразу за уровнями — тренды быстры после пересечения уровня. https://doi.org/10.1111/1540-6261.00588
- StockCharts: движение выше R2 «показывает силу». (P11)

Против «традиционного» использования:
- Johnsson & Frykmer (2019): традиционное использование не подтвердилось, прибыльна инверсия на двух парах из трёх (студенческая работа; валюта). http://lup.lub.lu.se/student-papers/record/8979805
- Работа о технических правилах в целом (R2): предсказуемость исчезает со временем и при издержках; но это не Pivot.

Расхождение: рецензируемые работы Osler/Kavajecz говорят о развороте у S/R, но на валюте и с «опубликованными» уровнями, а единственная прямая проверка Pivot (дипломная работа) — о нерабочем традиционном правиле. Для акций МосБиржи и классических Pivot строгой проверки не найдено.

### 3.2 VWAP: возврат к VWAP или следование от него

За следование (моментум, цена выше VWAP — держать/покупать):
- Zarattini & Aziz (2023): длинная выше VWAP, короткая ниже; QQQ; после комиссий Шарп 2,1. https://doi.org/10.2139/ssrn.4631351
- Zarattini, Barbon, Aziz (2024): внутридневной моментум SPY, трейлинг-стопы. https://doi.org/10.2139/ssrn.4824172
- Gao, Han, Li, Zhou (2018): первые полчаса предсказывают последние полчаса того же знака. https://ideas.repec.org/a/eee/jfinec/v129y2018i2p394-414.html
- Heston, Korajczyk, Sadka (2010): продолжение доходности в те же часы суток. https://doi.org/10.1111/j.1540-6261.2010.01573.x
- Delgado (2026): воспроизведение подтверждает до 2025 года, но с 02.09.2025 результат отрицательный (−8,1 %) — режим нестабилен. https://doi.org/10.2139/ssrn.7323419

За возврат к VWAP:
- SSRN 6454659 (2026): концептуальная модель возврата к VWAP при затухании моментума (валюта, ADX) — **без бэктеста**: «Formal backtesting and performance attribution are left to future work.» https://doi.org/10.2139/ssrn.6454659
- Heston et al. (2010): краткосрочный разворот есть, но он вызван дисбалансами ликвидности короче часа и отскоком bid-ask, то есть на масштабе короче часа (для часовых баров вывод не распространяется — не подтверждено).
- StockCharts: цена ниже VWAP «относительно дёшева» (трактовка относительной стоимости, не торговое правило с проверкой). https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/volume-weighted-average-price-vwap

Наблюдение исследователя (не решение): прямых рецензируемых доказательств прибыльного возврата к VWAP (по отклонению в долях ATR или СКО) на акциях не найдено; найденные прямые проверки VWAP-правил — на следование (ETF США, минутные бары). Для часовых или 10-минутных баров МосБиржи ни одна из работ не проверяла ни направление, ни пороги. Часы эффекта: только Gao (последние полчаса, зависит от первых полчаса) и Heston (те же часы суток в разные дни); для МосБиржи не найдено.

## 4. Кандидаты значений «из литературы без подбора» (справка для карточки, не решение)

Только то, что подтверждено выше; значения вендорные по умолчанию, не оптимальные.

1. Pivot: P = (H+L+C)/3 по предыдущему дню; S1/R1 = 2P − H / 2P − L; S2/R2 = P ∓ (H − L) (P1–P3). Варианты: Фибоначчи 0,382 / 0,618 / 1,0 (P5); Вуди с ценой открытия (P6); Камарилья с 1,1/12, 1,1/6 (P7). Периметр: у вендора на 30–120-минутных барах база — неделя (P9), а не день.
2. VWAP: накопленный, типичная цена (H+L+C)/3, сброс каждую сессию; недельный, месячный и якорный — как варианты периода сброса (V1–V3).
3. Отклонение от VWAP: множители 1, 2, 3 (СКО у TradingView — V4; ATR у Keltner — V5); ATR(14) по Уайлдеру (V6).
4. Стоп в ATR: 3 (Chandelier и ATR Trailing Stops по умолчанию, V7–V8); 2 (Keltner, V5). Цель в ATR — значение не найдено (V9).
5. Фильтр долгого тренда: 10-месячная простая средняя ≈ 200 торговых дней (V14).
6. Фильтр объёма и время выхода (N баров) — значений из литературы не найдено (раздел 2).

## 5. Реестр источников

Всего источников: 24. Рецензируемых статей/публикаций: 10 (№1–8, 15, 16). Оригинальные рабочие работы авторов (SSRN): 5 (№9–12, 14). Неформальные (дипломная работа, препринт Zenodo): 2 (№13, 17). Вендорные и справочные страницы: 5 (№18–22). Книги — только библиографически: 2 (№23, 24).

| № | Источник | Тип |
|---|---|---|
| 1 | Osler (2000), FRBNY Economic Policy Review 6(2) | рецензируемая публикация ФРБ |
| 2 | Osler (2003), J. of Finance 58(5) | рецензируемая |
| 3 | Kavajecz & Odders-White (2004), RFS 17(4) | рецензируемая |
| 4 | Gao, Han, Li, Zhou (2018), JFE 129(2) | рецензируемая |
| 5 | Heston, Korajczyk, Sadka (2010), J. of Finance 65(4) | рецензируемая |
| 6 | Berkowitz, Logue, Noser (1988), J. of Finance 43(1) | рецензируемая |
| 7 | Faber (2007), J. of Wealth Management | рецензируемая (профильный журнал) |
| 8 | Vezeris & Schinas (2018), IJTEF 9(4) | рецензируемая (профильный журнал) |
| 9 | Zarattini & Aziz (2023), SSRN 4631351 | рабочая работа |
| 10 | Zarattini, Barbon, Aziz (2024), SSRN 4729284 | рабочая работа |
| 11 | Zarattini, Barbon, Aziz (2024), SSRN 4824172 | рабочая работа |
| 12 | Delgado (2026), SSRN 7323419 | рабочая работа |
| 13 | Johnsson & Frykmer (2019), Lund University | дипломная работа |
| 14 | SSRN 6454659 (2026), VWAP в валюте | рабочая работа, без бэктеста |
| 15 | Entropy 24(9), 2022 (МосБиржа) | рецензируемая |
| 16 | Financial Markets and Portfolio Management (2023), технические правила | рецензируемая |
| 17 | Zenodo 24111519 (2026), МосБиржа | препринт |
| 18 | StockCharts ChartSchool (Pivot, VWAP, Anchored VWAP, ATR, ATR Bands, Chandelier, ATR Trailing Stops, Keltner) | вендор (одна площадка, 8 страниц) |
| 19 | TradingView Support (Pivot Points Standard, VWAP) | вендор |
| 20 | Wikipedia «Pivot point (technical analysis)» | энциклопедия |
| 21 | Faber FAQ, mebfaber.com/timing-model | сайт автора |
| 22 | Concretum Group, страница работы Z&A | сайт авторов |
| 23 | Person (2007), Candlestick and Pivot Point Trading Triggers (Wiley) | книга, библиографически |
| 24 | Shannon (2023), Maximum Trading Gains with Anchored VWAP (Alphatrends) | книга, библиографически |

## Гейты

Рабочий каталог: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap`. Файл: `docs/plany/diap/issledovaniya/2026-12-06_parametry_pivot_vwap_literatura.md` (в командах — `$F`).

G1. У каждой строки таблицы (разделы 1.1–1.3) есть URL и дата обращения.
CHECK: `F=docs/plany/diap/issledovaniya/2026-12-06_parametry_pivot_vwap_literatura.md; grep -E '^\| (P|V|R)[0-9]+ \|' $F | wc -l; grep -E '^\| (P|V|R)[0-9]+ \|' $F | grep -v -c 'https\?://'`
EXPECT: первое число — число строк таблицы (18 + 17 + 3 = 38); второе — 0. Дата обращения 06.12.2026 указана в заголовке каждой из трёх таблиц и в шапке файла.
EVIDENCE: 06.12.2026, код возврата 0: строк таблицы 38, строк без URL 0. Закрыт.

G2. Не меньше 8 разных источников, из них не меньше 4 первоисточников или рецензируемых работ.
CHECK: `grep -c -E '^\| [0-9]+ \| ' $F` и `grep -c -E '^\| [0-9]+ \| .*рецензируемая' $F`
EXPECT: число строк реестра 24; рецензируемых — не меньше 4 (в реестре 10).
EVIDENCE: 06.12.2026, код возврата 0: строк реестра 24; строк с «рецензируемая» 10. Закрыт.

G3. Раздел о направлении эффекта есть.
CHECK: `grep -n '^## 3\. Что в литературе говорит о направлении эффекта' $F`
EXPECT: одна строка с номером.
EVIDENCE: 06.12.2026, код возврата 0: «89:## 3. Что в литературе говорит о направлении эффекта». Закрыт.

G4. Не найденное названо явно, значения не выдуманы.
CHECK: `grep -c 'не подтверждено документацией\|Не найдено' $F`
EXPECT: число не меньше 8.
EVIDENCE: 06.12.2026, код возврата 0: 13 строк. Закрыт.

Реестр гейтов: закрыто 4 из 4. Незакрытое по существу (не гейты): параметры правил Zarattini & Aziz, число баров подтверждения Pivot, порог фильтра объёма, стоп/цель Pivot в ATR, Madhavan (2002) — «не подтверждено документацией» / «Не найдено», раздел 2.
