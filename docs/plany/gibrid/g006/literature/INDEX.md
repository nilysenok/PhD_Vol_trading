# Г-006. Реестр литературы по 17 направлениям

Первый проход 14.12.2026 по времени проекта. Поиск по научным
издателям, NBER, PMLR и arXiv. Для повторения использовать ключи
ниже и полные названия в ссылках. Статья включается, если определены
предмет прогноза либо математический механизм, есть первоисточник,
и можно сформулировать вопрос о переносимости. Отсеяны дубликаты,
цитирования вместо оригинала и статьи с совпадением только по словам.
Это начальный систематизированный поиск, исчерпывающий охват не заявлен.

**Ф** означает разбор математических и эмпирических разделов оригинала
по PDF в [первых трёх разборах](FULL_TEXT.md). **К** означает, что
источник идентифицирован по записи издателя, рабочей серии или
репозитория, включая индексированные фрагменты. Полный текст ещё
не разобран. Эти материалы остаются в очереди чтения. Утверждения
о результатах авторов для К не делаются. Поиск не затрагивал данные
оценки гибрида.

1. HAR и расширения · К · запрос HAR Corsi long memory.
   [A Simple Approximate Long-Memory Model of Realized Volatility](https://academic.oup.com/jfec/article-abstract/7/2/174/856522).
   Различить интервалы, образующие входы и цель.
2. Realized GARCH · К · запрос Realized GARCH measurement.
   [Realized GARCH: a joint model for returns and realized measures of volatility](https://onlinelibrary.wiley.com/doi/10.1002/jae.1234).
   Выделить ошибку измерения и уравнение для наблюдаемой RV.
3. HEAVY · К · запрос Shephard Sheppard HEAVY.
   [Realising the future: forecasting with high-frequency-based volatility (HEAVY) models](https://onlinelibrary.wiley.com/doi/10.1002/jae.1158).
   Уточнить прогнозируемый момент и роль закрытия.
4. MIDAS · К · запрос MIDAS Ghysels predicting volatility.
   [Predicting volatility: getting the most out of return data sampled at different frequencies](https://www.sciencedirect.com/science/article/pii/S0304407605000060).
   Проверить лаги при разных частотах и смежность окон.
5. GAS · К · запрос Creal generalized autoregressive score.
   [Generalized Autoregressive Score Models with Applications](https://onlinelibrary.wiley.com/doi/10.1002/jae.1279).
   Проверить существование моментов градиента при скачках.
6. Динамические факторы · К · запрос time varying HAR latent factor.
   [Realized volatility forecast of financial futures using time-varying HAR latent factor models](https://www.sciencedirect.com/science/article/pii/S2096232022000580).
   Сравнить оценивание фактора во времени с общей проекцией доходности.
7. Скачки · К · запрос Andersen jumps forecasting return volatility.
   [Roughing It Up: Including Jump Components in the Measurement, Modeling and Forecasting of Return Volatility](https://www.nber.org/papers/w11775).
   Разграничить событие, его измерение и оценку длительности.
8. Rough volatility · Ф · запрос Gatheral volatility is rough.
   [Volatility is rough](https://arxiv.org/pdf/1410.3394).
   Основной вопрос — экстраполяция дисперсии логарифма.
9. Смена режима · К · запрос forecasting realised volatility regime switching.
   [Forecasting realised volatility using regime-switching models](https://www.sciencedirect.com/science/article/pii/S105905602500334X).
   Установить, на каком этапе вероятности состояния фильтруются.
10. Realized kernels · К · запрос designing realized kernels noise.
    [Designing Realized Kernels to Measure the Ex Post Variation of Equity Prices in the Presence of Noise](https://onlinelibrary.wiley.com/doi/10.3982/ECTA6495).
    Проверить достаточность десятиминутных наблюдений.
11. Опционы · К · запрос Carr Wu variance risk premiums.
    [Variance Risk Premiums](https://doi.org/10.1093/rfs/hhn038).
    Проверить отличие риск-нейтрального ожидания от физического.
12. Сетевой перенос · К · запрос Diebold Yilmaz directional volatility spillovers.
    [Better to give than to receive: Predictive directional measurement of volatility spillovers](https://www.sciencedirect.com/science/article/pii/S016920701100032X).
    Отличить статистическую связь от добавочной прогнозной информации.
13. Прогноз распределения · К · запрос semiparametric conditional quantile realized volatility.
    [Semiparametric Conditional Quantile Models for Financial Returns and Realized Volatility](https://arxiv.org/abs/1308.4276).
    Выяснить, можно ли восстановить конечное условное среднее.
14. Иерархические прогнозы · К · запрос hierarchical forecast reconciliation trace minimization.
    [Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization](https://www.tandfonline.com/doi/full/10.1080/01621459.2018.1448825).
    Проверить аддитивность. Дисперсия портфеля зависит от ковариаций.
    Параллельная ветвь · Ф · запрос commonality pooled intraday volatility.
    [Volatility Forecasting with Machine Learning and Intraday Commonality](https://arxiv.org/pdf/2202.08962).
    Это исследование объединения данных, без вывода об оптимальной иерархии.
15. Комбинации · К · запрос forecast combinations review.
    [Forecast combinations: An over 50-year review](https://www.sciencedirect.com/science/article/pii/S0169207022001480).
    Обзор только для навигации. Отдельно проверить первичные эксперименты.
16. Задержка обратной связи · Ф · запрос Joulani online learning delayed feedback.
    [Online Learning under Delayed Feedback](https://proceedings.mlr.press/v28/joulani13.pdf).
    Проверить допустимость предпосылок для неограниченной потери.
17. Устойчивые прогнозы · К · запрос realized volatility robustness measurement errors.
    [Realized volatility forecasting: Robustness to measurement errors](https://www.sciencedirect.com/science/article/pii/S0169207020300467).
    Разграничить устойчивость к шуму, смене режима и загрязнению выбросами.

При обновлении сохранять версию текста, дату поиска и изменения вывода.
Переход из К в Ф требует проверки формул, источников, границ обучения,
горизонта, сравнения с базой, отрицательных результатов и условий переноса.
Для допуска эксперимента дополнительно нужны проверка новизны,
паспорт фактических рядов, отдельная карточка и независимая проверка.
