# C0_LIT — литература к карточке цикла 0 гибрида (T4-R, Ж-309)

Дата проверки: 26.11.2026 (по `date` на Маке). Исполнитель: исследователь T4.

Что проверено. Для каждой ссылки запрошены метаданные Crossref (`curl -s https://api.crossref.org/works/<DOI>`): название, журнал, том, страницы, год совпали с записью ниже. Тексты статей **не читались**: колонка «что берём» — общеизвестное содержание работы и метка, для чего она нужна карточке; это наводка, а не пересказ прочитанного. Числа авторов на наши данные не переносятся. Первоисточник текста для таблицы «статус» — страница DOI.

Статус: «метаданные Crossref — да; текст — не читал» у всех строк раздела 1. В разделе 2 — статьи, уже прочитанные листом S-LIT 11.11.2026 (источник: `docs/otchety/harj_struct/S_LIT.md`).

## 1. Проверенные по метаданным

| № | ссылка | DOI | что берём | пункты карточки |
|---|---|---|---|---|
| L1 | Corsi F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. J. Financial Econometrics 7, 174–196 (Crossref: онлайн 2008, том 7) | https://doi.org/10.1093/jjfinec/nbp001 | HAR: регрессия на дневной, недельный, месячный RV; естественная цель при h > 1 — среднее RV за горизонт | A12, M01 |
| L2 | Patton A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. J. Econometrics 160, 246–256 | https://doi.org/10.1016/j.jeconom.2010.03.034 | QLIKE и MSE — единственные потери, согласованные с порядком по неизвестной дисперсии при шумном прокси; основание QLIKE в протоколе | протокол 2, A07 |
| L3 | Andersen T. G., Bollerslev T., Diebold F. X. (2007). Roughing It Up: Including Jump Components in the Measurement, Modeling, and Forecasting of Return Volatility. Rev. Economics and Statistics 89, 701–720 | https://doi.org/10.1162/rest.89.4.701 | разложение RV на непрерывную и скачковую части (HAR-CJ), z-тест скачков | A01, A09 |
| L4 | Bates J. M., Granger C. W. J. (1969). The Combination of Forecasts. J. Operational Research Society 20, 451–468 | https://doi.org/10.1057/jors.1969.103 | линейная комбинация двух прогнозов, вес по ошибкам; основа смеси V1 | M01, A03 |
| L5 | Timmermann A. (2006). Forecast Combinations. В: Handbook of Economic Forecasting, т. 1, гл. 4, 135–196 (Crossref: том контейнера 24) | https://doi.org/10.1016/S1574-0706(05)01004-9 | когда смесь выигрывает у лучшей модели; нестабильность оценённых весов; простое среднее трудно побить («forecast combination puzzle») | A03, A11 |
| L6 | Wang X., Hyndman R. J., Li F., Kang Y. (2023). Forecast combinations: An over 50-year review. Int. J. Forecasting 39, 1518–1547 | https://doi.org/10.1016/j.ijforecast.2022.11.005 | обзор: оценка весов, адаптивность, регуляризация к равным весам | A03, A11 |
| L7 | Patton A. J., Sheppard K. (2009). Optimal combinations of realised volatility estimators. Int. J. Forecasting 25, 218–238 | https://doi.org/10.1016/j.ijforecast.2009.01.011 | комбинации оценок волатильности как способ снижения шума; для A05, A09 | A05, A09 |
| L8 | Harvey A., Sucarrat G. (2014). EGARCH models with fat tails, skewness and leverage. Comput. Statistics & Data Analysis 76, 320–338 | https://doi.org/10.1016/j.csda.2013.09.022 | Beta-t-EGARCH: score-driven обновление логарифма масштаба с ограниченным влиянием выбросов — основа фильтра W1-A (формула ν − 2 + x в карточке W1-A) | M07, A04 |
| L9 | Creal D., Koopman S. J., Lucas A. (2013). Generalized autoregressive score models with applications. J. Applied Econometrics 28, 777–795 (Crossref: онлайн 2012) | https://doi.org/10.1002/jae.1279 | GAS/score-driven модели: общая рамка для M07 и «робастной» корректировки | M07, A04 |
| L10 | Harvey D., Leybourne S., Newbold P. (1998). Tests for Forecast Encompassing. J. Business & Economic Statistics 16, 254–259 | https://doi.org/10.1080/07350015.1998.10524759 | тест охвата: добавляет ли прогноз B информацию к A; рабочий инструмент проверки дублирования | A01–A12 (дублирование) |
| L11 | Hansen P. R., Lunde A., Nason J. M. (2011). The Model Confidence Set. Econometrica 79, 453–497 (Crossref: том 79, авторов в ответе нет — авторы по общеизвестному, не по Crossref) | https://doi.org/10.3982/ECTA5771 | MCS, справочно по протоколу (разд. 4) | протокол 4 |
| L12 | Giacomini R., White H. (2006). Tests of Conditional Predictive Ability. Econometrica 74, 1545–1578 | https://doi.org/10.1111/j.1468-0262.2006.00718.x | условные тесты прогнозной способности — для режимного переключения (A10) | A10 |
| L13 | Diebold F. X., Mariano R. S. (1995). Comparing Predictive Accuracy. J. Business & Economic Statistics 13, 253–263 | https://doi.org/10.1080/07350015.1995.10524599 | DM; перекрытие горизонтов требует HAC (лаг max(h − 1, 1) протокола) | A12, протокол 4 |
| L14 | Parkinson M. (1980). The Extreme Value Method for Estimating the Variance of the Rate of Return. J. Business 53, 61–65 | https://doi.org/10.1086/296071 | оценка дисперсии по размаху H/L; основа «дневного диапазона» | A09 |
| L15 | Garman M. B., Klass M. J. (1980). On the Estimation of Security Price Volatilities from Historical Data. J. Business 53, 67–78 | https://doi.org/10.1086/296072 | оценка по OHLC; сравнение с RV по барам для проверки дублирования D и RV | A09 |

## 2. Прочитано листом S-LIT 11.11.2026 (повторно не читал)

Источник и статус чтения — `docs/otchety/harj_struct/S_LIT.md` (сводка, разделы 2–4).

| № | ссылка | DOI | что берём | пункты |
|---|---|---|---|---|
| L16 | Bollerslev T., Patton A. J., Quaedvlieg R. (2016). Exploiting the errors: A simple approach for improved volatility forecasting. J. Econometrics 192(1), 1–18 | https://doi.org/10.1016/j.jeconom.2015.10.007 | HARQ: коэффициент лага зависит от оценки ошибки измерения RV | A01, A08 |
| L17 | Patton A. J., Zhang H. (2026). Bespoke realized volatility. J. Econometrics 254 | https://doi.org/10.1016/j.jeconom.2025.106122 | веса бара внутри сессии как гладкая функция времени; старт от HAR | A05 |
| L18 | Song J., Song J. W. (2026). DeepHAR. Finance Research Letters 112, 110783 | https://doi.org/10.1016/j.frl.2026.110783 | условная зависимость длинной памяти от состояния; текст статьи не найден (S-LIT) | A06 (только идея) |
| L19 | Caporin M., Di Fonzo T., Girolimetto D. — arXiv:2306.02952 (v1, 05.06.2023); журнальная версия не читалась (S-LIT) | arXiv:2306.02952, DOI журнала не проверялся | согласование прогнозов частей и итога; для A11 | A11 |

## 3. Что не подтверждено
- Содержание L1–L15 здесь не пересказано по прочтению: перед использованием в спецификации исполнитель цикла читает текст и записывает цитату.
- Для L11 авторы не выведены ответом Crossref; ссылка на авторов — общеизвестная, не проверенная.
- Литература по h > 1 для гибридов (прямые против итерированных прогнозов волатильности) в этот список не вошла: источник не найден листом.
