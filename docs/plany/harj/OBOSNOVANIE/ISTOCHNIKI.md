# Источники к `OBOSNOVANIE.md` (блок 5 владельца, п. 2)

Дата обращения ко всем адресам и выходным данным: **04.12.2026**. Статус: справка, разработка; без чисел отложенной выборки. Код и данные проекта не менялись.

Как читалось. PDF и страницы получены `curl` (GET) прямо или через конвертеры текста (`r.jina.ai`, `markdown.new`: автоматическое извлечение, переносы строк и дефисы переноса убраны, слова не менялись; потерянные при извлечении символы λ, минус и лигатуры «fi» восстановлены по контексту — каждый такой случай помечен «(λ восстановлена)»). Выходные данные (том, номер, страницы, DOI) сверены по Crossref API (`api.crossref.org`), если не сказано иное. Первичные тексты — во временном каталоге вне репозитория (`/Users/nilysenok/.claude/jobs/1f358ca9/tmp/obosn/src/`).

Градации у каждой записи: **текст проверен** (открыт и прочитан сам текст статьи или её рабочая версия; версия названа), **только аннотация**, **по памяти / по ссылке в другой работе** (самой работы не открывал).

Сверка фильтра (BPQ 2016, Swanson–White, Patton–Sheppard) — из `docs/plany/harj/FILTR/ISTOCHNIKI.md` и `PRAVILO_FILTRA.md`, не переделывалась; в этой работе заново перепроверена только сноска 17 BPQ (совпала дословно) и фраза Patton–Sheppard про окно.

# 1. Степенное преобразование (Бокса — Кокса) реализованной волатильности

## 1.1 Taylor (2017) — текст проверен (принятая авторская рукопись)

N. Taylor, «Realised variance forecasting under Box-Cox transformations», *International Journal of Forecasting* 33(4), 770–785; DOI 10.1016/j.ijforecast.2017.04.001 (Crossref). Открыта **авторская принятая рукопись** (AAM, «Preprint submitted to Elsevier March 22, 2017», 21 с. + список литературы), не журнальная вёрстка: страницы цитат — **рукописи**, страницы журнала не сверены. Адрес издателя (Bristol Research) закрыт проверкой Cloudflare; текст получен из копии Wayback: http://web.archive.org/web/2022id_/https://research-information.bris.ac.uk/files/108322788/LogTran_IJF_rev2.pdf, конвертер `markdown.new`. Landing: https://research-information.bris.ac.uk/en/publications/0eb4a5ca-f3ed-44c8-8174-46ec7ed80835.

Данные работы: десять мер реализованной дисперсии индекса S&P 500, 01.01.2000–31.12.2015 (разд. 3.1, с. 11); модели HAR, FIMA, HEAVY, RealGARCH (разд. 2.3); потери MS и QLIK по исходной (непреобразованной) величине (разд. 1–2.4); начальное окно 2000–2005, схемы «растущее окно» (Incr-W) и «скользящее окно 1000 дней» (Roll-W) (разд. 3.2, с. 12). Преобразуется **реализованная дисперсия** x_t (не стандартное отклонение).

Дословно:

- Аннотация, с. 1: «Moreover, the quartic root transformation appears to be the most effective in this regard.» (там же: «The benefits associated with modeling Box-Cox transformed realised variance data are assessed.»)
- Разд. 1, с. 2: «Power transformations, and more generally Box-Cox (BC) transformations, have long been recognised as an effective way of achieving well specified models with symmetric errors and stable error variance; see Tukey (1957) and Box and Cox (1964).»
- Разд. 1, с. 2: «The use of transformations in the context of realised variance is not new. Indeed, the application of models to log transformed realised variance is common practise; see, e.g., Andersen et al. (2003), Andersen et al. (2007), Corsi (2009), Hansen et al. (2012) and Koopman and Scharth (2013). More recently, BC transformations have been considered in this context; see, e.g., Goncalves and Meddahi (2011), Weigand (2014), Zheng and Song (2014) and Nugroho and Morimoto (2016).»
- Сноска 1, с. 2: «The use of log transformed realised variance is based on previous findings that show that these data are Gaussian distributed; see, e.g., Andersen et al. (2001a, 2001b).»
- Разд. 1, с. 2: «In doing this we consider both previously considered transformation parameters (the square root and log transformations), those not previously widely used (the quartic root transformation), and those based on the nature of the data used (that is, an estimated transformation parameter).»
- Разд. 2.1, с. 4, формула (1): «Let x_t be the original data that we wish to forecast, in our case realised variance, x_t > 0 and t = 1, 2, …, T. As x_t is likely to be highly non-Gaussian we model the BC transformed data given by y_t = f(x_t; λ) = (x_t^λ − 1)/λ, λ ≠ 0; ln x_t, λ = 0.» (формула восстановлена из извлечённого текста). Сноска 5, с. 5: «Note that y_t represents the original realised variance measure when λ = 1.»
- Разд. 2.2, с. 5: «One obvious solution would be to take g(E[y_{t+h}|F_t]; λ), henceforth referred to as the naive adjustment forecast. However, Jensen's inequality tells us that for convex functions (like g) g(E[y_{t+h}|F_t]; λ) ≤ E[g(y_{t+h}; λ)|F_t].» (формулы восстановлены частично; λ восстановлена).
- Разд. 2.3.1, с. 6, формула (3): HAR на преобразованном ряде — **среднее преобразованных значений**: y_t = φ₁ y_{t−1} + φ₂ Σ_{i=1..5} y_{t−i} + φ₃ Σ_{j=1..22} y_{t−j} + ε_t (ряд «demeaned»; в извлечении коэффициенты утеряны, структура суммирования читается). Это отличается от формулы проекта, где преобразование применяется к среднему RV (как у Andersen, Bollerslev, Diebold 2007, п. 1.3).
- Разд. 3.2, с. 11 (λ восстановлена): «Specifically, the models are estimated using square root transformed data (λ = 1/2), quartic root transformed data (λ = 1/4), and log transformed data (λ = 0).» С. 12: «In addition, we consider a BC transformation in which the transformation parameter is estimated based on the data used (henceforth λ-estimated transformed data). We adopt the nonparametric procedure proposed by Proietti and Lutkepohl (2013) in which the Hannan and Nicholls (1977) estimator of the 1-step ahead prediction error variance (p.e.v.) is minimised with respect to λ.»
- Сноска 16, с. 12: «We follow Corsi (2009) and adopt a 1000-day rolling window.» (вторичная ссылка на Corsi).
- Разд. 3.3, с. 13: «First, the p.e.v. is minimised around zero – supporting the widespread use of the log transformation. By contrast, the long memory, persistence and model fit values are maximised for λ values around 1/4. Thus quartic root transformation appears to deliver data that is most predictable.» (λ восстановлена).
- Разд. 3.3, с. 14: «Somewhat surprisingly this variation does not appear to be as dramatic when the estimated λ values are considered. Here most values are close to −0.03. This compares to the λ values of around −0.1 and −0.05 estimated by Weigand (2014) and Zheng and Song (2014), respectively.» (знак минус у «0.03» в извлечении потерян; восстановлен по сноске 20: «This is ultimately because the estimated λ values are only slightly less than zero.», с. 16).
- Разд. 3.3, с. 14, о обратном преобразовании: «Doing this using the naive adjustment method delivers an R² statistic of 51.064%. This value rises to 54.654% when the full adjustment method is used.» Сноска 18: «Given the superiority of the full adjustment method we focus exclusively on this method in the subsequent analysis.» (в тексте проекта обратное преобразование — наивное, п. 1 `OBOSNOVANIE.md`).
- Разд. 3.4, с. 15: «Comparing the results associated with the Incr-W and Roll-W estimation methods it is apparent that the former is universally superior.» (растущее окно лучше скользящего 1000 дней в этой выборке — довод против «скользящее окно лучше»).
- Разд. 3.4, с. 15–16 (относительные потери MS модели FIMA, RV1, Incr-W, дневной горизонт): квадратный корень, корень четвёртой степени, логарифм и λ-оценённое дают близкие значения — 0,879 / 0,875 / 0,879 / 0,879 (против 0,954 у FIMA на исходных данных); у HAR-семейства различия по преобразованиям см. таблицы 3–4 статьи (не перечитывались).
- Разд. 1, с. 4: «Of the BC transformations that we consider it is the quartic root (and not the log) transformation that delivers the best results.» Разд. 3.4, с. 17: «Indeed, it is the only transformation that delivers average p-values less than 0.05 under both the MS and QLIK loss functions.» Сноска 21, с. 17: «This result is not at odds with other studies. For instance, Nugroho and Morimoto (2016) find that a λ value around 0.1 is optimal in their BC transformed stochastic volatility model.»
- Сноска 2, с. 2: «Transformations are not always applied. For instance, Bollerslev et al. (2016) augment the popular long-memory heterogenous autoregressive (HAR) model of Corsi (2009), but decide not to apply the log transformation as in the Corsi-proposed HAR model.»
- Разд. 3.5.1, с. 18: «It follows that in comparison to the forecasts associated with models applied to original data, the forecasts associated with models applied to transformed data are generally more accurate but tend to under-predict future realised variance.»
- Разд. 4, с. 20: «Third, the commonly-used log transformation does not appear to deliver the best results in terms of statistical significance. Rather it is the quartic root transformation that exhibits the best quality in this regard.» … «Under these conditions we would advise that a quartic root transformation be applied.»

Значения λ, которых нет в тексте Taylor: λ между 0,5 и 1 (кроме λ = 1) не рассматривались; поиск по тексту на «0,6…» нашёл только коэффициенты дробного интегрирования FIMA (d ≈ 0,59–0,61), не параметр преобразования.

## 1.2 Andersen, Bollerslev, Diebold (2007) — текст проверен (рабочая версия)

T. G. Andersen, T. Bollerslev, F. X. Diebold, «Roughing it up: Including jump components in the measurement, modeling, and forecasting of return volatility», *The Review of Economics and Statistics* 89(4), 701–720; DOI 10.1162/rest.89.4.701 (Crossref). Открыта **рабочая версия CREATES Research Paper 2007-18** (50 с.): https://repec.econ.au.dk/repec/creates/rp/07/rp07_18.pdf (параллельно NBER WP 11775: https://www.nber.org/papers/w11775.pdf — не читался). Страницы — рабочей версии (колонтитулы «- 10 -»…), журнальные страницы не сверены. Разд. IV «Accounting for Jumps in Realized Volatility Modeling and Forecasting», подраздел «B. Non-Linear HAR-RV-J Models», с. 10–12.

- Формула (11), с. 10: «RV_{t,t+h} = β₀ + β_D RV_t + β_W RV_{t−5,t} + β_M RV_{t−22,t} + β_J J_t + ε_{t,t+h}» — HAR-RV-J в уровнях дисперсии; RV_{t−5,t} и RV_{t−22,t} — средние дневных RV (формула (9): «RV_{t,t+h} = h⁻¹[RV_{t+1} + RV_{t+2} + … + RV_{t+h}]»).
- С. 11: «Practical use of volatility models and forecasts often involves standard deviations as opposed to variances. The second set of columns in Tables 2A-C thus reports the parameter estimates and R²'s of the corresponding HAR-RV-J model cast in standard deviation form,» — формула (12), с. 12: «(RV_{t,t+h})^{1/2} = β₀ + β_D RV_t^{1/2} + β_W (RV_{t−5,t})^{1/2} + β_M (RV_{t−22,t})^{1/2} + β_J J_t^{1/2} + ε_{t,t+h}». Преобразование — к **среднему** RV (корень от недельного среднего), как в проекте.
- С. 12: «As noted in Table 1 above, the logarithmic daily realized volatilities are approximately unconditionally normally distributed for each of the three markets. This empirical regularity motivated ABDL (2003) to model the logarithmic realized volatilities, in turn allowing for the use of standard normal distribution theory and related mixture models. Guided by this same idea, we report in the last three columns of Tables 2A-C the estimates of the logarithmic HAR-RV-J model,» — формула (13): log(RV_{t,t+h}) = β₀ + β_D log(RV_t) + β_W log(RV_{t,t−5}) + β_M log(RV_{t,t−22}) + β_J log(J_t …) + ε (в извлечённом тексте член скачка читается «log(J t+1)»; запись «1 + J_t» это или «J_{t+1}» — не различимо, не утверждаю).
- Сноска 17, с. 10: «Note, that nothing prevents the forecasts of the realized volatilities from the HAR-RV-J model with β_J < 0 from becoming negative.»
- Три формы (уровни — (11), корни — (12), логарифмы — (13)) — это частные случаи λ = 1, λ = 0,5 (по дисперсии) и λ → 0. **Параметр λ у ABD не вводится и не оценивается**; соотнесение — вывод `OBOSNOVANIE.md`, не слова статьи.
- Что открыто не было: Andersen, Bollerslev, Diebold, Labys (2001, 2003) — указаны по ссылке в ABD и Taylor.

## 1.3 Gonçalves, Meddahi (2011) — только аннотация

S. Gonçalves, N. Meddahi, «Box–Cox transforms for realized volatility», *Journal of Econometrics* 160(1), 129–144; DOI 10.1016/j.jeconom.2010.03.026 (Crossref). Текст не открылся: ScienceDirect и SSRN — 403 (проверка браузера); у Semantic Scholar и OpenAlex — «closed»; копии CiteSeerX недоступны. Прочитана аннотация на RePEc, https://ideas.repec.org/a/eee/econom/v160y2011i1p129-144.html:

- «This transformation is indexed by a parameter β and contains as special cases the log (when β=0) and the raw (when β=1) versions of realized volatility.»
- «We derive an optimal value of β that approximately eliminates skewness.»
- «Across the models considered in this paper, one of our conclusions is that β=−1 (i.e. relying on the inverse of realized volatility also known as realized precision) is the best choice if we want to control the coverage probability of 95% level confidence intervals for integrated volatility.»

Критерий оптимальности — снятие асимметрии и покрытие доверительных интервалов для интегрированной волатильности, не точность прогноза. Что именно преобразуется (дисперсия или стандартное отклонение), по аннотации не видно; в тексте проекта не утверждается.

## 1.4 Weigand (2014) — текст проверен (рабочая версия)

R. Weigand, «Matrix Box-Cox models for multivariate realized volatility», University of Regensburg, Working Papers in Business, Economics and Management Information Systems, No. 478, 21.03.2014, 41 с.; DOI 10.5283/epub.29687 (OpenAlex). https://epub.uni-regensburg.de/29687/1/RCboxcox_DP478.pdf. Это препринт, не журнальная статья (Taylor 2017 тоже цитирует его как рабочую работу). Данные: шесть акций США, TAQ, 01.01.2000–30.07.2008, T = 2156 (разд. 5).

- Разд. 1: «In the univariate time series literature, where transformation-based methods have a long tradition, the model of Box and Cox (1964) has become popular to find a suitable transform prior to ARIMA analysis (Box and Jenkins; 1970). Similar approaches were used for univariate volatility modeling, e.g., by Higgins and Bera (1992), Yu et al. (2006), Zhang and King (2008) and Goncalves and Meddahi (2011).»
- Разд. 2, формула (1): h(x; δ) = (x^δ − 1)/δ при δ ≠ 0, log x при δ = 0. Далее: «For specific choices of δ, the transform corresponds to a linear mapping of the raw series (δ = 1) or of various popular transforms such as the square root (δ = 0.5), the logarithm (δ = 0) and the inverse (δ = −1).» Обратное: h⁻¹(y; δ) = (δy + 1)^{1/δ}.
- Разд. 5: «The Box-Cox parameters are again negative with small magnitude. In contrast to the MBC-RCov case, the univariate estimates are spread over the range [−0.1; 0]; the multivariate estimates are closer to zero again.» Для матричной модели: «The values are all in the range from −0.05 to 0».
- Разд. 6: «The valuation of bias correction changes fundamentally when δ ≥ −0.1 is considered. This is the empirically relevant span as the estimates of section 5 suggest. The simulation-based procedure leads to marked improvements of the forecasts.» И: «δ = 0.5, corresponding to a model of realized standard deviations, is minimally prone to bias.» И: «The BC-DC specification with δ ∈ {−0.1, −0.05} emerges as favorable for all horizons.» (по матрице; Frobenius-риск).
- Разд. 1: «A simulation-based forecasting procedure is presented to reduce the bias of the naïve re-transform forecasts.»

## 1.5 Proietti, Lütkepohl (2013) — текст проверен (рабочая версия)

T. Proietti, H. Lütkepohl, «Does the Box–Cox transformation help in forecasting macroeconomic time series?», *International Journal of Forecasting* 29(1), 88–99; DOI 10.1016/j.ijforecast.2012.06.001 (Crossref). Открыта рабочая версия **MPRA Paper No. 32294 от 18.07.2011**: https://mpra.ub.uni-muenchen.de/32294/1/MPRA_paper_32294.pdf (журнальный текст не открывался; страницы журнала не сверены). Ряды — макроэкономические (производство, розница), **не волатильность**.

- Разд. 2: «Box and Cox (1964) proposed a transformation of a time series variable y_t, t = 1, …, n, that depends on the power parameter λ in the following way: y_t(λ) = (y_t^λ − 1)/λ, λ ≠ 0; ln y_t, λ = 0 … When λ is equal to 1, the series is analysed in its original scale, whereas the case λ = 0 corresponds to the logarithmic transformation. Other important special cases arise for fractional values of λ, e.g. the square root transform (λ = 1/2).»
- Аннотация: «Typically, the naïve predictor that just reverses the transformation leads to a lower mean square error than the optimal predictor at short forecast leads.»
- Эмпирический разд.: «The distribution of the 530 point estimates of λ … is centered around the mean value 0.29, with a standard deviation of 0.64.»; «The main conclusion is that, if a transformation is indicated, in the vast majority of the cases it can be safely taken as the logarithmic transformation.»

## 1.6 Zheng, Song (2014); Nugroho, Morimoto (2016); Corsi (2009) — только аннотация / по ссылке

- T. Zheng, T. Song, «A realized stochastic volatility model with Box–Cox transformation», *Journal of Business & Economic Statistics* 32(4), 593–605; DOI 10.1080/07350015.2014.918544 (Crossref). **Только аннотация** (RePEc, https://ideas.repec.org/a/taf/jnlbes/v32y2014i4p593-605.html): «We generalize the traditionally used logarithm transformation of realized volatility to the Box-Cox transformation, a more flexible parametric family of transformations.» Значение λ ≈ −0,05 — только **по ссылке Taylor (2017), разд. 3.3, с. 14**; текст работы не открывался (T&F закрыт).
- D. B. Nugroho, T. Morimoto, «Box–Cox realized asymmetric stochastic volatility models with generalized Student's t-error distributions», *Journal of Applied Statistics* 43(10), 1906–1927; DOI 10.1080/02664763.2015.1125862 (Crossref). **Только аннотация** (RePEc): «Empirical studies provide evidence against both the logarithmic transformation and raw versions of realized SV model.» Значение λ ≈ 0,1 — только **по Taylor (2017), сноска 21, с. 17**. Репозиторий университета с препринтом (repository.uksw.edu) отвечал 503, текст не открылся.
- F. Corsi, «A simple approximate long-memory model of realized volatility», *Journal of Financial Econometrics* 7(2), 174–196; DOI 10.1093/jjfinec/nbp001 (RePEc). **Только аннотация**; текст не открылся (iris.unive.it требует вход; SSRN — проверка браузера). Что у Corsi преобразование — логарифм и окно 1000 дней — по ссылке в Taylor (с. 2, сноска 16) и BPQ (с. 9), не по тексту.
- Box, Cox (1964), «An analysis of transformations», JRSS B 26(2), 211–243; DOI 10.1111/j.2517-6161.1964.tb00553.x (Crossref): **не открывался**, указан по ссылкам в Taylor, Proietti–Lütkepohl, Weigand; формула (y^λ − 1)/λ взята из этих работ.

# 2. Окно и переоценка

## 2.1 Bollerslev, Patton, Quaedvlieg (2016) — текст проверен (издательская вёрстка)

T. Bollerslev, A. J. Patton, R. Quaedvlieg, «Exploiting the errors: A simple approach for improved volatility forecasting», *Journal of Econometrics* 192(1), 1–18; DOI 10.1016/j.jeconom.2015.10.007. https://public.econ.duke.edu/~ap172/BPQ_Exploiting_Errors_JoE_2016.pdf (вёрстка JoE, 18 с.; конвертер `r.jina.ai`). Разд. 3.3 «Out-of-sample forecast results», **с. 9** (номер страницы — по колонтитулу «192 (2016) 1–18 9», перед ним на этой странице идут сноска 17 и абзац ниже):

> «The forecast are based on re-estimating the parameters of the different models each day with a fixed length Rolling Window (RW) comprised of the previous 1000 days, as well as an Increasing Window (IW) using all of the available observations.»

(опечатка «The forecast are» — в издании). Сноска 17, с. 9 — см. п. 3 ниже. Модели — HAR-семейство в уровнях RV (разд. 2.3); потери MSE и QLIKE (разд. 2.4).

## 2.2 Patton, Sheppard (2015) — текст проверен (издательская вёрстка)

A. J. Patton, K. Sheppard, «Good volatility, bad volatility: Signed jumps and the persistence of volatility», *The Review of Economics and Statistics* 97(3), 683–697; DOI 10.1162/rest_a_00503. https://public.econ.duke.edu/~ap172/Patton_Sheppard_REStat_2015.pdf. С. 693–694 (фраза идёт через разрыв страницы; колонтитул «694» стоит внутри фразы об ограничениях):

> «All forecasts are generated using rolling WLS regressions based on 1,004 observations (4 years), and parameter estimates are updated daily.»

И (с. 694): «…forecasts are occasionally negative (approximately .004%), so an “insanity filter” is used to ensure that the forecasts were no smaller than the smallest realization observed in the estimation window.»

## 2.3 Inoue, Jin, Rossi (2017) — текст проверен (рабочая версия)

A. Inoue, L. Jin, B. Rossi, «Rolling window selection for out-of-sample forecasting with time-varying parameters», *Journal of Econometrics* 196(1), 55–67; DOI 10.1016/j.jeconom.2016.03.006 (Crossref). Открыта **рабочая версия UPF Economics Working Paper No. 1435, «Updated version: April 2016»**, 71 с.: https://econ-papers.upf.edu/papers/1435.pdf (журнальный текст не открывался; страницы журнала не сверены, цитаты даны по разделам рабочей версии). Работа — о макропрогнозах (рост выпуска, инфляция), не о волатильности.

- Аннотация: «There is strong evidence of structural changes in economic time series, and the forecasting performance is often quite sensitive to the choice of such window size.»
- Разд. 1: «To handle such instability, intead of using all available observations, it is quite common to use only the most recent observations estimate the parameters (the so-called “rolling estimation” method).» (опечатки «intead», «observations estimate» — в тексте.) И: «Conventionally, the window size is either arbitrarily determined by forecasters or based on past experience.»
- Разд. 3 «Theory», перед формулой (8): «The accuracy of the forecast ŷ_{T+h} depends on the choice of R. Including too distant information reduces the forecast variance but increases its bias; on the other hand, if R is too small, the forecast variance increases although the bias decreases. So the optimal estimation window resolves the trade-off between forecast variance and bias.»

## 2.4 Pesaran, Timmermann (2007) — текст не открылся

M. H. Pesaran, A. Timmermann, «Selection of estimation window in the presence of breaks», *Journal of Econometrics* 137(1), 134–161; DOI 10.1016/j.jeconom.2006.03.010 (Crossref). Текст не открылся (ScienceDirect закрыт, у OpenAlex/Semantic Scholar «closed», копии CiteSeerX недоступны, аннотации на RePEc нет). **Цитат нет.** Содержание — только как оно описано в Inoue, Jin, Rossi (рабочая версия, разд. 4): «These methods are designed to select the rolling window size when parameters are subject to discrete breaks» (методы PT: post-break, cross validation, weighted average, pooled forecast combination, trade-off). В `OBOSNOVANIE.md` Pesaran–Timmermann указаны только как «по пересказу IJR», без собственной цитаты.

Реестр «по частоте переоценки»: источников, прямо обосновывающих переоценку **раз в год**, в проверенных текстах нет: BPQ (2016) и Patton–Sheppard (2015) обновляют оценки ежедневно; Taylor (2017) — после каждого наблюдения.

# 3. Фильтр (BPQ 2016)

Сноска 17, с. 9 (раздел 3.3), по тексту издательской вёрстки, **перепроверена 04.12.2026 в этой работе** — совпадает с `FILTR/PRAVILO_FILTRA.md`:

> «17 Due to the estimation errors in RQ, the HARQ models may on are occasions produce implausibly large or small forecasts. Thus, to make our forecast analysis more realistic, we apply an “insanity filter” to the forecasts; see, e.g., Swanson and White (1997). If a forecast is outside the range of values of the target variable observed in the estimation period, the forecast is replaced by the unconditional mean over that period: “insanity” is replaced by “ignorance”. This same filter is applied to all of the benchmark models. In practice this trims fewer than 0.1% of the forecasts for any of the series, and none for many.»

(«may on are occasions» — опечатка издания.) Остальная сверка — `FILTR/ISTOCHNIKI.md` (Swanson–White 1995 — рабочая версия, введение термина; Swanson–White 1997 IJF в открытом черновике фразы не содержит).

Swanson N. R., White H. (1995), JBES 13(3), 265–275, DOI 10.1080/07350015.1995.10524600 (Crossref) — **текст проверен только в рабочей версии** (`FILTR/ISTOCHNIKI.md`); журнальный не открывался.

# 4. Не открылось / не подтверждено

1. Gonçalves, Meddahi (2011): только аннотация; значения оптимального β для **прогноза** в аннотации нет.
2. Zheng, Song (2014), Nugroho, Morimoto (2016): только аннотации; λ ≈ −0,05 и ≈ 0,1 — по Taylor, не по их текстам.
3. Corsi (2009): текст не открылся.
4. Pesaran, Timmermann (2007): текст не открылся.
5. Журнальные версии Taylor (2017), ABD (2007), Inoue–Jin–Rossi (2017), Proietti–Lütkepohl (2013): открыты авторские / рабочие версии; страницы журнала не сверены.
6. Работ, где HAR-J оценивается на степенном преобразовании RV с λ между 0,5 и 1 и значение λ выбирается по данным, **не найдено**: Taylor — λ = 1, 0,5, 0,25, 0 и оценённое; Weigand — оценённое δ и сетка (в нашем объёме текста значения 0,6–0,7 как оптимум не встречаются); ABD — три формы без λ. Значение 0,625 в проверенных текстах не встречается.
7. Источников, обосновывающих **годовую** переоценку при окне 5,5 года (а не ежедневную), в проверенных текстах нет.
8. Уточнение к «Мои выводы, не из статей» (помечены в `OBOSNOVANIE.md` словом «вывод»): линейная эквивалентность степенной формы y^λ и формы Бокса — Кокса (y^λ − 1)/λ при МНК с константой; неравенство (среднее RV^λ)^{1/λ} ≤ среднее RV при λ < 1; выпуклость обратного преобразования для 1/λ > 1 и вытекающий отсюда сдвиг вниз «наивного» прогноза. Выведены аналитически; численной проверки кодом в этой работе нет (запуск кода не входил в задание).

# 5. Отступление по способу работы

Для разбора одного ответа JSON (OpenAlex API) однажды запущен `python3 -I` (вне правила «в Bash только `curl` и чтение файлов»); больше интерпретаторов не запускалось. `mkdir` — для временного каталога.
