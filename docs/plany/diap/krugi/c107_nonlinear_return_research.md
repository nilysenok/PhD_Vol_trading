# C107: nonlinear RETURN — короткая разведка определений

Вывод: **нелинейная RETURN-модель уже была**. C25 S5/S6 включал
неглубокое regression tree, годовой expanding train и cutoff
по завершению label. Поэтому «раньше только Ridge/logit» неверно.
GBRT/XGBoost/LightGBM/CatBoost/random forest в finite screen не найдены;
это отсутствие буквального определения, не доказательство новизны.

Evidence: `zadaniya/C34s_setka_razrabotka.md:13` задаёт nonlinear
дерево для цели «результат сделки после комиссии», train всех лет<T.
`krugi/c25_setka_S5.md:18–19`: tree depth3,minleaf200,
closed exit<01.01.T. `c25_setka_S6.md:7–9`: те же expanding годы,
tree depth3,minleaf40; features Pivot/VWAP/ATR/объём/прошлая сделка.
Это фильтрация/взвешивание прежних сделок, не новый entry-policy.
C103 S6-1/3 уже моделирует next-hour return по causal features;
C105 S5-3 уже оценивает closed-label continuation/остановку.
Смена estimator на GBRT сама по себе нового источника не создаёт.

Покрытие: тот же точный161-name whitelist C105 и C100–105;
дополнительно буквальные задания C34s,C28s,C29s. Не читались V,
razbor/holdout/рынки. При выводе определений C25 соседние старые
R-числа случайно попали в инструментальный вывод; они не использованы
для выбора параметров/источника. Поэтому полную R-слепоту не заявляю.
Ранних1–9 точных сеток нет, их полноту не утверждаю.

Первичный полный источник<=2021: Gu,Kelly,Xiu(2020),
*Empirical Asset Pricing via Machine Learning*, RFS33,2223–2273,
DOI10.1093/rfs/hhaa009, §1.6.
[Полный51-страничный PDF у соавтора/AQR](https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/Empirical-Asset-Pricing-in-Machine-Learning.pdf).
FULL_TEXT_VERIFIED: прочитаны model specification/§1.6/обучение;
входы/горизонт/длинно-короткие портфели статьи нам не переносятся.
Алгоритм: F0=mean(y); дерево h_m приближает residual y-F[m-1];
F_m=F[m-1]+ν*h_m. Ограничение depth и shrinkage регуляризуют
нелинейные взаимодействия. Это RETURN forecast, не forecast σ.
Переноса литературной доходности/Sharpe не делается.
Friedman2001: author PDF SSL-expired, publisher iframe —
NOT_VERIFIED полного оригинала; алгоритм здесь из полного GKX,
не из abstract Friedman.

Один prospective benchmark, **не prereg/candidate**: одна общая
на17бумаг squared-loss GBRT,200 trees,depth2,ν=.05,minleaf200,
без early stopping/CV/hyperparameter search, deterministic seed0.
Это собственная фиксированная конфигурация, не точка GKX.
Train expanding с2014, refit в начале месяца, label_end<month00:00,
никакого обучения на незакрытых/ещё не исполненных исходах.
Labels — gross log return next actual open→first available open
не раньше60минут после entry; cutoff по фактическому exit timestamp.
Полноту warmup/минимальный train/cardinality зафиксировать ДО fit.
Causal features-кандидат без выбора по R: (C-P)/A,(C-R1)/A,
(C-Wprefix)/A,last-6-close signed return,observed-prefix-volume/Q0.
ATR — прошлый scale, не прогноз волатильности. Данных будущего дня нет.
Model-owned entry на обычных closed M10, не только старых base trades;
предполагаемый payoff compare с roundtripfee, next-open/cap/cash/div
и fixed primary admission должны быть полностью описаны в карточке.

Такой benchmark отличается от C25 единицей наблюдения/action,
но пересекается с C103 hourly-return. Пока это новый estimator,
НЕ genuinely different доказанная экономическая гипотеза. До C107
нужны содержательное взаимодействие/контрпример old-policy equivalence,
точный label/entry/exit/warmup и независимый causal purge/mutation proof.
R/fit/код/новых данных/изменения порогов здесь0.
