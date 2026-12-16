# Single-policy final evaluator: контракт до реализации

Pure in-memory API, без loaders, model imports или автоматического final
доступа. Числа не подтверждают qualification/source admission. Единственная
политика задаётся явным policy_id; forecast один, fake P22/P63 отсутствуют.
Никакие существующие закрытые evaluators не меняются.

Вход: два dict h→DataFrame для h=1,5,22: full и T2019. Колонки
(date,ticker,tp,rv,forecast,loss_harj,loss_xgb,loss_lgbm). Benchmark losses
уже canonical: особенно mean seed losses нельзя заменять loss среднего
прогноза. Никаких synthetic benchmark columns в реальном exporter.
Один зарегистрированный общий key-set на политику/benchmark, без join
пересечением. Вызвавшая сторона отвечает за source/provenance и точность
benchmark rv/tp/key joins; API проверяет дубли/17имён/dates/шкалу.

Чтение A по origin date: full2017–2025, T2019 только2019; tp>date и
максимум03.02.2026. full_bez2022 выводится из full, не отдельного runner.
rv<=0/неfinite исключаются по общему outcome mask; на retained rows
forecast positive finite и benchmark losses finite nonnegative обязательны.
Ни forecast missing, ни benchmark missing не лечится удалением строк.
Ровно17 одинаковых имён во всех шести панелях; >=1 valid row каждого.

QLIKE=r−logr−1; M17=mean17(mean личной QLIKE). RMSE и MAE FINAL согласно
paket_metr→tab3.metr: pooled rows на уровнях RV ×10⁴. Это отличается от
ранних dev средних личных RMSE. d_t=Σ_i(lossBenchmark−lossPolicy)/(17n_i),
сумма d_t равна разности M17; n_i пересчитывается отдельно в каждом period.
DM как znach.dm: Bartlett NW, γ_k с делителем T,
L=max(h−1,floor(4(T/100)^(2/9))), нормальный двусторонний p2 основной;
p1 и HLN/t(df=T−1) только сопровождающие. Zero/nonpositive LRV→NaN DM,p=1.

Поправки не смешиваются. Для каждой p2/p1/p2_hln/p1_hln:

- holm3_harj_period: три h противHARJ внутри каждого period.
- holm9_benchmarks_period: три h×HARJ/XGB/LGBM внутри каждого period;
  соответствует семье krug36_38_bench. Для full и full_bez2022 это две
  отдельные семьи; T2019 явно дополнительная третья, не слитая с ними.
- holm9_periods_harj: три h×full/T2019/full_bez2022 толькоHARJ;
  соответствует исторической семье znach.s_holm. Это ДРУГОЕ Holm9.

Полная семья обязательна; не использовать девять копий p от одной
политики и не добавлять придуманные P22/P63. Несуществующие гипотезы
не создаются. Таблица содержит27 DM строк (3period×3h×3benchmark).
Нет выбора лучшего family p, автоматического утверждения целей или
выбора параметров по этой таблице. Для реального запуска доfinal нужны
freeze exporter, source qualification и отдельный protocol review.
