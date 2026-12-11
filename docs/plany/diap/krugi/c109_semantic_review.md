# C109 — независимый semantic review до prereg

Статус: GO определений для final prereg. B1 закрыт.
Это семантическая проверка, не synthetic PASS/R permission.
Рынки, actual109N, fit, probes, source109 и тесты
не читались и не создавались. Новых цитат нет.

Полностью проверен исходный473-line C109_DRAFT.md;
после root B1 уточнения current474-line SHA256:
f55669798b993cdddd9df10806dd2b0fbb44d364263e08b218d193ff83a8cb99.
Прочитаны designGATES и полные определения C105–108,
knownsafe c107_nonlinear_return_research.md; CLAUDE/polnota.
Старые C109/V/razbor/holdout не использованы.
Root владеет журналом и коммитом; draft автором не подменён
проверяющим. Отступлений от назначенного объёма нет.

## Единственное уточнение B1 — CLOSED

Раздел3: «…1новый actual intent/центр» допускает чтение
как один общий intent на все17, тогда как независимые
unit fills/partial portfolio и отсутствие topK требуют
отдельного решения по каждой бумаге.
Минимальная фиксация: «не более1нового actual intent
на (центр,бумага,signal-date)», без общего top1,
замены rejected бумаг или увеличения оставшихся весов.
Никакого нового численного параметра здесь нет.
B1 передан root/автору до prereg; root внёс именно эту
фиксацию. Current wording прочитан, reverse-replacement
даёт SHA исходного полностью проверенного473-line draft:
1f85c434633ad3775bd7e99619c6354f86e52f551bb2919717f0f9705d491a65.
Других изменений нет. Открытых semantic blockers нет.

## M1: weighted integer boosting

Для frozen residual r_i в узле weighted squared loss
имеет вид Σw_i(r_i−a)². Непрерывный лучший constant=S/W;
после его исключения выигрыш split определяется разностью
Gchildren−Sparent²/Wparent. Именно этот строгий критерий
зафиксирован; arbitrary-int cross-products устраняют
float gain/tie неоднозначность. Порядок f/k/BFS задан.

Actual child row count>=100 проверяется отдельно от W.
Повторить строку w раз можно для проверки sums на уже
законном узле, но нельзя так пройти minleaf/support.
F0 round_even(S/W), leaf round_even(S/(4W)); residual
заморожен на целый stage, update после дерева, все32.
Это точный предписанный численный алгоритм, не глобальный
оптимум по всем integer-деревьям после shrink/rounding.
Independent scalar bins/splits/rounding/fit обязательны;
общий sklearn/author-fit эту независимость не обеспечивает.

L730 означает ступенчатое calendar block-halving,
а не гладкий ежедневный exponential decay.
h=floor((cutoff−signal_date).days/L), B=max h,
w=2^(B−h)>0. Более старые vintage имеют меньший вес.
Общий множитель не меняет mean/argmax/strict gain,
но масштабирует сами gain values: draft это раскрывает.
Возраст привязан к cutoff и signal, не delayed callback
или exit. Valid fit frozen; effective-N gate не вводится.
Ось соседей L единственная; w=1 — diagnostic ablation.
Порог150000 — дополнительный postfee/postRF margin.

## M2: financial-day utility и основной показатель

По приведённому контракту unchanged P активность e>0,
прибыльность nominal I-net>0. Активный net=0 входит
в знаменатель как nonwin; inactive/missing не входит.
U=Σ(2win−active) поэтому даёт +1/−1/0 по этим правилам.
Нулевой U/Y остаётся валидным selected наблюдением.
Uticks=10^6*U целый; Yticks другая размерность1e−8.
Два независимых unweighted mean-heads не смешивают loss
целей разных единиц и не требуют class-balance200/200.

U НЕ вероятность прибыльной сделки, НЕ primary ratio,
НЕ среднее17отношений и НЕ EXCESS-знак дня.
Он считает surplus над50%, а цели57.8/61.4% остаются
прежними. Условное ожидание signed count может зависеть
от продолжительности paper; actual daily aggregation
отличается от суммы overlapping papers. Всё это раскрыто.
Поэтому новая гипотеза допустима как surrogate,
а обещание улучшения primary из U было бы неверным.

F_Y>150000 И F_U>0 нужны одновременно; соседи меняют
только utility predicate. RETURNhead уже содержит fees/RF,
дополнительный вычет комиссии запрещён.
Same IDs/order/cutoff и общий whole label_end пары
исключают получение раннего U по удачной части кампании.
Ablation убирает predicate, но не support второго head.

## M3: фиксированный held-group-out ridge

Список групп соответствует ticker-ASC mod3:6/6/5.
Это заранее заданные группы, не секторы и не outcome fit.
Для score бумаги исключаются все labels её группы,
включая intercept/correction; только past as-of market
quotes этих бумаг остаются допустимым контекстом X.
Exclusion labels не означает независимость observed X
или статистическую независимость всех train примеров.

v=(1,2b0−7,…,2b7−7), t=Yticks задаёт точные units.
J=Σ(t−vβ)²+4NΣslopes² эквивалентен average loss
с λ4; intercept не штрафуется. Из этого следует
M=Σvvᵀ+4Ndiag(0,1,…,1), g=Σvt — без иной нормировки.
При N>0 quadratic form положительна: penalty исключает
ненулевые slopes из nullspace, constant column — intercept.
Exact LDLᵀ/gcd/положительные знаменатели определены;
nonpositive pivot — ERROR, не повод ослабить penalty.
Own exact Gaussian proof допустим при равенстве fractions,
не только близких forecasts. Финальное round_even одно.

Minimum1000 применяется к complement rows;
невалидный selected complement портит именно этот fit,
bad label исключённой группы его не касается.
Primary использует свой group snapshot; transfer требует
все три, усредняет неокруглённые rational predictions
и округляет один раз. Stale/частичная подстановка запрещена.
Margin — единственная neighbour axis; λ не подбирается.

## Clock, cold-start и неизменная книга

Paper pool не зависит от forecasts/actual holdings;
overlapping IDs имеют отдельные unit ledger/fees.
Y nominal net минус exposure-weighted GLOBALcalendar RF,
без/17; RF не приписывается I-net. Полные entry/exit дни,
Carry max-exposure, own missing-day0 и preparedDPS
сохраняются.
Mapping Y/17 — алгебраический P-minus-cash вклад,
не обещание побитового cash cancellation.
Matched fullreference/window/P proof требуется до R.

Общий label_end — полночь после observed exit-date;
строгое <Jan1/<Jul1 исключает равенство cutoff.
Unexecuted/rightmark/pending не превращаются в label0.
Сначала проверяются defined selected X/targets, потом N:
численная/финансовая ошибка не становится cold_train.
Ровно один Jul1 rescue разрешён лишь чистому Jan1cold.
Jan1valid не refit, Jul1cold не retry до новогоJan1.
M2 пара имеет общие IDs/cutoff/validation; группы M3
классифицируются отдельно. Active хранит exact fit cutoff
и model hash, а не только year; mixed snapshots допустимы.
Ленивый callback не сдвигает cutoff/веса/selected labels.

Это сознательное pre109 изменение расписания обучения,
основанное на переданной root prior-R поддержке C107;
полной слепоты выбора cold rescue нет. Draft раскрывает
это и сохраняет minimum1000/leaf100/primary без ослабления.
Нет гарантии, что July будет достаточно данных или успеха.
Generic yearY использует те же правила, включая fake2022;
R driver только2015…2021, реальные2022+ не разрешены.

Noon own11:50/close12, атомарные closed batches,
primitive peers/as-of readiness, next OWN same-day open,
positive-close barriers, v0 pending/cap и срок через дыры
согласованы с105–108. Цены будущего fill не selector.
Actual binary x/17, fee.0005side, dividend/tax/RF,
W5/мера/DD и первичный допуск неизменны. Нет forecastσ.

## Новизна и конечность

M1 меняет давность conditional RETURN evidence,
M2 добавляет RETURN-gated signed-day surrogate,
M3 проверяет перенос slopes без своей группы.
Это различимые модели отбора, но родственные прежним
recovery/acceptance гипотезам, не доказанные новые премии.
Смена loss/weights/pooling/estimator недостаточна сама.
Граница новизны только105–108; вне её полнота не заявлена.

84 Jan requests и максимум168 с cold rescue согласованы
с14+28+42 и28+56+84 heads/group fits соответственно.
Верхний tree workload относится к84tree fits, не ко всем
168запросам как деревьям. Ridge — отдельно exact9x9.
Bounds на календарный pool/teacher local windows/Gram
являются аналитическими worst-case, не actualN или ETA.
Закрывать feasibility одной конечностью этих чисел нельзя:
до R нужны toy runtime/memory и genuine >=1000 labels
через own fit/actions/book/production saved verifier,
включая long-integer tails. Это уже предусмотрено draft.
Сокращать trees/support или менять constants по R нельзя.
Кэш создаётся после owning START, другие centres сохраняют
свои START/fit/book и immutable aliases; скрытого RUN нет.

Не выполнены в этом semantic задании: код, синтетика,
feasibility измерения, самостоятельные fit/replay и история.
Это следующие этапы по отдельному разрешению root.
Закрытие B1 даёт только semantic GO для final prereg;
implementation и R требуют своих последующих ворот.

Четыре прохода: полный разбор; экспертная перечитка
loss/units; поиск causal/clock/pair/group/complexity
неоднозначностей и закрытие B1; финальная перечитка
current wording без новых semantic дефектов.
Реестр собственного review: закрыто4из4.
